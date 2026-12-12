"""Small local tests. No pretrained weights, downloads or accelerator required."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from training.data import PROFILES, load_split, sample
from training.model import composite, edge_excursion, losses, y
from training.train import choice, groups_for, save_atomic, stream_samples


class TrainingTests(unittest.TestCase):
    def test_edge_penalty_respects_reference_and_both_sides(self):
        ref = torch.full((5, 1, 32, 32), .25)
        ref[:, :, :, 16:] = .75
        self.assertEqual(float(edge_excursion(ref, ref)), 0.)
        self.assertEqual(float(edge_excursion(ref + .1, torch.zeros_like(ref))), 0.)
        out = ref.clone()
        out[:, :, :, 1] = 1.  # Far from any reference edge
        out[:, :, :, 13] = .125
        out[:, :, :, 18] = .875
        out.requires_grad_(True)
        value = edge_excursion(out, ref)
        self.assertAlmostEqual(float(value.detach()), .25 / 10, places=6)
        value.backward()
        self.assertTrue(torch.all(out.grad[:, :, :, 13] < 0))
        self.assertTrue(torch.all(out.grad[:, :, :, 18] > 0))
        self.assertEqual(int(torch.count_nonzero(out.grad)), 5*32*2)

    def test_edge_weight_is_additive_and_disabled_by_default(self):
        ref = torch.full((5, 3, 64, 64), .25)
        ref[:, :, :, 32:] = .75
        pred = ref.clone().requires_grad_(True)
        base, a = losses(pred, ref, ref, .15)
        total, b = losses(pred, ref, ref, .15, edge_weight=.35)
        self.assertEqual(float(a[5]), 0.)
        self.assertGreater(float(b[5]), 0.)
        torch.testing.assert_close(a[0], b[6])
        torch.testing.assert_close(b[0], a[0] + .35 * b[5])
        torch.testing.assert_close(total - base, .7 * .35 * b[5] / .15)
        total.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_sampler_balance_and_bad_groups(self):
        self.assertEqual(groups_for({}, 4), [])
        for bad in ('aaaa', ['a'], ['a','a','','b'], [1,1,2,2]):
            with self.assertRaisesRegex(ValueError, 'train_groups'):
                groups_for({'train_groups': bad}, 4)
        groups = groups_for({'train_groups': ['film','short','film','film']}, 4)
        self.assertEqual(groups, [[0, 2, 3], [1]])
        selected = [choice(step, 814, 4, groups)[0] for step in range(1, 201)]
        self.assertEqual(selected.count(1), 100)
        self.assertEqual(set(selected), {0, 1, 2, 3})
        self.assertEqual(choice(5, 814, 4, []), (0, PROFILES[1], .35))

    def test_prefetch_after_resume_matches_uninterrupted_order(self):
        args = SimpleNamespace(steps=17, crop=32, seed=101)
        for groups in ([], [[0], [1, 2, 3]]):
            with patch('training.train.sample', side_effect=lambda *params: params):
                full = list(stream_samples(range(4), groups, args, 0))
                resumed = list(stream_samples(range(4), groups, args, 7))
                self.assertEqual(full[7:], resumed)
                self.assertEqual([r[0] for r in full], list(range(1, 18)))

    def test_split_rejects_renamed_copy_and_short_video(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            manifest = folder/'manifest.json'
            manifest.write_text(json.dumps({'train': ['a.npy'], 'validation': ['b.npy']}))
            video = np.zeros((5, 128, 128, 3), np.uint8)
            np.save(folder/'a.npy', video)
            np.save(folder/'b.npy', video)
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                load_split(manifest, 32, 5)
            np.save(folder/'b.npy', video[:4])
            with self.assertRaisesRegex(ValueError, 'RGB8'):
                load_split(manifest, 32, 5)
            np.save(folder/'b.npy', video+1)
            split, hashes = load_split(manifest, 32, 5)
            self.assertNotEqual(hashes['train'], hashes['validation'])
            self.assertEqual(split['train'][0].shape, video.shape)

    def test_temporal_pairs_are_reproducible_and_preserve_targets(self):
        video = np.random.default_rng(18).integers(0, 256, (8, 132, 140, 3), dtype=np.uint8)
        original = video.copy()
        clean, target, _ = sample(video, 32, 15, 'clean')
        for profile in PROFILES:
            with self.subTest(profile=profile):
                x, gt, base = sample(video, 32, 15, profile)
                self.assertEqual(x.shape, (5, 32, 32, 3))
                self.assertEqual(gt.shape, (5, 128, 128, 3))
                self.assertEqual(base.shape, gt.shape)
                np.testing.assert_array_equal(gt, target)
                np.testing.assert_array_equal(x, sample(video, 32, 15, profile)[0])
                if profile != 'clean':
                    self.assertFalse(np.array_equal(clean, x))
        np.testing.assert_array_equal(video, original)

    def test_strength_endpoints_and_gradients(self):
        # Constant patches have zero spatial sharpening response.
        src = torch.full((5, 3, 64, 64), .25)
        pred = torch.full_like(src, .75, requires_grad=True)
        torch.testing.assert_close(composite(src, pred, 0), y(src))
        torch.testing.assert_close(composite(src, pred, 1), y(pred))
        loss, metrics = losses(pred, src, src, .15)
        self.assertFalse(metrics.requires_grad)
        self.assertTrue(torch.isfinite(metrics).all())
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertGreater(float(pred.grad.abs().sum()), 0)

    def test_temporal_error_increases_for_alternating_prediction(self):
        src = torch.full((5, 3, 64, 64), .5)
        pred = src + .1
        steady = losses(pred, src, src, .35)[1]
        pred[1::2] -= .2
        moving = losses(pred, src, src, .35)[1]
        self.assertGreater(float(moving[2]), float(steady[2]))

    def test_checkpoint_is_loadable_after_replacement(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'latest.pt'
            for step in (0, 1):
                save_atomic({'step': step, 'params': {'w': torch.ones(1)}}, path)
                self.assertEqual(torch.load(path, weights_only=True)['step'], step)
                self.assertEqual(list(path.parent.iterdir()), [path])


if __name__ == '__main__':
    unittest.main()
