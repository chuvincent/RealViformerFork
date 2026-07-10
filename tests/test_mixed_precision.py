#!/usr/bin/env python3
"""Regression tests for Apple Silicon mixed-precision fixes."""

from __future__ import annotations

import unittest

import torch

from archs.arch_util import BiasFree_LayerNorm, flow_warp, stable_normalize


class MixedPrecisionTests(unittest.TestCase):
    def test_zero_vector_normalization_stays_finite(self) -> None:
        value = torch.zeros((1, 2, 4, 128), dtype=torch.float16)
        normalized = stable_normalize(value)

        self.assertTrue(bool(torch.isfinite(normalized).all()))
        self.assertEqual(float(normalized.abs().max()), 0.0)

    def test_large_spatial_normalization_does_not_overflow(self) -> None:
        value = torch.ones((1, 1, 1, 240 * 320), dtype=torch.float16)
        normalized = stable_normalize(value)
        squared_norm = torch.sum(normalized.float() * normalized.float(), dim=-1)

        self.assertTrue(bool(torch.isfinite(normalized).all()))
        self.assertAlmostEqual(float(squared_norm.item()), 1.0, places=3)

    def test_layer_norm_preserves_half_dtype_and_finite_values(self) -> None:
        layer = BiasFree_LayerNorm(4).half()
        value = torch.ones((1, 8, 4), dtype=torch.float16)
        output = layer(value)

        self.assertEqual(output.dtype, torch.float16)
        self.assertTrue(bool(torch.isfinite(output).all()))

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS is unavailable")
    def test_mps_flow_warp_accepts_half_grid(self) -> None:
        device = torch.device("mps")
        value = torch.ones((1, 1, 4, 4), dtype=torch.float16, device=device)
        flow = torch.zeros((1, 4, 4, 2), dtype=torch.float16, device=device)
        output = flow_warp(value, flow)
        torch.mps.synchronize()

        self.assertEqual(output.dtype, torch.float16)
        self.assertTrue(bool(torch.isfinite(output).all().cpu()))


if __name__ == "__main__":
    unittest.main()
