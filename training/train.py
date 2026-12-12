"""Run from the fork root with python -m training.train --help."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import time
import torch

from .data import PROFILES, digest, load_split, sample
from .model import losses, model_for


def save_atomic(value, path):
    tmp = path.with_suffix('.partial')
    torch.save(value, tmp)
    os.replace(tmp, path)


def select_device(name):
    if name != 'auto':
        return name
    return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'


def groups_for(manifest, count):
    """Optionally balance clip collections, e.g. many excerpts of one film."""
    if 'train_groups' not in manifest:
        return []
    labels = manifest['train_groups']
    if not isinstance(labels, list) or len(labels) != count or not all(
            isinstance(item, str) and item.strip() for item in labels):
        raise ValueError('train_groups needs one nonempty label per training clip')
    indices = {}
    for i, label in enumerate(labels):
        indices.setdefault(label, []).append(i)
    return list(indices.values())


def choice(step, seed, count, groups):
    if groups:
        rng = random.Random(seed + step)
        group = groups[(step-1) % len(groups)]
        return rng.choice(group), rng.choice(PROFILES), rng.choice((.15, .35, .15, .6))
    cycle, i = divmod(step-1, count)
    return i, PROFILES[cycle % len(PROFILES)], (.15, .35, .15, .6)[cycle % 4]


def stream_samples(clips, groups, args, start):
    # Only prepare the next CPU sample concurrently. All accelerator work
    # and parameter updates stay on the training thread, in step order.
    def prepare(step):
        index, profile, strength = choice(step, args.seed, len(clips), groups)
        return sample(clips[index], args.crop, args.seed+step, profile), strength
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(prepare, start+1)
        for step in range(start+1, args.steps+1):
            data, strength = pending.result()
            if step < args.steps:
                pending = pool.submit(prepare, step+1)
            yield step, data, strength


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--manifest', type=Path, required=True)
    cli.add_argument('--weights', type=Path, required=True)
    cli.add_argument('--run', type=Path, required=True)
    cli.add_argument('--device', choices=('cpu','mps','cuda','auto'), default='auto')
    cli.add_argument('--steps', type=int, default=420)
    cli.add_argument('--interval', type=int, default=60)
    cli.add_argument('--seed', type=int, default=814)
    cli.add_argument('--crop', type=int, default=64)
    cli.add_argument('--limit', type=int, default=60)
    cli.add_argument('--lr', type=float, default=1e-5)
    cli.add_argument('--edge-weight', type=float, default=0., help='extra weight on edge overshoot')
    cli.add_argument('--refine', action='store_true', help='also train the refinement block at 10%% of lr')
    cli.add_argument('--patience', type=int, default=0, help='stop after N validations without improvement, 0 disables')
    cli.add_argument('--minutes', type=float, default=0, help='finish at the next step after a local runtime budget')
    cli.add_argument('--resume', action='store_true')
    cli.add_argument('--evaluate', action='store_true', help='score weights without optimization')
    args = cli.parse_args()
    if not 0 <= args.edge_weight <= 5 or args.patience < 0 or not 0 <= args.minutes < 1e7:
        cli.error('Use edge weight in [0, 5] and nonnegative patience and minutes')
    if (min(args.steps, args.interval) <= 0 or args.limit < 5 or args.crop < 32 or args.crop % 4
            or not 0 < args.lr < 1 or (args.resume and args.evaluate) or args.seed < 0):
        cli.error('Use positive steps/interval, nonnegative seed, limit >= 5, crop divisible by 4 >= 32 and 0 < lr < 1')
    root = args.run.resolve()
    device = select_device(args.device)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    clips, hashes = load_split(args.manifest, args.crop, args.limit)
    groups = groups_for(json.loads(args.manifest.read_text()), len(clips['train']))
    config = dict(version=1, seed=args.seed, sources=hashes, initial_weights=digest(args.weights),
                  learning_rate=args.lr, crop=args.crop, limit=args.limit, interval=args.interval)
    if args.edge_weight or args.refine or groups:
        config.update(version=2, edge_weight=args.edge_weight, refine=args.refine, groups=groups)
    if args.resume:
        saved = torch.load(root/'latest.pt', map_location='cpu', weights_only=True)
        if saved['config'] != config:
            cli.error('Resume requires the same data, weights, schedule, crop and seed')
    else:
        root.mkdir(parents=True, exist_ok=False)
        (root/'config.json').write_text(json.dumps(config, indent=2))
    model = model_for(args.weights, device, refine=args.refine)
    params = [p for p in model.parameters() if p.requires_grad]
    blocks = [dict(params=[p for k,p in model.named_parameters() if p.requires_grad and not k.startswith('refinement.')])]
    if args.refine:
        blocks.append(dict(params=model.refinement.parameters(), lr=args.lr*.1))
    opt = torch.optim.Adam(blocks, lr=args.lr, foreach=False)
    start, best, best_step = 0, float('inf'), 0
    if args.resume:
        model.load_state_dict(saved['params'])
        opt.load_state_dict(saved['optimizer'])
        start, best, best_step = saved['step'], saved['best'], saved['best_step']
        if not (root/'best.pth').exists() or start >= args.steps:
            cli.error('Resume needs the matching best checkpoint and a higher total step count')
    print(f'{device}, {sum(p.numel() for p in params):,} trainable parameters. Start step {start}.', flush=True)
    clock = time.monotonic()
    def batch(data):
        return [torch.from_numpy(a.copy()).permute(0,3,1,2).contiguous().to(device).float().div_(255.)
                for a in data]
    validation = [batch(sample(clip, args.crop, args.seed + 100000 + i*100+j, profile))
                  for i, clip in enumerate(clips['validation']) for j, profile in enumerate(('clean','camera','web','legacy'))]

    @torch.no_grad()
    def validate(step):
        nonlocal best, best_step
        model.eval()
        metrics = []
        for lr, target, original in validation:
            pred = model(lr[None])[0]
            metrics.append(losses(pred, target, original, .15, args.edge_weight)[1])
        result = torch.stack(metrics).mean(0)
        if not torch.isfinite(result).all():
            raise FloatingPointError('Nonfinite validation')
        score = float(result[0])
        improved = score < best
        if improved:
            best, best_step = score, step
        row = dict(step=step, best_step=best_step, seconds=round(time.monotonic()-clock, 2),
                   **dict(zip(('objective','hybrid_mae','temporal','gradient','raw_mae','edge_excursion','base_objective'),result.tolist())))
        if not args.edge_weight:
            row.pop('edge_excursion')
        print(json.dumps(row), flush=True)
        if not args.evaluate:
            state = {k:v.detach().cpu() for k,v in model.state_dict().items()}
            if improved:
                save_atomic(dict(params=state, step=step, score=score), root/'best.pth')
            save_atomic(dict(config=config, params=state, optimizer=opt.state_dict(), step=step,
                             best=best, best_step=best_step), root/'latest.pt')
        with (root/'metrics.jsonl').open('a') as stream:
            print(json.dumps(row), file=stream)
        model.train()

    if not args.resume:
        validate(0)  # The starting model can win. Never silently promote the last step.
    if args.evaluate:
        return
    for step, data, strength in stream_samples(clips['train'], groups, args, start):
        low, target, original = batch(data)
        opt.zero_grad(set_to_none=True)
        loss, _ = losses(model(low[None])[0], target, original, strength, args.edge_weight)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        if not torch.isfinite(loss) or not torch.isfinite(norm):
            raise FloatingPointError(f'Nonfinite update at step {step}')
        opt.step()
        expired = args.minutes > 0 and time.monotonic() - clock >= args.minutes * 60
        if step % args.interval == 0 or step == args.steps or expired:
            validate(step)
            if expired or (args.patience and step-best_step >= args.patience * args.interval):
                print('Runtime budget reached.' if expired else 'Validation stopped improving.', flush=True)
                break
        elif step % 20 == 0:
            print(f'step {step} in {time.monotonic()-clock:.1f}s', flush=True)
    print(f'Best step {best_step}, validation {best:.8f}.', flush=True)


if __name__ == '__main__':
    main()
