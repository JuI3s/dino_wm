"""Paired Wall evaluation with a common time allowance at each decision."""
import argparse
import contextlib
import hashlib
import importlib.metadata
import itertools
import json
import os
import platform
import subprocess
from pathlib import Path
from types import SimpleNamespace

import torch
from benchmarks.wall_control import ROOT, DINO_REV, load, warmup, episode


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def protocol_for(args):
    return dict(
        experiment='Equal planning-time allowance; varying lookahead and optimization rounds',
        horizons_chunks=args.horizons, budgets_s=args.budgets,
        seeds=[args.seed_start + 99 * i for i in range(args.episodes)],
        physical_actions_per_chunk=5, execute_chunks=1, max_chunks=15,
        samples=16, elites=4, max_rounds=10000, cache=True,
        cost='terminal visual plus proprioceptive MSE',
        stopping='Always complete one CEM round. Admit another only if 1.1 times the maximum duration of the last three rounds fits before the deadline.',
        timing='Synchronized elapsed time includes preprocessing, current/goal encoding, sampling, rollout, ranking, and distribution updates. Excludes simulation and video output.',
        budget_scope='Equal allowance per planning call. Actual usage and every overrun are recorded. Total episode compute can differ.',
        plan_output='Final elite mean, as in fixed-round CEM; no change to objective or sampling update.',
        initialization='Shift previous plan, append zeros, reset standard deviation to one at each decision.',
        ordering='Cartesian product of budgets then horizons, cyclically shifted by goal index.',
        selection='Fresh fixed goals; no outcome-dependent tuning. One optimizer seed per goal and setting.',
        device=args.device, torch_version=torch.__version__,
        mps_fallback=os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0'),
        platform=platform.platform(), dino_revision=DINO_REV,
        source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                       for name in ['planning/cem.py', 'benchmarks/wall_control.py',
                                    'benchmarks/compute_budget_sweep.py']})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--episodes', type=int, default=20)
    p.add_argument('--seed-start', type=int, default=40001)
    p.add_argument('--device', default='mps')
    p.add_argument('--horizons', type=int, nargs='+', default=[1, 5, 8])
    p.add_argument('--budgets', type=float, nargs='+', default=[1., 2., 4.])
    a = p.parse_args()
    if a.episodes < 1 or any(h < 1 for h in a.horizons) or any(not 0 < b < float('inf') for b in a.budgets):
        p.error('positive episodes, horizons, and finite budgets are required')
    if len(set(a.horizons)) != len(a.horizons) or len(set(a.budgets)) != len(a.budgets):
        p.error('horizons and budgets must be unique')
    a.output.mkdir(parents=True, exist_ok=True)
    protocol = protocol_for(a)
    pp = a.output / 'protocol.json'
    if pp.exists():
        if json.loads(pp.read_text()) != protocol:
            raise ValueError('Resume protocol differs, including source or runtime. Use a new output directory.')
    else:
        save(pp, protocol)
        save(a.output / 'environment.json', dict(
            python=platform.python_version(), platform=platform.platform(),
            git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            packages={name: importlib.metadata.version(name) for name in
                      ['torch', 'torchvision', 'numpy', 'einops', 'omegaconf', 'gym', 'Pillow']}))
    rf = a.output / 'runs.json'
    rows = json.loads(rf.read_text()) if rf.exists() else []
    keys = [(r['seed'], r['horizon'], r['budget_s']) for r in rows]
    expected = set(itertools.product(protocol['seeds'], a.horizons, a.budgets))
    if len(set(keys)) != len(keys) or not set(keys) <= expected:
        raise ValueError('Duplicate or unexpected saved runs')
    done = set(keys)
    torch.set_num_threads(4)
    wm, pre, frameskip, cfg = load(a.assets, a.device)
    if frameskip != protocol['physical_actions_per_chunk']:
        raise ValueError('Unexpected checkpoint frameskip')
    s = SimpleNamespace(device=a.device, samples=16, elites=4, iters=10000,
        take=1, max_chunks=15, gain=1., methods=['cem'], horizon=1,
        grad_steps=10, lr=10., effort=.001, smooth=.01)
    for h in a.horizons:
        s.horizon = h
        warmup(wm, s, 2 * frameskip)
    print('WARMUP COMPLETE', flush=True)
    settings = list(itertools.product(a.budgets, a.horizons))
    for i, seed in enumerate(protocol['seeds']):
        offset = i % len(settings)
        for budget, h in settings[offset:] + settings[:offset]:
            if (seed, h, budget) in done:
                continue
            s.horizon, s.time_budget_s = h, budget
            s.output = a.output / f'b{budget:g}_h{h}'
            s.output.mkdir(exist_ok=True)
            with (a.output / 'episode_log.txt').open('a') as log, contextlib.redirect_stdout(log):
                r = episode(wm, pre, frameskip, cfg, s, 'cem', seed)
            r.update(horizon=h, budget_s=budget, replans=len(r['history']))
            rows.append(r)
            save(rf, rows)
            print(f"{len(rows)}/{len(expected)}: seed={seed} H={h} budget={budget:g}s, "
                  f"success={r['success']}, distance={r['distance']:.2f}, "
                  f"plans={r['replans']}, planning={r['planning_s']:.2f}s", flush=True)


if __name__ == '__main__':
    main()
