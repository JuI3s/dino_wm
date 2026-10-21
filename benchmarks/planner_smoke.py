"""CPU benchmarks of the unmodified repo planners on analytic 2D dynamics.

Run: python benchmarks/planner_smoke.py --output benchmarks/results.json
These are optimizer diagnostics, not DINO-WM task reproductions.
"""
import argparse
import contextlib
import io
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from planning.cem import CEMPlanner
from planning.gd import GDPlanner
from planning.mpc import MPCPlanner
from planning.objectives import create_objective_fn


class Dynamics(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def encode_obs(self, obs):
        return obs

    def rollout(self, obs_0, act):
        x = obs_0['visual'][:, -1:] + act.cumsum(1)
        x = torch.cat([obs_0['visual'], x], 1)
        return {'visual': x, 'proprio': x}, x


class Identity:
    def transform_obs(self, obs):
        return {k: torch.as_tensor(v).float() for k, v in obs.items()}

    def normalize_actions(self, a):
        return a


class Logger:
    def log(self, *args):
        pass


class Feedback:
    frameskip = 1

    def __init__(self, initial, goal, gain):
        self.obs, self.state = initial, initial['visual'][:, 0].numpy()
        self.goal, self.gain = goal, gain
        self.executed_steps = 0

    def get_init_cond(self):
        return self.obs, self.state

    def assign_init_cond(self, obs_0, state_0):
        self.obs, self.state = obs_0, state_0

    def eval_actions(self, actions, *args, **kwargs):
        self.executed_steps += actions.shape[1]
        x = torch.as_tensor(self.state)[:, None] + self.gain * actions.detach().cumsum(1)
        x = torch.cat([torch.as_tensor(self.state)[:, None], x], 1)
        success = (torch.linalg.vector_norm(x[:, -1] - self.goal['visual'][:, 0], dim=-1) < .1).numpy()
        return {}, success, {'visual': x, 'proprio': x}, x.numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='benchmarks/results.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, pre = Dynamics(), Identity()
    objective = create_objective_fn(alpha=0, base=2)
    rows = []
    for seed in range(20):
        generator = torch.Generator().manual_seed(seed)
        initial = torch.zeros(1, 1, 2)
        target = torch.rand(1, 1, 2, generator=generator) * 4 - 2
        obs, goal = ({'visual': x, 'proprio': x} for x in (initial, target))
        common = dict(wm=model, action_dim=2, objective_fn=objective,
                      preprocessor=pre, evaluator=None, wandb_run=Logger(), log_filename=None)
        for method, cls, params in [
            ('cem_100x10', CEMPlanner, dict(topk=10, num_samples=100, var_scale=1, opt_steps=10)),
            ('gd_lr1_30', GDPlanner, dict(action_noise=0, sample_type='randn', lr=1, opt_steps=30)),
            ('gd_lr0.1_30', GDPlanner, dict(action_noise=0, sample_type='randn', lr=.1, opt_steps=30)),
        ]:
            torch.manual_seed(seed)
            planner = cls(horizon=5, eval_every=99999, **params, **common)
            start = time.perf_counter()
            actions, _ = planner.plan(obs, goal)
            elapsed = (time.perf_counter() - start) * 1000
            error = torch.linalg.vector_norm(actions.detach().sum(1) - target[:, 0]).item()
            rows.append(dict(seed=seed, method=method, error=error, ms=elapsed))
            if method == 'cem_100x10':
                mismatch_error = torch.linalg.vector_norm(.7 * actions.detach().sum(1) - target[:, 0]).item()
                rows.append(dict(seed=seed, method='open_loop_gain0.7', error=mismatch_error, ms=elapsed))
        for taken, cost_mode, max_iter in ((1, 'last', 5), (5, 'last', 5), (1, 'all', 5), (1, 'last', 25), (1, 'all', 25)):
            torch.manual_seed(seed)
            feedback = Feedback(obs, goal, gain=.7)
            planner = MPCPlanner(max_iter=max_iter, n_taken_actions=taken,
                sub_planner=dict(target='planning.cem.CEMPlanner', horizon=5, topk=10,
                    num_samples=100, var_scale=1, opt_steps=10, eval_every=99999),
                env=None, **{**common, 'evaluator': feedback,
                    'objective_fn': create_objective_fn(alpha=0, base=2, mode=cost_mode)})
            # Disable inner simulator checks to isolate optimization and outer feedback.
            planner.sub_planner.evaluator = None
            start = time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):
                actions, lengths = planner.plan(obs, goal)
            elapsed = (time.perf_counter() - start) * 1000
            valid = int(lengths[0]) if np.isfinite(lengths[0]) else actions.shape[1]
            error = torch.linalg.vector_norm(.7 * actions[:, :valid].sum(1) - target[:, 0]).item()
            rows.append(dict(seed=seed, method=f'mpc_k{taken}_{cost_mode}_r{max_iter}_gain0.7', error=error,
                ms=elapsed, iterations=planner.iter, replayed_steps=feedback.executed_steps))
    summary = {}
    for method in dict.fromkeys(r['method'] for r in rows):
        group = [r for r in rows if r['method'] == method]
        summary[method] = dict(mean_error=float(np.mean([r['error'] for r in group])),
            success_rate=float(np.mean([r['error'] < .1 for r in group])),
            median_ms=float(np.median([r['ms'] for r in group])))
    result = dict(platform=platform.platform(), torch=torch.__version__, device='cpu',
        seeds=20, horizon=5, success_threshold=.1, summary=summary, raw=rows)
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != 'raw'}, indent=2))


if __name__ == '__main__':
    main()
