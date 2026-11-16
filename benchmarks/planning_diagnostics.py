"""Separate rollout error, CEM search difficulty, and simulator-oracle planning."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from benchmarks.wall_control import ROOT, DINO_REV, WallEnvWrapper, load, sync, warmup
from utils import move_to_device


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def feature_cost(pred, target):
    return sum((pred[k] - target[k]).square().flatten(1).mean(1)
               for k in ('visual', 'proprio'))


def cem_search(score, horizon, samples, rounds, seed, device, snapshots):
    """The repository's CEM update, with a private sampling RNG and saved means."""
    rng = torch.Generator(device='cpu').manual_seed(seed)
    mu = torch.zeros(horizon, 10, device=device)
    sigma = torch.ones_like(mu)
    trace, outputs = [], {}
    for i in range(1, rounds + 1):
        sync(device)
        before = time.perf_counter()
        actions = torch.randn(samples, horizon, 10, generator=rng).to(device) * sigma + mu
        actions[0] = mu
        losses = score(actions)
        elite = actions[torch.argsort(losses)[:samples // 4]]
        mu, sigma = elite.mean(0), elite.std(0)
        sync(device)
        trace.append(dict(round=i, best_sample_cost=float(losses.min()),
                          round_s=time.perf_counter() - before))
        if i in snapshots:
            # CPU copy adds no objective evaluation and does not consume RNG.
            outputs[i] = dict(actions_normalized=mu.detach().cpu().tolist(),
                              trace=copy.deepcopy(trace), samples=samples,
                              rounds=i, optimizer_seed=seed,
                              candidate_evaluations=samples * i)
    return outputs


class Diagnostics:
    def __init__(self, wm, pre, cfg, device, encode_batch=32):
        self.wm, self.pre, self.cfg, self.device = wm, pre, cfg, device
        self.encode_batch = encode_batch
        self.env = WallEnvWrapper(wall_config=copy.deepcopy(cfg))

    def render(self, state):
        obs, _ = self.env.reset(location=torch.as_tensor(state).clone())
        obs['visual'] = self.env.transform(obs['visual']).permute(1, 2, 0)
        return {k: np.asarray(v) for k, v in obs.items()}

    def encode(self, observations):
        parts = {k: [] for k in ('visual', 'proprio')}
        for j in range(0, len(observations), self.encode_batch):
            batch = {k: np.stack([o[k] for o in observations[j:j + self.encode_batch]])[:, None]
                     for k in parts}
            obs = move_to_device(self.pre.transform_obs(batch), self.device)
            with torch.no_grad():
                z = self.wm.encode_obs(obs)
            for k in parts:
                parts[k].append(z[k])
        return {k: torch.cat(v) for k, v in parts.items()}

    def path(self, start, actions_normalized):
        """Use the exact simulator transition; omit unused intermediate renders."""
        physical = self.pre.denormalize_actions(
            torch.as_tensor(actions_normalized, dtype=torch.float32).reshape(-1, 2)).cpu()
        self.env.dot_position = torch.as_tensor(start).clone()
        states = [self.env.dot_position.clone()]
        for action in physical:
            self.env.dot_position = self.env._calculate_next_position(action * self.env.action_gain)
            states.append(self.env.dot_position.clone())
        return torch.stack(states), physical

    def learned_score(self, actions, initial, goal):
        losses = []
        for chunk in actions.split(self.encode_batch):
            z = {k: v.expand(len(chunk), *v.shape[1:]) for k, v in initial.items()}
            with torch.no_grad():
                pred, _ = self.wm.rollout_from_latent(z, chunk)
                end = {k: v[:, -1:] for k, v in pred.items()}
                losses.append(feature_cost(end, goal))
        return torch.cat(losses)

    def oracle_score(self, actions, start, goal):
        # CEM, normalization and feature objective are unchanged. Only rollout
        # outcomes come from the simulator. Encode terminal observations only.
        observations = []
        for action in actions.detach().cpu():
            path, _ = self.path(start, action)
            observations.append(self.render(path[-1]))
        return feature_cost(self.encode(observations), goal)

    def evaluate(self, result, initial, goal_z, start, goal):
        actions = torch.tensor(result['actions_normalized'], device=self.device)
        with torch.no_grad():
            pred, _ = self.wm.rollout_from_latent(initial, actions[None])
        path, physical = self.path(start, actions.detach().cpu())
        boundaries = [self.render(state) for state in path[::5]]
        truth = self.encode(boundaries)
        terminal = {k: v[-1:] for k, v in truth.items()}
        components = {}
        for k in ('visual', 'proprio'):
            predicted = pred[k][:, -1:]
            actual = terminal[k]
            components[k] = dict(predicted_goal_cost=float((predicted-goal_z[k]).square().mean()),
                                 realized_goal_cost=float((actual-goal_z[k]).square().mean()),
                                 terminal_prediction_mse=float((predicted-actual).square().mean()))
        distances = np.linalg.norm(path.numpy() - np.asarray(goal), axis=1)
        result.update(predicted_cost=sum(v['predicted_goal_cost'] for v in components.values()),
                      realized_cost=sum(v['realized_goal_cost'] for v in components.values()),
                      prediction_mse=sum(v['terminal_prediction_mse'] for v in components.values()),
                      components=components, distance=float(distances[-1]),
                      success=bool(distances[-1] < 4.5), first_chunk_distance=float(distances[5]),
                      best_boundary_distance=float(distances[5::5].min()),
                      path=path.tolist(), actions=physical.tolist())
        return result, pred, truth

    def error_curve(self, result, initial, goal_z, start, goal):
        evaluated, free, truth = self.evaluate(result, initial, goal_z, start, goal)
        actions = torch.tensor(result['actions_normalized'], device=self.device)
        previous_truth = {k: v[:-1] for k, v in truth.items()}
        with torch.no_grad():
            refreshed, _ = self.wm.rollout_from_latent(previous_truth, actions[:, None])
        curves = []
        for i in range(1, len(actions) + 1):
            row = dict(chunk=i, physical_actions=i * 5)
            for k in ('visual', 'proprio'):
                target = truth[k][i:i+1]
                row[f'free_{k}_mse'] = float((free[k][:, i:i+1] - target).square().mean())
                row[f'refreshed_{k}_mse'] = float((refreshed[k][i-1:i, -1:] - target).square().mean())
            row['free_mse'] = row['free_visual_mse'] + row['free_proprio_mse']
            row['refreshed_mse'] = row['refreshed_visual_mse'] + row['refreshed_proprio_mse']
            curves.append(row)
        evaluated['error_curve'] = curves
        return evaluated


def protocol_for(a):
    return dict(
        experiment='Single-decision diagnosis of model error and CEM difficulty',
        seeds=[a.seed_start + 99*i for i in range(a.goals)], horizons_chunks=a.horizons,
        physical_actions_per_chunk=5, action_dim_per_chunk=10,
        terminal_success_distance=4.5, encoder_batch=32,
        settings=dict(baseline=dict(samples=32, rounds=4),
                      wider=dict(samples=128, rounds=4),
                      deeper=dict(samples=32, rounds=16),
                      restarts=dict(samples=32, rounds=4, restarts=4),
                      oracle_baseline=dict(samples=32, rounds=4),
                      oracle_deeper=dict(samples=32, rounds=16)),
        restart_seeds='goal_seed + 1000003*r for r=0,1,2,3; same r=0 seed across horizons and backends',
        initialization='Zero mean and unit standard deviation for every independent search; no warm start.',
        update='Gaussian CEM, quarter-population elites, unbiased standard deviation, include current mean as candidate zero, return final elite mean.',
        nested_search='Baseline is the round-four snapshot of deeper search. Three extra baseline restarts plus that snapshot form the four-restart condition. Select the returned mean with lowest predicted cost.',
        scoring='Same visual-plus-proprioceptive terminal feature MSE for both backends. Simulator oracle changes dynamics predictions only, and uses original rendering/encoders.',
        oracle='Canonical Wall transition, with rendering deferred until terminal scoring. Verified against regular step_multiple before evaluation.',
        execution='Execute every full returned plan for 5*H actions without replanning or early stopping. Terminal success is not MPC episode success.',
        prediction_test='At H=8, compare free rollout and actual-observation-refreshed one-chunk prediction on the exact same baseline-CEM plan and on one independent Gaussian random sequence per goal.',
        random_action_seed='goal_seed + 7000003; normalized independent N(0,1) actions, eight chunks.',
        timing='Fixed evaluation counts, not equal wall-clock time. Record synchronized per-round times. Intermediate snapshot copies and final diagnostics are outside round times.',
        ordering='Horizon order rotates by goal; search-group order (learned deep, wider, extra restarts, oracle deep) rotates by goal+horizon index.',
        scope='20 fresh goals, one wider/deeper optimizer seed and four baseline restarts per goal/horizon. No globally optimal reference or closed-loop causal attribution.',
        device=a.device, torch_version=torch.__version__, platform=platform.platform(),
        mps_fallback=os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK','0'), dino_revision=DINO_REV,
        source_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
            ['benchmarks/planning_diagnostics.py','benchmarks/wall_control.py','planning/cem.py',
             'models/visual_world_model.py','env/wall/envs/wall.py','env/wall/envs/utils.py',
             'env/wall/wall_env_wrapper.py','preprocessor.py']})


def run_goal(d, seed, horizons, goal_index):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    start, goal = d.env.sample_random_init_goal_states(seed)
    goal_obs, _ = d.env.prepare(seed, goal)
    initial_obs, _ = d.env.prepare(seed, start)
    initial, goal_z = d.encode([initial_obs]), d.encode([goal_obs])
    row = dict(seed=seed, start=start.tolist(), goal=goal.tolist(), horizons=[])
    for hi,h in enumerate(horizons[goal_index % len(horizons):]+horizons[:goal_index % len(horizons)]):
        learned = lambda a: d.learned_score(a, initial, goal_z)
        oracle = lambda a: d.oracle_score(a, start, goal_z)
        groups = ['deep','wide','restarts','oracle']
        offset=(goal_index+hi)%len(groups)
        results={}
        for group in groups[offset:]+groups[:offset]:
            if group in ('deep','oracle'):
                snap=cem_search(learned if group=='deep' else oracle,h,32,16,seed,d.device,[4,16])
                names=('baseline','deeper') if group=='deep' else ('oracle_baseline','oracle_deeper')
                results.update({name:snap[k] for name,k in zip(names,[4,16])})
            elif group=='wide':
                results['wider']=cem_search(learned,h,128,4,seed,d.device,[4])[4]
            else:
                for r in range(1,4):
                    results[f'restart_{r}']=cem_search(learned,h,32,4,seed+1000003*r,d.device,[4])[4]
            print(f'  seed={seed} H={h}: {group} search complete',flush=True)
        for name,result in results.items():
            if h==8 and name=='baseline':
                results[name]=d.error_curve(result,initial,goal_z,start,goal)
            else:
                results[name]=d.evaluate(result,initial,goal_z,start,goal)[0]
        pool=['baseline','restart_1','restart_2','restart_3']
        selected=min(pool,key=lambda name:results[name]['predicted_cost'])
        row['horizons'].append(dict(horizon_chunks=h,results=results,restarts_selected=selected))
        print(f'  seed={seed} H={h}: returned plans scored',flush=True)
    generator=torch.Generator().manual_seed(seed+7000003)
    random_plan=dict(actions_normalized=torch.randn(8,10,generator=generator).tolist())
    row['random_sequence']=d.error_curve(random_plan,initial,goal_z,start,goal)
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--goals',type=int,default=20)
    p.add_argument('--seed-start',type=int,default=50001)
    p.add_argument('--horizons',type=int,nargs='+',default=[5,8])
    p.add_argument('--device',default='mps')
    a=p.parse_args()
    if a.goals<1 or sorted(a.horizons)!=[5,8]:p.error('Use positive goal count and horizons 5 and 8.')
    a.output.mkdir(parents=True,exist_ok=True)
    protocol=protocol_for(a);pp=a.output/'protocol.json'
    if pp.exists():
        if json.loads(pp.read_text())!=protocol:raise ValueError('Resume protocol/source differs; use a new directory.')
    else:
        save(pp,protocol)
        save(a.output/'environment.json',dict(python=platform.python_version(),
             git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
             packages={n:importlib.metadata.version(n) for n in ['torch','torchvision','numpy','einops','omegaconf','Pillow']}))
    rf=a.output/'runs.json';rows=json.loads(rf.read_text()) if rf.exists() else []
    done={r['seed'] for r in rows}
    if len(done)!=len(rows) or not done.issubset(protocol['seeds']):raise ValueError('Unexpected saved seeds')
    torch.set_num_threads(4)
    wm,pre,frameskip,cfg=load(a.assets,a.device)
    if frameskip!=5 or wm.num_hist!=1:raise ValueError('Diagnostic requires this one-history, five-action checkpoint')
    for h in a.horizons:
        warmup(wm,SimpleNamespace(device=a.device,samples=32,horizon=h,methods=['cem']),10)
    d=Diagnostics(wm,pre,cfg,a.device)
    print('WARMUP COMPLETE',flush=True)
    for i,seed in enumerate(protocol['seeds']):
        if seed in done:continue
        row=run_goal(d,seed,a.horizons,i)
        rows.append(row);save(rf,rows)
        print(f'{len(rows)}/{a.goals} paired goals saved',flush=True)


if __name__=='__main__':main()
