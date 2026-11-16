"""Pretrained DINO-WM on its actual Wall task, with paired controller comparisons.

python -m benchmarks.wall_control --methods cem blocked_cem prox --episodes 5
Assets and normalization come from the authors' OSF release. No training.
"""
import argparse
import contextlib
import copy
import io
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image, ImageDraw
from torchvision import transforms

from models.visual_world_model import VWorldModel
from models.dino import DinoV2Encoder
from planning.cem import CEMPlanner
from planning.move_blocking import MoveBlockedModel
from planning.objectives import create_objective_fn
from planning.proximal import ProximalPlanner
from planning.hybrid import HybridPlanner
from preprocessor import Preprocessor

ROOT = Path(__file__).resolve().parents[1]
# Wall itself does not need the MuJoCo import in env/__init__.py.
sys.path.insert(0, str(ROOT / 'env'))
from wall.wall_env_wrapper import WallEnvWrapper, DEFAULT_CFG

DINO_REV = '85a24602099d397264d5b30461ad7f3bfd726ca1'


def sync(device):
    if device == 'mps':
        torch.mps.synchronize()
    elif device.startswith('cuda'):
        torch.cuda.synchronize()


def load(assets, device):
    sys.path.insert(0, str(assets / f'dinov2-{DINO_REV}'))
    config_path = assets / 'outputs/wall_single/hydra.yaml'
    cfg = OmegaConf.load(config_path)
    # The official checkpoint contains serialized modules, not just weights.
    payload = torch.load(config_path.parent / 'checkpoints/model_latest.pth',
                         map_location='cpu', weights_only=False)
    print('checkpoint keys:', list(payload), flush=True)
    encoder = DinoV2Encoder(cfg.encoder.name, cfg.encoder.feature_key,
        repo_or_dir=str(assets / f'dinov2-{DINO_REV}'), source='local', pretrained=False)
    encoder.base_model.load_state_dict(torch.load(assets / 'dinov2_vits14_pretrain.pth', weights_only=True))
    with contextlib.redirect_stdout(io.StringIO()):
        wm = VWorldModel(image_size=cfg.img_size, num_hist=cfg.num_hist, num_pred=cfg.num_pred,
            encoder=encoder, predictor=payload['predictor'], decoder=None,
            proprio_encoder=payload['proprio_encoder'], action_encoder=payload['action_encoder'],
            proprio_dim=cfg.proprio_emb_dim, action_dim=cfg.action_emb_dim,
            concat_dim=cfg.concat_dim, num_action_repeat=cfg.num_action_repeat,
            num_proprio_repeat=cfg.num_proprio_repeat)
    wm.to(device)
    wm.eval()
    wm.requires_grad_(False)
    for module in wm.predictor.modules():
        if hasattr(module, 'bias') and isinstance(module.bias, torch.Tensor) and module.bias.ndim == 4:
            module.bias = module.bias.to(device)
    data = assets / 'wall_single'
    states = torch.load(data / 'states.pth', weights_only=True).float()
    actions = torch.load(data / 'actions.pth', weights_only=True).float()
    sm, ss = states.mean((0, 1)), states.std((0, 1))
    am, ast = actions.mean((0, 1)), actions.std((0, 1))
    if not cfg.normalize_action:
        sm, ss, am, ast = torch.zeros_like(sm), torch.ones_like(ss), torch.zeros_like(am), torch.ones_like(ast)
    pre = Preprocessor(am, ast, sm, ss, sm, ss, transforms.Compose([
        transforms.Resize(cfg.img_size), transforms.CenterCrop(cfg.img_size),
        transforms.Normalize([.5] * 3, [.5] * 3)]))
    wall = torch.load(data / 'wall_locations.pth', weights_only=True).unique()
    door = torch.load(data / 'door_locations.pth', weights_only=True).unique()
    assert len(wall) == len(door) == 1, 'This runner targets the released fixed-Wall task'
    env_cfg = copy.deepcopy(DEFAULT_CFG)
    env_cfg.fix_wall_location, env_cfg.fix_door_location = int(wall[0]), int(door[0])
    print(f'Loaded Wall epoch {payload.get("epoch")}, frameskip={cfg.frameskip}, wall={wall.tolist()}, door={door.tolist()}', flush=True)
    return wm, pre, cfg.frameskip, env_cfg


def warmup(wm, args, action_dim):
    """Exclude first-use GPU compilation from controller timing comparisons."""
    for size in (1, args.samples):
        obs = {'visual': torch.zeros(size, 1, 3, 224, 224, device=args.device),
               'proprio': torch.zeros(size, 1, 2, device=args.device)}
        with torch.no_grad():
            z = wm.encode_obs(obs)
            wm.rollout_from_latent(z, torch.zeros(size, args.horizon, action_dim, device=args.device))
        if size == 1 and any(m in args.methods for m in ('prox', 'gradient', 'hybrid')):
            a = torch.zeros(1, args.horizon, action_dim, device=args.device, requires_grad=True)
            pred, _ = wm.rollout_from_latent(z, a)
            torch.autograd.grad(sum(v.square().mean() for v in pred.values()), a)
    sync(args.device)


def batch(obs):
    return {k: np.asarray(v)[None, None] for k, v in obs.items()}


def episode(wm, pre, frameskip, env_cfg, args, method, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = WallEnvWrapper(wall_config=copy.deepcopy(env_cfg), action_gain=args.gain)
    start, goal = env.sample_random_init_goal_states(seed)
    goal_obs, _ = env.prepare(seed, goal)
    obs, _ = env.prepare(seed, start)
    blocked = method == 'blocked_cem'
    model = MoveBlockedModel(wm, frameskip) if blocked else wm
    common = dict(wm=model, action_dim=2 if blocked else 2 * frameskip,
        objective_fn=create_objective_fn(alpha=1, base=2, mode='last'),
        preprocessor=pre, evaluator=None, wandb_run=SimpleNamespace(log=lambda *a: None), log_filename=None)
    if method == 'hybrid':
        planner = HybridPlanner(horizon=args.horizon, num_samples=args.samples, topk=args.elites,
            opt_steps=max(1, args.iters // 2), grad_steps=args.grad_steps, lr=args.lr,
            effort=args.effort, smooth=args.smooth, **common)
    elif method in ('prox', 'gradient'):
        planner = ProximalPlanner(horizon=args.horizon, opt_steps=args.grad_steps, lr=args.lr,
            effort=args.effort if method == 'prox' else 0,
            smooth=args.smooth if method == 'prox' else 0, **common)
    else:
        planner = CEMPlanner(horizon=args.horizon, topk=args.elites, num_samples=args.samples,
            opt_steps=args.iters, var_scale=1, eval_every=1, cache_obs=method != 'uncached',
            time_budget_s=getattr(args, 'time_budget_s', None), **common)
    memo, chunks, plan_seconds, history, controls = None, 0, 0., [], []
    frames = [Image.fromarray(np.asarray(obs['visual']).astype('uint8'))]
    path = [start.tolist()]
    success, final_error = False, float(np.linalg.norm(start - goal))
    while chunks < args.max_chunks and not success:
        sync(args.device)
        before = time.perf_counter()
        actions, _ = planner.plan(batch(obs), batch(goal_obs), actions=memo)
        sync(args.device)
        seconds = time.perf_counter() - before
        plan_seconds += seconds
        take = min(1 if method == 'mpc1' else args.take, args.max_chunks - chunks)
        memo = actions.detach()[:, take:]
        executed = model.expand(actions) if blocked else actions
        physical = pre.denormalize_actions(executed[0, :take].detach().cpu().reshape(-1, 2))
        # Direct execution, with success checked at the same model-chunk boundary
        # as the repository MPC. No inner simulator queries or history replay.
        obses, _, _, info = env.step_multiple(physical)
        obs = {k: v[-1] for k, v in obses.items()}
        state = np.asarray(info['state'][-1])
        metric = env.eval_state(goal, state)
        success, final_error = bool(metric['success']), float(metric['state_dist'])
        chunks += take
        path.extend(np.asarray(info['state']).tolist())
        controls.extend(physical.tolist())
        frames.extend(Image.fromarray(np.asarray(v).astype('uint8')) for v in obses['visual'])
        history.append(dict(chunks=chunks, distance=final_error, planning_s=seconds,
                            predicted_objective=getattr(planner, 'history', None)))
        if getattr(planner, 'budget_stats', None) is not None:
            history[-1]['budget'] = planner.budget_stats
        print(f'{method} seed={seed} chunks={chunks} distance={final_error:.2f} plan={seconds:.2f}s', flush=True)
    # Annotated real simulator frames; no decoder needed.
    for im in frames:
        draw = ImageDraw.Draw(im)
        gx, gy = goal / (env.img_size - 1) * (im.width - 1)
        draw.ellipse((gx-5, gy-5, gx+5, gy+5), outline='green', width=2)
        draw.text((4, 4), f'{method} | seed {seed}', fill='black')
    frames[0].save(args.output / f'{method}_{seed}.gif', save_all=True, append_images=frames[1:], duration=90, loop=0)
    return dict(method=method, seed=seed, start=start.tolist(), goal=goal.tolist(),
        success=success, distance=final_error, chunks=chunks, planning_s=plan_seconds,
        execute_chunks=1 if method == 'mpc1' else args.take,
        history=history, path=path, actions=controls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, default=ROOT / 'demo_outputs/assets')
    parser.add_argument('--output', type=Path, default=ROOT / 'demo_outputs/wall_pilot')
    parser.add_argument('--methods', nargs='+', default=['cem', 'blocked_cem', 'prox'],
                        choices=['cem', 'uncached', 'blocked_cem', 'prox', 'gradient', 'hybrid', 'mpc1'])
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--samples', type=int, default=32)
    parser.add_argument('--elites', type=int, default=8)
    parser.add_argument('--iters', type=int, default=4)
    parser.add_argument('--horizon', type=int, default=5)
    parser.add_argument('--take', type=int, default=5)
    parser.add_argument('--max-chunks', type=int, default=15)
    parser.add_argument('--gain', type=float, default=1.)
    parser.add_argument('--grad-steps', type=int, default=20)
    parser.add_argument('--lr', type=float, default=10.)
    parser.add_argument('--effort', type=float, default=.001)
    parser.add_argument('--smooth', type=float, default=.01)
    args = parser.parse_args()
    if not 0 < args.take <= args.horizon or args.max_chunks < 1:
        parser.error('require 0 < take <= horizon and max-chunks > 0')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    wm, pre, frameskip, env_cfg = load(args.assets, args.device)
    warmup(wm, args, 2 * frameskip)
    records = []
    for i in range(args.episodes):
        for method in args.methods:
            records.append(episode(wm, pre, frameskip, env_cfg, args, method, args.offset + 99*i + 1))
            report = dict(config={k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                torch_version=torch.__version__, frameskip=frameskip, dino_revision=DINO_REV, records=records)
            (args.output / 'results.json').write_text(json.dumps(report, indent=2))
    for method in args.methods:
        group = [r for r in records if r['method'] == method]
        print(method, 'success', np.mean([r['success'] for r in group]),
              'distance', np.mean([r['distance'] for r in group]),
              'mean planning seconds', np.mean([r['planning_s'] for r in group]), flush=True)


if __name__ == '__main__':
    main()
