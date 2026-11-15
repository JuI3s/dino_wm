"""python -m examples.cache_observation

Exercise the actual VWorldModel/CEM path with tiny, untrained CPU modules.
Counts redundant encoding; checks that caching preserves actions and gradients.
These timings are NOT DINOv2 or pretrained DINO-WM timings.
"""
import contextlib
import io
import time
from types import SimpleNamespace

import torch
from torch import nn

from models.visual_world_model import VWorldModel
from planning.cem import CEMPlanner
from planning.objectives import create_objective_fn


class PatchEncoder(nn.Module):
    name, emb_dim = "tiny", 8

    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3, 8, kernel_size=4, stride=4)

    def forward(self, image):
        return self.patch(image).flatten(2).transpose(1, 2)


class MixTokens(nn.Module):
    def forward(self, x):
        return x + x.mean(dim=1, keepdim=True)


def tiny_world(concat_dim):
    # concat_dim=0 adds action/proprio tokens; =1 appends feature dimensions.
    width = 8 if concat_dim == 0 else 12
    with contextlib.redirect_stdout(io.StringIO()):
        wm = VWorldModel(image_size=16, num_hist=3, num_pred=1,
            encoder=PatchEncoder(), proprio_encoder=nn.Linear(2, 2 if concat_dim else 8),
            action_encoder=nn.Linear(2, 2 if concat_dim else 8), decoder=None,
            predictor=nn.Sequential(nn.Linear(width, width), nn.Tanh(), MixTokens()),
            proprio_dim=2 if concat_dim else 8, action_dim=2 if concat_dim else 8,
            concat_dim=concat_dim, num_action_repeat=1, num_proprio_repeat=1)
    wm.eval()
    wm.requires_grad_(False)
    return wm


def compare(wm, initial, goal):
    frames = 0
    def count_frames(module, inputs):
        nonlocal frames
        frames += inputs[0].shape[0]
    # encode_obs calls encoder.forward directly; hook its first child instead.
    hook = wm.encoder.patch.register_forward_pre_hook(count_frames)
    plans = []
    try:
        for cached in (False, True):
            planner = CEMPlanner(horizon=5, topk=10, num_samples=100, var_scale=1,
                opt_steps=10, eval_every=1, wm=wm, action_dim=2,
                objective_fn=create_objective_fn(alpha=1, base=2), cache_obs=cached,
                preprocessor=SimpleNamespace(transform_obs=lambda obs: obs),
                evaluator=None, wandb_run=SimpleNamespace(log=lambda *args: None), log_filename=None)
            timings, counts = [], []
            for trial in range(4):  # First trial is warmup.
                frames = 0
                torch.manual_seed(7)
                start = time.perf_counter()
                actions, _ = planner.plan(initial, goal)
                if trial:
                    timings.append(1000 * (time.perf_counter() - start))
                    counts.append(frames)
            plans.append(actions)
            print(f"cache={str(cached):5}  encoded frames={counts[0]:4}  median={sorted(timings)[1]:.2f} ms")
        torch.testing.assert_close(plans[0], plans[1], rtol=1e-5, atol=1e-6)
    finally:
        hook.remove()


def check_rollout(wm, initial):
    actions = torch.randn(2, 5, 2, requires_grad=True)
    cached = wm.encode_obs(initial)
    before = {key: value.clone() for key, value in cached.items()}
    raw = wm.rollout(initial, actions)[0]
    latent = wm.rollout_from_latent(cached, actions)[0]
    for key in raw:
        torch.testing.assert_close(raw[key], latent[key])
        torch.testing.assert_close(cached[key], before[key])
    raw_grad = torch.autograd.grad(sum(x.square().sum() for x in raw.values()), actions)[0]
    latent_grad = torch.autograd.grad(sum(x.square().sum() for x in latent.values()), actions)[0]
    torch.testing.assert_close(raw_grad, latent_grad)
    assert raw_grad.abs().sum() > 0, "Action gradients must survive caching"


def main():
    torch.set_num_threads(1)
    torch.manual_seed(3)
    initial = {"visual": torch.randn(2, 1, 3, 16, 16), "proprio": torch.randn(2, 1, 2)}
    goal = {key: torch.randn_like(value) for key, value in initial.items()}
    for concat_dim in (0, 1):
        wm = tiny_world(concat_dim)
        # Also check histories longer than one frame.
        for history in (1, 3):
            obs = {key: value.repeat(1, history, *([1] * (value.ndim - 2))) for key, value in initial.items()}
            check_rollout(wm, obs)
        print(f"\nconcat_dim={concat_dim}; 2 episodes, 100 candidates, 10 CEM iterations")
        compare(wm, initial, goal)
    print("\nPASS: rollouts, action gradients, and CEM actions agree; cached features stay unchanged.")


if __name__ == "__main__":
    main()
