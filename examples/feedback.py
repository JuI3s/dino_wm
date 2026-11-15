"""python -m examples.feedback --gain 0.7

DINO-WM's CEM on x[t+1] = x[t] + gain * action. No learned model here.
Change run_episode() to try costs, warm starts, or replanning rules.
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageDraw

from planning.cem import CEMPlanner
from planning.objectives import create_objective_fn


def observation(x):
    return {"visual": x, "proprio": x}


class Integrator(torch.nn.Module):
    """Exact nominal dynamics; the executed dynamics may have a different gain."""
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def encode_obs(self, obs):
        return obs

    def rollout(self, obs_0, act):
        x = obs_0["visual"]
        path = torch.cat([x, x[:, -1:] + act.cumsum(1)], dim=1)
        return observation(path), path


def run_episode(seed, gain, taken, mode, open_loop=False):
    torch.manual_seed(seed)
    goal = torch.rand(1, 1, 2) * 4 - 2
    x, memo = torch.zeros_like(goal), None
    cost = create_objective_fn(alpha=0, base=2, mode=mode)
    # Explicit expansion gives the same trajectory cost without an MSE warning.
    def objective(pred, target):
        if mode == "all":
            target = {k: v.expand_as(pred[k]) for k, v in target.items()}
        return cost(pred, target)

    planner = CEMPlanner(horizon=5, topk=10, num_samples=100, opt_steps=10,
        var_scale=1, eval_every=1, wm=Integrator(), action_dim=2,
        objective_fn=objective, evaluator=None, log_filename=None,
        preprocessor=SimpleNamespace(transform_obs=lambda obs: obs),
        wandb_run=SimpleNamespace(log=lambda *args: None))
    path, imagined, replans, milliseconds = [x[0, 0].tolist()], [], 0, 0.0
    while len(path) - 1 < 25 and torch.linalg.vector_norm(x - goal) >= 0.1:
        start = time.perf_counter()
        actions, _ = planner.plan(observation(x), observation(goal), actions=memo)
        milliseconds += 1000 * (time.perf_counter() - start)
        replans += 1
        count = min(taken, 26 - len(path))
        prediction = x + actions[:, :count].cumsum(1)
        for i in range(count):
            x = x + gain * actions[:, i:i + 1]  # Only the environment sees gain.
            path.append(x[0, 0].tolist())
            imagined.append(prediction[0, i].tolist())
            if torch.linalg.vector_norm(x - goal) < 0.1:
                break
        memo = actions[:, count:].detach()  # Shift the previous solution.
        if open_loop:
            break
    error = torch.linalg.vector_norm(x - goal).item()
    return dict(seed=seed, goal=goal[0, 0].tolist(), path=path, imagined=imagined,
        error=error, success=error < 0.1, steps=len(path) - 1, replans=replans,
        planning_ms=milliseconds)


def animate(episodes, gain, output):
    """Fixed seed 0, all controllers, with shared axes; no selected success cases."""
    points = np.array([p for e in episodes.values()
                       for p in e["path"] + e["imagined"] + [e["goal"]]])
    low, high = points.min(0) - .3, points.max(0) + .3
    span = max(high - low)
    frames = []
    for step in range(26):
        frame = Image.new("RGB", (1000, 320), "#f5f5f5")
        draw = ImageDraw.Draw(frame)
        draw.text((15, 12), f"Toy dynamics + repository CEM | actuator gain {gain} | executed step {step}", fill="black")
        for col, (name, episode) in enumerate(episodes.items()):
            def xy(p):
                v = (np.array(p) - low) / span * 185
                return (col * 250 + 30 + v[0], 255 - v[1])
            path = episode["path"][:step + 1]
            draw.text((col * 250 + 15, 40), name, fill="black")
            draw.rectangle((col * 250 + 15, 65, col * 250 + 235, 270), outline="#bbbbbb")
            if len(path) > 1:
                draw.line([xy(p) for p in path], fill="#1976d2", width=3)
            for p, color, radius in [(path[0], "#777777", 4), (episode["goal"], "#228833", 7), (path[-1], "#1976d2", 5)]:
                a, b = xy(p)
                draw.ellipse((a-radius, b-radius, a+radius, b+radius), fill=color)
            if step and episode["imagined"]:
                a, b = xy(episode["imagined"][min(step, len(episode["imagined"])) - 1])
                draw.ellipse((a-5, b-5, a+5, b+5), outline="#ee7733", width=2)
            error = np.linalg.norm(np.array(path[-1]) - episode["goal"])
            draw.text((col * 250 + 15, 280), f"distance {error:.3f}", fill="black")
        draw.text((15, 302), "Blue: actual  |  Orange: predicted endpoint of executed action  |  Green: goal", fill="black")
        frames.append(frame)
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=240, loop=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gain", type=float, default=.7)
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()
    if args.seeds < 1 or args.gain <= 0:
        parser.error("seeds and gain must be positive")
    torch.set_num_threads(1)
    controllers = {"open-loop": (5, "last", True), "MPC k=5, terminal": (5, "last", False),
                   "MPC k=1, terminal": (1, "last", False), "MPC k=1, trajectory": (1, "all", False)}
    # Warm up before collecting timings.
    run_episode(0, args.gain, 5, "last", True)
    results = {name: [run_episode(s, args.gain, *settings) for s in range(args.seeds)]
               for name, settings in controllers.items()}
    print(f"{'Controller':24} {'Success':>8} {'Error':>8} {'Steps':>8} {'Replans':>8} {'Total ms*':>10}")
    for name, episodes in results.items():
        mean = lambda key: np.mean([e[key] for e in episodes])
        print(f"{name:24} {mean('success'):8.0%} {mean('error'):8.3f} {mean('steps'):8.1f} {mean('replans'):8.1f} {mean('planning_ms'):10.2f}")
    print("* Mean per episode. Equal action cap for MPC; different optimization budgets.")
    folder = Path("demo_outputs") / f"gain_{args.gain:g}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.json").write_text(json.dumps(dict(gain=args.gain, horizon=5,
        action_cap=25, samples=100, iterations=10, success_threshold=.1,
        torch_version=torch.__version__, results=results), indent=2))
    animate({name: episodes[0] for name, episodes in results.items()}, args.gain, folder / "feedback.gif")
    print(f"Saved {folder}/feedback.gif and results.json")


if __name__ == "__main__":
    main()
