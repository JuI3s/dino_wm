"""Proximal-gradient shooting for a frozen, differentiable world model.

Minimize latent goal cost + effort/2 * ||u||^2 + smooth/2 * ||D u||^2.
The quadratic proximal step is exact; backtracking rejects cost increases.
"""
import numpy as np
import torch

from planning.base_planner import BasePlanner
from utils import move_to_device


class ProximalPlanner(BasePlanner):
    def __init__(self, horizon, opt_steps, lr=10., effort=.001, smooth=.01,
                 physical_dim=2, **kwargs):
        super().__init__(**kwargs)
        self.horizon, self.opt_steps, self.lr = horizon, opt_steps, lr
        self.effort, self.smooth, self.physical_dim = effort, smooth, physical_dim

    def plan(self, obs_0, obs_g, actions=None):
        with torch.no_grad():
            z0 = self.wm.encode_obs(move_to_device(self.preprocessor.transform_obs(obs_0), self.device))
            zg = self.wm.encode_obs(move_to_device(self.preprocessor.transform_obs(obs_g), self.device))
        batch = z0['visual'].shape[0]
        u = torch.zeros(batch, self.horizon, self.action_dim, device=self.device)
        if actions is not None:
            u[:, :actions.shape[1]] = actions.detach()
        n = self.horizon * self.action_dim // self.physical_dim
        identity = torch.eye(n)
        difference = identity[1:] - identity[:-1]
        quadratic = self.effort * identity + self.smooth * (difference.T @ difference)

        def regularizer(a):
            physical = a.reshape(batch, n, self.physical_dim)
            return (self.effort * physical.square().sum() +
                    self.smooth * physical.diff(dim=1).square().sum()) / 2

        def cost(a):
            pred, _ = self.wm.rollout_from_latent(z0, a)
            return self.objective_fn(pred, zg).sum()

        self.history, self.forward_calls = [], 0
        step_size = self.lr
        for _ in range(self.opt_steps):
            u = u.detach().requires_grad_(True)
            loss = cost(u)
            self.forward_calls += 1
            gradient, = torch.autograd.grad(loss, u)
            old_total = (loss.detach() + regularizer(u.detach())).item()
            accepted = False
            for _ in range(8):
                # Solve a tiny (25x25 for Wall) quadratic system on CPU.
                prox = torch.linalg.solve(identity + step_size * quadratic, identity).to(self.device)
                trial = (prox @ (u.detach() - step_size * gradient).reshape(batch, n, self.physical_dim)).reshape_as(u)
                with torch.no_grad():
                    trial_loss = cost(trial)
                    self.forward_calls += 1
                    new_total = (trial_loss + regularizer(trial)).item()
                if new_total <= old_total + 1e-7:
                    u = trial
                    self.history.append(new_total)
                    step_size = min(step_size * 1.2, self.lr * 4)
                    accepted = True
                    break
                step_size /= 2
            if not accepted:
                break
        return u.detach(), np.full(batch, np.inf)
