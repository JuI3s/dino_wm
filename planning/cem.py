import torch
import numpy as np
import math
import time
from einops import rearrange, repeat
from .base_planner import BasePlanner
from utils import move_to_device


class CEMPlanner(BasePlanner):
    def __init__(
        self,
        horizon,
        topk,
        num_samples,
        var_scale,
        opt_steps,
        eval_every,
        wm,
        action_dim,
        objective_fn,
        preprocessor,
        evaluator,
        wandb_run,
        logging_prefix="plan_0",
        log_filename="logs.json",
        cache_obs=False,
        time_budget_s=None,
        **kwargs,
    ):
        super().__init__(
            wm,
            action_dim,
            objective_fn,
            preprocessor,
            evaluator,
            wandb_run,
            log_filename,
        )
        self.horizon = horizon
        self.topk = topk
        self.num_samples = num_samples
        self.var_scale = var_scale
        self.opt_steps = opt_steps
        self.eval_every = eval_every
        self.logging_prefix = logging_prefix
        self.cache_obs = cache_obs
        if time_budget_s is not None and (not math.isfinite(time_budget_s) or time_budget_s <= 0):
            raise ValueError("time_budget_s must be finite and positive")
        if time_budget_s is not None and opt_steps < 1:
            raise ValueError("time-budgeted CEM needs at least one round")
        self.time_budget_s = time_budget_s

    def _sync(self):
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def init_mu_sigma(self, obs_0, actions=None):
        """
        actions: (B, T, action_dim) torch.Tensor, T <= self.horizon
        mu, sigma could depend on current obs, but obs_0 is only used for providing n_evals for now
        """
        n_evals = obs_0["visual"].shape[0]
        sigma = self.var_scale * torch.ones([n_evals, self.horizon, self.action_dim])
        if actions is None:
            mu = torch.zeros(n_evals, 0, self.action_dim)
        else:
            mu = actions
        device = mu.device
        t = mu.shape[1]
        remaining_t = self.horizon - t

        if remaining_t > 0:
            new_mu = torch.zeros(n_evals, remaining_t, self.action_dim)
            mu = torch.cat([mu, new_mu.to(device)], dim=1)
        return mu, sigma

    def plan(self, obs_0, obs_g, actions=None):
        """
        Args:
            actions: normalized
        Returns:
            actions: (B, T, action_dim) torch.Tensor, T <= self.horizon
        """
        timed = self.time_budget_s is not None
        if timed:
            self._sync()
        started = time.perf_counter()
        self.budget_trace = []
        self.budget_stats = None
        trans_obs_0 = move_to_device(
            self.preprocessor.transform_obs(obs_0), self.device
        )
        trans_obs_g = move_to_device(
            self.preprocessor.transform_obs(obs_g), self.device
        )
        # This cache lives for one plan() call: feedback must be re-encoded.
        if self.cache_obs and self.wm.training:
            raise ValueError("cache_obs requires wm.eval() for deterministic features")
        with torch.no_grad():
            z_obs_g = self.wm.encode_obs(trans_obs_g)
            rollout_obs_0 = (
                self.wm.encode_obs(trans_obs_0) if self.cache_obs else trans_obs_0
            )
        rollout = self.wm.rollout_from_latent if self.cache_obs else self.wm.rollout

        mu, sigma = self.init_mu_sigma(obs_0, actions)
        mu, sigma = mu.to(self.device), sigma.to(self.device)
        n_evals = mu.shape[0]
        if timed:
            self._sync()
        preparation_s = time.perf_counter() - started
        durations = []

        for i in range(self.opt_steps):
            # Always finish one round. Later rounds are admitted only if the
            # recent measured cost fits, with 10% headroom. A running GPU batch
            # cannot be interrupted; all overruns are recorded, never hidden.
            if timed and durations:
                estimate = 1.1 * max(durations[-3:])
                if time.perf_counter() - started + estimate > self.time_budget_s:
                    break
            round_started = time.perf_counter() if timed else None
            # optimize individual instances
            losses = []
            for traj in range(n_evals):
                cur_trans_obs_0 = {
                    key: repeat(
                        arr[traj].unsqueeze(0), "1 ... -> n ...", n=self.num_samples
                    )
                    for key, arr in rollout_obs_0.items()
                }
                cur_z_obs_g = {
                    key: repeat(
                        arr[traj].unsqueeze(0), "1 ... -> n ...", n=self.num_samples
                    )
                    for key, arr in z_obs_g.items()
                }
                action = (
                    torch.randn(self.num_samples, self.horizon, self.action_dim).to(
                        self.device
                    )
                    * sigma[traj]
                    + mu[traj]
                )
                action[0] = mu[traj]  # optional: make the first one mu itself
                with torch.no_grad():
                    i_z_obses, i_zs = rollout(cur_trans_obs_0, action)

                loss = self.objective_fn(i_z_obses, cur_z_obs_g)
                topk_idx = torch.argsort(loss)[: self.topk]
                topk_action = action[topk_idx]
                losses.append(loss[topk_idx[0]].item())
                mu[traj] = topk_action.mean(dim=0)
                sigma[traj] = topk_action.std(dim=0)

            self.wandb_run.log(
                {f"{self.logging_prefix}/loss": np.mean(losses), "step": i + 1}
            )
            if timed:
                self._sync()
                finished = time.perf_counter()
                durations.append(finished - round_started)
                self.budget_trace.append(dict(round=i + 1,
                    elapsed_s=finished - started, round_s=durations[-1],
                    best_sample_cost=float(np.mean(losses))))
            if self.evaluator is not None and i % self.eval_every == 0:
                logs, successes, _, _ = self.evaluator.eval_actions(
                    mu, filename=f"{self.logging_prefix}_output_{i+1}"
                )
                logs = {f"{self.logging_prefix}/{k}": v for k, v in logs.items()}
                logs.update({"step": i + 1})
                self.wandb_run.log(logs)
                self.dump_logs(logs)
                if np.all(successes):
                    break  # terminate planning if all success

        if timed:
            self._sync()
            elapsed = time.perf_counter() - started
            self.budget_stats = dict(budget_s=self.time_budget_s,
                preparation_s=preparation_s, elapsed_s=elapsed,
                rounds=len(durations), candidates=len(durations) * self.num_samples * n_evals,
                predicted_chunks=len(durations) * self.num_samples * n_evals * self.horizon,
                overrun_s=max(0., elapsed - self.time_budget_s),
                hit_round_cap=len(durations) == self.opt_steps,
                trace=self.budget_trace)
        return mu, np.full(n_evals, np.inf)  # all actions are valid
