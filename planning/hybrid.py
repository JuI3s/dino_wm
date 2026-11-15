"""Use CEM to find a basin, then locally refine the action sequence."""
from planning.cem import CEMPlanner
from planning.proximal import ProximalPlanner


class HybridPlanner:
    def __init__(self, horizon, num_samples, topk, opt_steps, grad_steps, lr,
                 effort, smooth, **common):
        self.search = CEMPlanner(horizon=horizon, num_samples=num_samples, topk=topk,
            opt_steps=opt_steps, var_scale=1, eval_every=1, cache_obs=True, **common)
        self.refine = ProximalPlanner(horizon=horizon, opt_steps=grad_steps,
                                     lr=lr, effort=effort, smooth=smooth, **common)

    def plan(self, obs_0, obs_g, actions=None):
        initial, _ = self.search.plan(obs_0, obs_g, actions=actions)
        actions, lengths = self.refine.plan(obs_0, obs_g, actions=initial)
        self.history = self.refine.history
        return actions, lengths
