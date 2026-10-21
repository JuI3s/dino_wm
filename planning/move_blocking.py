"""Hold a physical command constant inside each learned-model time step."""
import torch


class MoveBlockedModel(torch.nn.Module):
    def __init__(self, wm, frameskip):
        super().__init__()
        self.wm, self.frameskip = wm, frameskip
        self.eval()

    def encode_obs(self, obs):
        return self.wm.encode_obs(obs)

    def expand(self, actions):
        # [ax, ay] -> [ax, ay, ax, ay, ...] for the trained action encoder.
        return actions.repeat(1, 1, self.frameskip)

    def rollout(self, obs, actions):
        return self.wm.rollout(obs, self.expand(actions))

    def rollout_from_latent(self, obs, actions):
        return self.wm.rollout_from_latent(obs, self.expand(actions))
