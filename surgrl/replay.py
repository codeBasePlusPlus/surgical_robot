"""Episodic replay buffer with Hindsight Experience Replay (implemented from scratch).

Andrychowicz et al. (2017): a failed episode still shows how to reach the goals the agent *did*
achieve. When a transition (s_t, a_t, s_{t+1}, g) is sampled, with probability
p_her = 1 - 1/(1 + k) its goal g is replaced by an achieved goal from later in the same episode
(the "future" strategy) and the sparse reward is recomputed for that new goal. With k = 4,
80% of each mini-batch is relabelled.

Episodes are stored whole: obs (T+1, o), ag (T+1, g), g (T, g), actions (T, a).
SurRoL episodes end only by the 50-step time limit, so there are no terminal flags: every
transition bootstraps (time limits are not part of the MDP; Pardo et al., 2018).
"""
import numpy as np


class HERBuffer:
    def __init__(self, dims: dict, horizon: int, capacity_episodes: int, reward_fn,
                 her_k: int = 4, use_her: bool = True, rng: np.random.Generator = None):
        self.T, self.size = horizon, capacity_episodes
        self.reward_fn = reward_fn
        self.p_her = (1.0 - 1.0 / (1.0 + her_k)) if use_her else 0.0
        self.rng = rng or np.random.default_rng()
        o, g, a = dims['obs'], dims['goal'], dims['act']
        self.obs = np.zeros((self.size, self.T + 1, o), np.float32)
        self.ag = np.zeros((self.size, self.T + 1, g), np.float32)
        self.g = np.zeros((self.size, self.T, g), np.float32)
        self.actions = np.zeros((self.size, self.T, a), np.float32)
        self.n_stored, self.ptr = 0, 0

    def __len__(self):
        return self.n_stored

    def store_episode(self, ep: dict):
        """Store one episode dict with keys obs, ag, g, actions (shapes as in the module docstring)."""
        i = self.ptr
        self.obs[i], self.ag[i], self.g[i], self.actions[i] = ep['obs'], ep['ag'], ep['g'], ep['actions']
        self.ptr = (self.ptr + 1) % self.size
        self.n_stored = min(self.n_stored + 1, self.size)

    def sample(self, batch_size: int) -> dict:
        """Sample transitions uniformly, then relabel a p_her fraction of the goals with future achieved goals."""
        ep = self.rng.integers(0, self.n_stored, batch_size)
        t = self.rng.integers(0, self.T, batch_size)
        batch = dict(obs=self.obs[ep, t], obs_next=self.obs[ep, t + 1], ag=self.ag[ep, t],
                     ag_next=self.ag[ep, t + 1], g=self.g[ep, t].copy(), actions=self.actions[ep, t])
        her = self.rng.random(batch_size) < self.p_her
        # future index uniformly in (t, T]  (achieved goal after taking a later action)
        future_t = t + 1 + (self.rng.random(batch_size) * (self.T - t)).astype(int)
        future_t = np.minimum(future_t, self.T)
        batch['g'][her] = self.ag[ep[her], future_t[her]]
        batch['rewards'] = self.reward_fn(batch['ag_next'], batch['g']).astype(np.float32)
        batch['relabelled'] = her
        return batch

    def all_obs_goals(self, n_last: int):
        """Observations and goals of the last n_last stored episodes (used to update the normalisers)."""
        idx = (self.ptr - 1 - np.arange(min(n_last, self.n_stored))) % self.size
        return self.obs[idx].reshape(-1, self.obs.shape[-1]), self.g[idx].reshape(-1, self.g.shape[-1])
