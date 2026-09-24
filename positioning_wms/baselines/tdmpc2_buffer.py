"""Replay buffer for the vendored TD-MPC2 agent, reproducing ``common/buffer.py`` without torchrl.

Row layout per episode of ``T`` transitions (upstream ``OnlineTrainer.to_td``): ``T+1`` rows
``(obs_t, a_{t-1}, r_{t-1}, terminated_t)`` with NaN action/reward/terminated in row 0.
Sampling reproduces torchrl's ``SliceSampler(num_slices=batch_size, traj_key="episode",
strict_length=True)``: an episode is drawn uniformly, then a start uniformly over its
``L-(H+1)+1`` valid positions, and ``_prepare_batch`` drops row 0 of action/reward/terminated
of each window -- so ``TDMPC2.update`` receives ``obs [H+1,B,O]``, ``action [H,B,A]``,
``reward [H,B,1]``, ``terminated [H,B,1]`` and ``task=None``, exactly as upstream. NaNs never
reach a batch. Whole episodes are evicted FIFO once the capacity is reached.
"""

import torch


class SliceBuffer:
    def __init__(self, capacity, obs_dim, action_dim, horizon, batch_size, device):
        self.capacity, self.horizon, self.batch_size = int(capacity), int(horizon), int(batch_size)
        self.device = torch.device(device)
        self.obs = torch.empty(self.capacity, int(obs_dim), device=self.device)
        self.action = torch.empty(self.capacity, int(action_dim), device=self.device)
        self.reward = torch.empty(self.capacity, device=self.device)
        self.terminated = torch.empty(self.capacity, device=self.device)
        self.episode = torch.full((self.capacity,), -1, dtype=torch.long, device=self.device)
        self._eps, self._starts, self._lengths = (
            [],
            [],
            [],
        )  # per stored episode: id, start row, rows
        self._ptr, self._rows, self._num_eps_added = 0, 0, 0

    @property
    def num_eps(self):
        return len(self._starts)

    def __len__(self):
        return self._rows

    def add_episode(self, obs, actions, rewards, terminated):
        """``obs [T+1, O]``, ``actions [T, A]``, ``rewards [T]``, ``terminated [T]``."""
        obs = torch.as_tensor(obs, dtype=torch.float32)
        n = obs.shape[0]
        if n < self.horizon + 1:
            raise ValueError(f"episode of {n} rows is shorter than horizon+1={self.horizon + 1}")
        if n > self.capacity:
            raise ValueError("episode longer than the buffer")
        idx = (self._ptr + torch.arange(n)) % self.capacity
        # evict every stored episode that owns one of the rows about to be overwritten
        owners = set(self.episode[idx.to(self.device)].tolist()) - {-1}
        if owners:
            keep = [i for i, e in enumerate(self._eps) if e not in owners]
            self._eps = [self._eps[i] for i in keep]
            self._starts = [self._starts[i] for i in keep]
            self._lengths = [self._lengths[i] for i in keep]
        d = idx.to(self.device)
        self.obs[d] = obs.to(self.device)
        self.action[d[0]] = float("nan")
        self.action[d[1:]] = torch.as_tensor(actions, dtype=torch.float32).to(self.device)
        self.reward[d[0]] = float("nan")
        self.reward[d[1:]] = torch.as_tensor(rewards, dtype=torch.float32).to(self.device)
        self.terminated[d[0]] = float("nan")
        self.terminated[d[1:]] = torch.as_tensor(terminated, dtype=torch.float32).to(self.device)
        self.episode[d] = self._num_eps_added
        self._eps.append(self._num_eps_added)
        self._starts.append(self._ptr)
        self._lengths.append(n)
        self._num_eps_added += 1
        self._ptr = (self._ptr + n) % self.capacity
        self._rows = min(self._rows + n, self.capacity)
        return self.num_eps

    def sample(self):
        if self.num_eps == 0:
            raise RuntimeError("empty buffer")
        starts = torch.as_tensor(self._starts, device=self.device)
        lengths = torch.as_tensor(self._lengths, device=self.device)
        ep = torch.randint(self.num_eps, (self.batch_size,), device=self.device)
        n_ok = lengths[ep] - (self.horizon + 1) + 1
        start = starts[ep] + (torch.rand(self.batch_size, device=self.device) * n_ok).floor().long()
        idx = (start.unsqueeze(0) + torch.arange(self.horizon + 1, device=self.device).unsqueeze(1)) % self.capacity
        obs = self.obs[idx]
        action = self.action[idx[1:]]
        reward = self.reward[idx[1:]].unsqueeze(-1)
        terminated = self.terminated[idx[1:]].unsqueeze(-1)
        return obs, action, reward, terminated, None
