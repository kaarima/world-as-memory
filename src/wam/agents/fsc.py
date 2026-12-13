"""Tabular finite-state controller trained with Sarsa(lambda).

The agent has k bits of internal memory m in {0, ..., 2**k - 1}. At each step
it picks a joint action (env action a, next memory m'), as in Peshkin et al.
(2001) and Toro Icarte et al. (2020). k = 0 is a memoryless (reactive) policy.

Internal memory can be lost: with probability ``wipe_prob`` per step the next
memory is reset to 0 (a restart / handover), whatever the agent wrote.

Works with any env exposing ``reset()``, ``step(a) -> (obs, r, done)``,
``obs_index()``, ``n_obs`` and ``n_actions`` (or a module-level N_ACTIONS
passed as ``n_env_actions``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class FSCAgent:
    n_obs: int
    n_env_actions: int
    memory_bits: int = 0
    alpha: float = 0.1
    gamma: float = 0.99
    lam: float = 0.9
    wipe_prob: float = 0.0
    seed: int | None = None
    rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.n_mem = 2**self.memory_bits
        self.n_states = self.n_obs * self.n_mem
        self.n_joint = self.n_env_actions * self.n_mem
        self.q = np.zeros((self.n_states, self.n_joint))

    def state(self, obs_idx: int, mem: int) -> int:
        return obs_idx * self.n_mem + mem

    def split(self, joint: int) -> tuple[int, int]:
        """Joint action -> (env action, next memory)."""
        return joint // self.n_mem, joint % self.n_mem

    def act(self, s: int, eps: float) -> int:
        if self.rng.random() < eps:
            return int(self.rng.integers(self.n_joint))
        row = self.q[s]
        best = np.flatnonzero(row == row.max())
        return int(self.rng.choice(best))

    def _next_mem(self, m_written: int) -> int:
        if self.wipe_prob > 0 and self.rng.random() < self.wipe_prob:
            return 0
        return m_written

    def run_episode(self, env, eps: float, learn: bool = True) -> dict:
        env.reset()
        mem = 0
        s = self.state(env.obs_index(), mem)
        u = self.act(s, eps)
        trace = np.zeros_like(self.q) if learn else None
        total, done = 0.0, False
        while not done:
            a, m_w = self.split(u)
            _, r, done = env.step(a)
            total += r
            mem = self._next_mem(m_w)
            s2 = self.state(env.obs_index(), mem)
            u2 = self.act(s2, eps)
            if learn:
                target = r if done else r + self.gamma * self.q[s2, u2]
                delta = target - self.q[s, u]
                trace *= self.gamma * self.lam
                trace[s, u] = 1.0  # replacing traces
                self.q += self.alpha * delta * trace
            s, u = s2, u2
        return {
            "return": total,
            "success": float(env.success()),
            "marks": float(getattr(env, "n_marks", 0)),
            "recollect": float(getattr(env, "n_recollect", 0)),
            "steps": float(env.t),
        }

    def train(self, env, episodes: int, eps_start: float = 0.3, eps_end: float = 0.01) -> list[float]:
        returns = []
        for i in range(episodes):
            frac = i / max(1, episodes - 1)
            eps = eps_start + (eps_end - eps_start) * frac
            returns.append(self.run_episode(env, eps)["return"])
        return returns

    def evaluate(self, env, episodes: int = 200) -> dict:
        stats = [self.run_episode(env, eps=0.0, learn=False) for _ in range(episodes)]
        return {k: float(np.mean([st[k] for st in stats])) for k in stats[0]}
