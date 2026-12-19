"""Tabular finite-state controller trained with Sarsa(lambda).

The agent has k bits of internal memory m in {0, ..., 2**k - 1}. At each step
it picks a joint action (env action a, next memory m'), as in Peshkin et al.
(2001) and Toro Icarte et al. (2020). k = 0 is a memoryless (reactive) policy.

Internal memory can be lost: with probability ``wipe_prob`` per step the next
memory is reset to 0 (a restart / handover), whatever the agent wrote.

Soft memory cost: with ``bit_cost`` > 0 the agent pays ``bit_cost`` times the
number of set bits in the memory it writes, at every step (a storage cost for
held information, lambda * bits). Memory 0 is free, so the agent can learn to
use fewer bits than it has. The cost is part of the learning signal only;
``run_episode`` reports the task return and the memory cost separately.

``q_init`` sets every initial action value (0 by default). An optimistic value
(above any reachable return) makes the greedy policy try every joint action in
a state before settling, which tabular agents need when a note only works if it
is written every time (Task C, the tally).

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
    bit_cost: float = 0.0
    q_init: float = 0.0
    seed: int | None = None
    rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.n_mem = 2**self.memory_bits
        self.n_states = self.n_obs * self.n_mem
        self.n_joint = self.n_env_actions * self.n_mem
        self.q = np.full((self.n_states, self.n_joint), float(self.q_init))
        self.popcount = np.array([bin(m).count("1") for m in range(self.n_mem)], dtype=float)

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
        mem_cost, bits_held, n_steps = 0.0, 0.0, 0
        while not done:
            a, m_w = self.split(u)
            _, r, done = env.step(a)
            total += r
            bits_held += self.popcount[m_w]
            n_steps += 1
            c = self.bit_cost * self.popcount[m_w]
            mem_cost += c
            r = r - c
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
            "mem_cost": mem_cost,
            "bits_held": bits_held / max(1, n_steps),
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
