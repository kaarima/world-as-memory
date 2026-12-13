"""Toy task: visit each item exactly once.

A 1D corridor holds N items. The agent sees only its own cell (position and
whether an item is there, plus the item's mark). Visiting an item ("collect")
gives +1 the first time and -1 every later time. The episode ends with "done";
ending with uncollected items costs -1 each.

Without memory the agent cannot tell collected from uncollected items, unless
it uses the optional "mark" action to change the world: marking flips a bit on
the item that stays visible in later observations.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LEFT, RIGHT, COLLECT, MARK, DONE = range(5)


@dataclass
class VisitOnce:
    length: int = 8
    n_items: int = 3
    allow_marks: bool = True
    max_steps: int = 64
    seed: int | None = None
    rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def reset(self) -> np.ndarray:
        self.items = np.zeros(self.length, dtype=bool)
        self.items[self.rng.choice(self.length, self.n_items, replace=False)] = True
        self.collected = np.zeros(self.length, dtype=bool)
        self.marks = np.zeros(self.length, dtype=bool)
        self.pos = 0
        self.t = 0
        return self._obs()

    def _obs(self) -> np.ndarray:
        """[normalized position, item here, mark here] – no collected flag."""
        p = self.pos
        return np.array([p / (self.length - 1), float(self.items[p]), float(self.marks[p])])

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        self.t += 1
        reward, done = 0.0, False
        p = self.pos
        if action == LEFT:
            self.pos = max(0, p - 1)
        elif action == RIGHT:
            self.pos = min(self.length - 1, p + 1)
        elif action == COLLECT and self.items[p]:
            reward = -1.0 if self.collected[p] else 1.0
            self.collected[p] = True
        elif action == MARK and self.allow_marks:
            self.marks[p] = True
        elif action == DONE:
            done = True
            reward = -float(np.sum(self.items & ~self.collected))
        if self.t >= self.max_steps and not done:
            done = True
            reward += -float(np.sum(self.items & ~self.collected))
        return self._obs(), reward, done
