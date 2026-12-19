"""Toy task: visit each item exactly once.

A 1D corridor holds N items. The agent sees only its own cell (position and
whether an item is there, plus the item's mark). Visiting an item ("collect")
gives +1 the first time and -1 every later time. The episode ends with "done";
ending with uncollected items costs -1 each.

Without memory the agent cannot tell collected from uncollected items, unless
it changes the world: MARK flips a bit on the item that stays visible in later
observations, and COLLECT_MARK collects and marks in one motion (like putting a
processed object down slightly to the side). Each mark write costs
``mark_cost``.

With probability ``interrupt_prob`` per step the agent is moved to a random
cell (an interruption), so it has to re-identify collected items.
If ``clear_marks_at`` is set, all marks are erased after that step (someone
else tidied the scene): a probe of how much a policy relies on its notes.
With ``combined_note=False`` COLLECT_MARK does not mark (it is a plain
COLLECT), so a note always takes a separate MARK step (ablation).

Every write is sorted into one of three kinds, to check what notes carry:
``n_marks_item`` (a new mark on an unmarked item), ``n_marks_repeat`` (a write on
a cell that is already marked: the world does not change, so it carries no new
information) and ``n_marks_empty`` (a new mark on a cell with no item, a
breadcrumb). With ``block_empty_marks=True`` writes on empty cells are still
charged but leave no mark (a probe of whether breadcrumbs are used).

``step_cost`` (default 0) is charged on every step, so running into the
``max_steps`` time-out costs more than calling DONE as soon as all items are
collected. Without it the time-out is free, and a policy can skip keeping the
"all done" count in memory (finding of E11).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LEFT, RIGHT, COLLECT, MARK, DONE, COLLECT_MARK = range(6)
N_ACTIONS = 6


@dataclass
class VisitOnce:
    length: int = 8
    n_items: int = 3
    allow_marks: bool = True
    max_steps: int = 64
    mark_cost: float = 0.0
    interrupt_prob: float = 0.0
    clear_marks_at: int | None = None
    combined_note: bool = True
    block_empty_marks: bool = False
    step_cost: float = 0.0
    seed: int | None = None
    rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    @property
    def n_obs(self) -> int:
        """Number of distinct discrete observations (see ``obs_index``)."""
        return self.length * 4

    def reset(self) -> np.ndarray:
        self.items = np.zeros(self.length, dtype=bool)
        self.items[self.rng.choice(self.length, self.n_items, replace=False)] = True
        self.collected = np.zeros(self.length, dtype=bool)
        self.marks = np.zeros(self.length, dtype=bool)
        self.pos = 0
        self.t = 0
        self.n_marks = 0
        self.n_marks_item = 0
        self.n_marks_repeat = 0
        self.n_marks_empty = 0
        self.n_recollect = 0
        return self._obs()

    def _obs(self) -> np.ndarray:
        """[normalized position, item here, mark here] – no collected flag."""
        p = self.pos
        return np.array([p / (self.length - 1), float(self.items[p]), float(self.marks[p])])

    def obs_index(self) -> int:
        """Current observation as an integer in [0, n_obs) for tabular agents."""
        p = self.pos
        return p * 4 + 2 * int(self.items[p]) + int(self.marks[p])

    def _write_mark(self) -> float:
        if not self.allow_marks:
            return 0.0
        p = self.pos
        self.n_marks += 1
        if self.marks[p]:
            self.n_marks_repeat += 1
        elif self.items[p]:
            self.n_marks_item += 1
        else:
            self.n_marks_empty += 1
        if self.items[p] or not self.block_empty_marks:
            self.marks[p] = True
        return -self.mark_cost

    def _collect(self) -> float:
        p = self.pos
        if not self.items[p]:
            return 0.0
        reward = -1.0 if self.collected[p] else 1.0
        self.n_recollect += int(self.collected[p])
        self.collected[p] = True
        return reward

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        self.t += 1
        reward, done = -self.step_cost, False
        p = self.pos
        if action == LEFT:
            self.pos = max(0, p - 1)
        elif action == RIGHT:
            self.pos = min(self.length - 1, p + 1)
        elif action == COLLECT:
            reward += self._collect()
        elif action == MARK:
            reward += self._write_mark()
        elif action == COLLECT_MARK:
            reward += self._collect()
            if self.items[p] and self.combined_note:
                reward += self._write_mark()
        elif action == DONE:
            done = True
            reward += -float(np.sum(self.items & ~self.collected))
        if not done and self.interrupt_prob > 0 and self.rng.random() < self.interrupt_prob:
            self.pos = int(self.rng.integers(self.length))
        if self.clear_marks_at is not None and self.t == self.clear_marks_at:
            self.marks[:] = False
        if self.t >= self.max_steps and not done:
            done = True
            reward += -float(np.sum(self.items & ~self.collected))
        return self._obs(), reward, done

    def success(self) -> bool:
        """All items collected (each at least once)."""
        return bool(np.all(self.collected[self.items]))
