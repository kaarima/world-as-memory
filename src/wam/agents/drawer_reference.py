"""Hand-built policies and closed-form numbers for Task B (which drawer opens).

Two policies a k-bit controller could represent, run in the real
``DrawerRecall`` env, with internal-memory wipes applied the same way as
``FSCAgent`` (after every step, with probability ``wipe``, the memory goes back
to 0):

* ``note``: no memory. Leave the drawer that opened ajar, then open the lowest
  drawer read as ajar (the last drawer if none is).
* ``memory``: no notes. Memory holds the index of the drawer that opened; 0
  means both "drawer 0" and "not found yet" (if it is not drawer 0 the robot
  will still see it open later). Needs ``ceil(log2(N))`` bits.

Closed forms:

* ``memory_success(N, D, w)``: the index found at drawer j >= 1 is written at
  step j and must survive the wipe after every step up to the last delay step,
  N + D - j wipes; a wipe turns the answer into "drawer 0", which is then
  wrong. Drawer 0 is stored for free (memory 0). So
  ``(1 + sum_{j=1}^{N-1} (1 - w)**(N + D - j)) / N``. This is also an upper
  bound for every policy without notes, stochastic ones included
  (``docs/theory.md``, section 5): the free memory state should go to the
  drawer found first, whose index would have to survive the most wipes.
* ``capacity_bound(N, k)``: without notes and with k bits, success is at most
  ``min(1, 2**k / N)`` (the robot can give at most 2^k different answers);
  ``memory_success(N, D, w, k)`` is the same policy with only 2^k answers.
* ``note_success(N, p_up, p_down)``: success of ``note`` when each closed
  drawer reads as ajar with probability ``p_up`` and the ajar one reads as
  closed with probability ``p_down``, reads independent. With the target at i
  it succeeds if no lower drawer reads ajar and i does, or if nothing reads
  ajar and i is the last drawer.
* ``misread_probs(env)``: ``p_up`` and ``p_down`` from the env's read noise and
  the spread of the released note gap (measured, passed in).
"""

from __future__ import annotations

import math

import numpy as np

from ..envs.mj_drawer_recall import CLOSE, CLOSE_AJAR, OPEN0, DrawerRecall, pick_from_pattern


def bits_needed(n_drawers: int) -> int:
    return math.ceil(math.log2(n_drawers))


def memory_success(n: int, delay: int, wipe: float, k_bits: int | None = None) -> float:
    """Best success without notes; with ``k_bits`` below ceil(log2 N) the policy
    can only name 2**k drawers, best the first ones (0 .. 2**k - 1)."""
    m = n if k_bits is None else min(n, 2**k_bits)
    return (1.0 + sum((1.0 - wipe) ** (n + delay - j) for j in range(1, m))) / n


def capacity_bound(n: int, k_bits: int) -> float:
    return min(1.0, 2**k_bits / n)


def note_success(n: int, p_up: float, p_down: float) -> float:
    total = 0.0
    for i in range(n):
        s = (1.0 - p_up) ** i * (1.0 - p_down)
        if i == n - 1:
            s += (1.0 - p_up) ** (n - 1) * p_down
        total += s
    return total / n


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def misread_probs(env: DrawerRecall, gap_mean: float, gap_std: float) -> tuple[float, float]:
    """Per-read misread chance: a shut drawer read as ajar, the ajar one read as shut.

    A shut drawer rests at 0 (only read noise). The ajar drawer rests at a gap
    with mean ``gap_mean`` and spread ``gap_std`` (from ``note_gap_stats``).
    """
    thr = env.note_gap / 2
    p_up = _phi(-thr / env.obs_noise)
    p_down = _phi((thr - gap_mean) / math.hypot(env.obs_noise, gap_std))
    return p_up, p_down


def note_gap_stats(env: DrawerRecall, samples: int = 300) -> tuple[float, float]:
    """Mean and std of where a drawer left ajar comes to rest (no vibration)."""
    gaps = []
    for _ in range(samples):
        env.reset()
        while env.t < env.target:
            env.step(CLOSE)
        env.step(CLOSE_AJAR)
        gaps.append(env.gap(env.target))
    return float(np.mean(gaps)), float(np.std(gaps))


def _act(policy: str, env: DrawerRecall, mem: int) -> tuple[int, int]:
    n, stage = env.n_drawers, env.stage
    if policy == "note":
        if stage < n:
            return (CLOSE_AJAR if env._front else CLOSE), 0
        if stage == n:
            return CLOSE, 0
        return OPEN0 + pick_from_pattern(env._pattern, n), 0
    if policy == "memory":
        if stage < n:
            if env._front:
                mem = stage
            return CLOSE, mem
        if stage == n:
            return CLOSE, mem
        return OPEN0 + mem, mem
    raise ValueError(policy)


def run_policy(env: DrawerRecall, policy: str, episodes: int, wipe: float = 0.0, seed: int = 0) -> dict:
    """Mean success, return, notes and steps of a hand-built policy in ``env``."""
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(episodes):
        env.reset()
        mem, total, done = 0, 0.0, False
        while not done:
            a, mem = _act(policy, env, mem)
            _, r, done = env.step(a)
            total += r
            if wipe > 0 and rng.random() < wipe:
                mem = 0
        stats.append((float(env.success()), total, env.n_marks, env.t))
    s = np.array(stats, dtype=float)
    return {"success": float(s[:, 0].mean()), "return": float(s[:, 1].mean()),
            "marks": float(s[:, 2].mean()), "steps": float(s[:, 3].mean())}
