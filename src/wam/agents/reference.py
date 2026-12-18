"""Hand-built cheapest memory for VisitOnce without notes: a reference line.

The "frontier" policy keeps one number, ``f``: how many cells, counted from the
left, it has already dealt with. It walks to cell ``f``; there it collects the
item if there is one and moves the frontier one cell right. When ``f`` reaches the
end it calls DONE. After an interruption it walks back to the frontier. It never
re-collects and never misses an item, so it shows how much return a tiny memory
(``length + 1`` values) can get.

Two ways to price that memory:

* ``discrete_nats``: the ideal. ``f`` is a function of the past, so the information
  it holds at step t is H(f_t); summed over the steps whose state is carried on,
  that is the least any memory with this policy could be charged.
* the same channel as the priced GRU (``noise_scale``): ``f`` is written as a level
  in [-1, 1], carried as ``clip(level + s * eps, -1, 1)`` and read back as the
  nearest level, so noise can corrupt it. The charge is the KL to one Gaussian
  prior shared by all steps (the best one, fitted to the levels), which is what the
  GRU bottleneck pays per unit: 0.5 * log((Var(level) + s^2) / s^2) nats per step.
"""

from __future__ import annotations

import copy

import numpy as np

from ..envs.visit_once import COLLECT, DONE, LEFT, RIGHT


def frontier_step(f: int, pos: int, item: bool, length: int) -> tuple[int, int]:
    """Action and next memory of the frontier policy."""
    if f >= length:
        return DONE, f
    if pos < f:
        return RIGHT, f
    if pos > f:
        return LEFT, f
    return (COLLECT if item else RIGHT), f + 1


def level(f: np.ndarray, length: int) -> np.ndarray:
    return -1.0 + 2.0 * f / length


def decode(c: np.ndarray, length: int) -> np.ndarray:
    return np.clip(np.rint((c + 1.0) * length / 2.0), 0, length).astype(int)


def run_frontier(env, episodes: int, noise_scale: float | None = None,
                 seed: int = 0) -> dict:
    """Run the frontier policy on copies of ``env`` (marks are never used).

    Returns mean return, success and steps, the ideal memory cost
    (``discrete_nats``: sum over carried steps of H(f_t)), and with ``noise_scale``
    the GRU-style channel cost (``channel_nats``, per episode)."""
    rng = np.random.default_rng(seed)
    envs = [copy.deepcopy(env) for _ in range(episodes)]
    for i, e in enumerate(envs):
        e.rng = np.random.default_rng((env.seed or 0) * 100_003 + i)
        e.reset()
    L = env.length
    f = np.zeros(episodes, dtype=int)
    alive = np.ones(episodes, dtype=bool)
    totals = np.zeros(episodes)
    carried_f, carried_n = [], []  # f carried on from each step, per episode
    while alive.any():
        new_f = f.copy()
        for i, e in enumerate(envs):
            if not alive[i]:
                continue
            a, new_f[i] = frontier_step(int(f[i]), e.pos, bool(e.items[e.pos]), L)
            _, r, done = e.step(a)
            totals[i] += r
            alive[i] = not done
        carried_f.append(new_f[alive])
        carried_n.append(int(alive.sum()))
        f = new_f
        if noise_scale is not None:
            c = np.clip(level(f, L) + noise_scale * rng.normal(size=episodes), -1.0, 1.0)
            f = decode(c, L)
    disc = 0.0
    for fs in carried_f:  # H(f_t) over the episodes still running, weighted by their share
        if len(fs):
            p = np.bincount(fs, minlength=L + 1) / len(fs)
            p = p[p > 0]
            disc += len(fs) / episodes * float(-(p * np.log(p)).sum())
    out = {
        "return": float(totals.mean()),
        "success": float(np.mean([e.success() for e in envs])),
        "steps": float(np.mean([e.t for e in envs])),
        "carried_steps": float(sum(carried_n) / episodes),
        "discrete_nats": disc,
    }
    if noise_scale is not None:
        levels = level(np.concatenate([x for x in carried_f if len(x)]), L)
        per_step = 0.5 * np.log((levels.var() + noise_scale**2) / noise_scale**2)
        out["channel_nats"] = float(per_step * out["carried_steps"])
        out["channel_bits_per_step"] = float(per_step / np.log(2))
    return out
