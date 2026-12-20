"""Hand-built policies and closed-form numbers for Task C (count to K).

Three policies a k-bit controller could represent, run in the real ``CountToK``
env (so token physics and pose noise are the env's own), with internal-memory
wipes applied the same way as ``FSCAgent`` (after every step, with probability
``wipe``, the memory goes back to 0):

* ``tally``: no memory. Press and move a token while fewer than K tokens are
  read on the "done" line, then DONE.
* ``counter``: no notes. Count presses in memory (K + 1 values), DONE at K.
* ``redundant``: both. Memory holds the count, 0 meaning "zero or lost"; when
  it is 0 the count is taken from the tally instead. Reads only matter after a
  wipe (or at the start), and a wipe only matters if the read is then wrong.

Closed forms (see ``docs/theory.md``):

* ``min_notes(K, k)``: least number of tokens a deterministic k-bit policy must
  move to count exactly to K without noise, ``ceil((K + 1) / 2**k) - 1``.
* ``counter_success(K, w)``: ``(1 - w)**K`` for the counter under wipes.
* ``tally_success(K, p_up, p_down)``: success of the tally when each token on
  the "to do" line is read as done with probability ``p_up`` and each done token
  is read as not done with probability ``p_down``, reads independent.
* ``misread_probs``: ``p_up`` and ``p_down`` from the env's pose noise.
"""

from __future__ import annotations

import math

import numpy as np

from ..envs.mj_count_to_k import DONE, PRESS, PRESS_NOTE, CountToK


def bits_needed(k_target: int) -> int:
    return math.ceil(math.log2(k_target + 1))


def min_notes(k_target: int, k_bits: int) -> int:
    """Fewest tokens to move so that (memory state, tokens read) can take K + 1 values."""
    return max(0, math.ceil((k_target + 1) / 2**k_bits) - 1)


def counter_success(k_target: int, wipe: float) -> float:
    return (1.0 - wipe) ** k_target


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def misread_probs(env: CountToK) -> tuple[float, float]:
    """Per-read misread chance of one token: to-do read as done, done read as to-do.

    The read threshold sits half a note offset from both lines. A to-do token
    rests on its line (only read noise); a done token was also placed with
    ``place_noise``. Settling after the drop is ignored.
    """
    margin = env.note_offset / 2
    p_up = _phi(-margin / env.obs_noise)
    p_down = _phi(-margin / math.hypot(env.obs_noise, env.place_noise))
    return p_up, p_down


def tally_success(k_target: int, p_up: float, p_down: float) -> float:
    """Success of ``tally`` with independent per-token misreads.

    With c presses done the read is (c - D) + U, D ~ Bin(c, p_down),
    U ~ Bin(K - c, p_up). Before K the tally only fails by reading K early,
    which needs every to-do token read as done and no done token missed; at K it
    fails unless every done token is seen.
    """
    out = (1.0 - p_down) ** k_target
    for c in range(k_target):
        out *= 1.0 - p_up ** (k_target - c) * (1.0 - p_down) ** c
    return out


def _act(policy: str, k_target: int, read: int, mem: int) -> tuple[int, int]:
    if policy == "tally":
        return (PRESS_NOTE if read < k_target else DONE), 0
    if policy == "counter":
        return (PRESS if mem < k_target else DONE), min(mem + 1, k_target)
    if policy == "redundant":
        est = mem if mem > 0 else read
        return (PRESS_NOTE if est < k_target else DONE), min(est + 1, k_target)
    raise ValueError(policy)


def run_policy(env: CountToK, policy: str, episodes: int, wipe: float = 0.0, seed: int = 0) -> dict:
    """Mean success, return, notes and steps of a hand-built policy in ``env``."""
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(episodes):
        env.reset()
        mem, total, done = 0, 0.0, False
        while not done:
            a, mem = _act(policy, env.k_target, env.obs_index(), mem)
            _, r, done = env.step(a)
            total += r
            if wipe > 0 and rng.random() < wipe:
                mem = 0
        stats.append((float(env.success()), total, env.n_marks, env.t))
    s = np.array(stats, dtype=float)
    return {"success": float(s[:, 0].mean()), "return": float(s[:, 1].mean()),
            "marks": float(s[:, 2].mean()), "steps": float(s[:, 3].mean())}
