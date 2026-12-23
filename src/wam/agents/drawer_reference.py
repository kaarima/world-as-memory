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
* ``both``: leave the drawer ajar *and* keep its index as ``memory`` does; at
  the choice open the lowest drawer read as ajar, else the one in memory.
* ``refresh``: as ``both``, and during the wait copy the lowest drawer read as
  ajar into memory at every step, so memory only has to last from the moment
  the note is lost (a note that creeps back out is picked up again).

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
* ``both_success(N, S*, P_note)``: success of ``both`` when wipes and note
  loss are independent (vibration acts only during the delay, so a note's
  survival q does not depend on which drawer it is on):
  ``(1 + (N - 1) q + (1 - q) sum_{j>=1} m_j) / N = P_note + (1 - q)(S* - 1/N)``
  with ``q = (N P_note - 1) / (N - 1)``.
* Offline evaluation: ``note_timelines`` runs the always-write note policy in
  the env and records what the robot sees at every step; ``offline_success``
  then replays ``note`` / ``memory`` / ``both`` / ``refresh`` on those records
  for any wipe rate, with the robot watching or away during the wait. Reading
  the same records for every policy and wipe rate removes simulation noise
  from the differences between them.
* ``info_bound``: an upper bound, up to read noise (a shut drawer misread as
  ajar), for *every* policy that may leave the drawer ajar, any memory size.
  After the last wipe (after step tau) the robot knows only what it sees
  later. If it later sees the target open in front or reads it ajar, it can
  answer right. If not, the target is a drawer it tried at or before tau, and
  every such drawer is equally likely: a note's survival does not depend on
  its drawer. So even a robot told tau answers right with probability at most
  ``1 / (min(tau, N - 1) + 1)``. Averaging over episodes gives the bound.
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


def both_success(n: int, s_mem: float, p_note: float) -> float:
    q = (n * p_note - 1.0) / (n - 1.0)
    return p_note + (1.0 - q) * (s_mem - 1.0 / n)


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
    if policy in ("both", "refresh"):
        if stage < n:
            if env._front:
                mem = stage
            return (CLOSE_AJAR if env._front else CLOSE), mem
        if stage == n:
            if policy == "refresh" and env._pattern:
                mem = _lowest(env._pattern)
            return CLOSE, mem
        return OPEN0 + (_lowest(env._pattern) if env._pattern else mem), mem
    raise ValueError(policy)


def _lowest(pattern: int) -> int:
    return (pattern & -pattern).bit_length() - 1


def note_timelines(env: DrawerRecall, episodes: int) -> dict:
    """Run the always-write note policy and record, for each episode, the target
    and the ajar bits the robot reads at every step up to the choice
    (``reads[e, t]``, t = 0 .. N + D). Read with the env watching; pass
    ``watch=False`` to ``offline_success`` for a robot that is away."""
    n, t_choice = env.n_drawers, env.n_drawers + env.delay
    targets = np.zeros(episodes, dtype=int)
    reads = np.zeros((episodes, t_choice + 1), dtype=int)
    for e in range(episodes):
        env.reset()
        targets[e] = env.target
        for t in range(t_choice + 1):
            reads[e, t] = env._pattern
            if t < t_choice:
                env.step(CLOSE_AJAR if env._front else CLOSE)
    return {"n": n, "delay": env.delay, "target": targets, "reads": reads}


def _lowest_vec(p: np.ndarray, n: int) -> np.ndarray:
    """Lowest set bit per entry (n where none is set)."""
    out = np.full(p.shape, n)
    for i in reversed(range(n)):
        out[(p >> i) & 1 == 1] = i
    return out


def offline_success(tl: dict, policy: str, wipe: float, watch: bool = True, seed: int = 0) -> dict:
    """Success of a hand-built policy replayed on recorded timelines with wipes
    drawn here (after every step, as in ``run_policy``). Also returns
    ``info_bound`` for the same wipe draws (see the module notes)."""
    n, d = tl["n"], tl["delay"]
    target, reads = tl["target"], tl["reads"].copy()
    E, t_choice = len(target), n + d
    if not watch:
        reads[:, n:t_choice] = 0
    rng = np.random.default_rng(seed)
    wiped = rng.random((E, t_choice)) < wipe  # wipe after step t
    mem = np.zeros(E, dtype=int)
    for t in range(t_choice):
        if t < n and policy in ("memory", "both", "refresh"):
            mem[target == t] = t
        if policy == "refresh" and t >= n:
            seen = reads[:, t] != 0
            mem[seen] = _lowest_vec(reads[seen, t], n)
        mem[wiped[:, t]] = 0
    final = reads[:, t_choice]
    low = _lowest_vec(final, n)
    if policy == "note":
        choice = np.where(final != 0, low, n - 1)
    elif policy == "memory":
        choice = mem
    elif policy in ("both", "refresh"):
        choice = np.where(final != 0, low, mem)
    else:
        raise ValueError(policy)
    # information bound
    any_w = wiped.any(axis=1)
    tau = np.where(any_w, t_choice - 1 - np.argmax(wiped[:, ::-1], axis=1), -1)
    steps = np.arange(t_choice + 1)
    sees_target = ((reads >> target[:, None]) & 1 == 1) | (steps[None, :] == target[:, None])
    info = (sees_target & (steps[None, :] > tau[:, None])).any(axis=1)
    guess = 1.0 / (np.clip(tau, 0, n - 1) + 1)  # tau = -1 (no wipe) always has info
    bound = np.where(info, 1.0, guess)
    return {"success": float(np.mean(choice == target)), "info_bound": float(bound.mean()),
            "episodes": int(E)}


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
