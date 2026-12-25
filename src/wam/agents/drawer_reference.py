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
  the choice trust a non-zero memory (a wipe only ever sets it to 0, so it is
  never wrong), else a drawer read as ajar, else look again one step later,
  else drawer 0.
* ``refresh``: as ``both``, and copy a drawer read as ajar into a zero memory
  at every step, so memory only has to last from the moment the note is lost
  (a note that creeps back out is picked up again).
* ``remark``: as ``refresh``, and during the wait (env with
  ``allow_remark``), when no drawer reads as ajar, nudge the drawer in a
  non-zero memory back out to the note gap: a faint note that reads as shut
  but is not on its catch yet comes back. Two-way repair: the note refills
  memory and memory restores the note. A visible note is left alone: the
  robot only reads ajar or not, and a nudge resets a note that crept further
  out back to the gap, nearer its catch (see ``note_remark``). Drawer 0 is
  the free memory state, so its note is never restored.
* ``note_remark`` (ablation): ``note`` that also nudges a drawer read as
  ajar during the wait. No memory, so it shows how much of ``remark`` is the
  note topping itself up and how much is memory repairing the note.
* ``register`` (control): ``memory`` on bits that wipes never reset and that
  cost no motion. It separates "persistent" from "physical": it is as robust
  to wipes as a note, and vibration or tidying cannot reach it.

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
* ``register_success(N, k)``: the register is only limited by capacity,
  ``min(1, 2**k / N)``, at every delay, wipe rate and vibration.
* ``note_success(N, p_up, p_down)``: success of ``note`` when each closed
  drawer reads as ajar with probability ``p_up`` and the ajar one reads as
  closed with probability ``p_down``, reads independent. With the target at i
  it succeeds if no lower drawer reads ajar and i does, or if nothing reads
  ajar and i is the last drawer.
* ``both_success(N, S*, P_note)``: success of ``both`` when wipes and note
  loss are independent (vibration acts only during the delay, so a note's
  survival q does not depend on which drawer it is on):
  ``(1 + sum_{j>=1} (m_j + (1 - m_j) q)) / N = P_note + (1 - q)(S* - 1/N)``
  with ``q = (N P_note - 1) / (N - 1)`` and P_note the note policy with the
  same second look (up to misreads).
* Offline evaluation: ``note_timelines`` runs the always-write note policy in
  the env and records what the robot sees at every step; ``offline_success``
  then replays ``note`` / ``memory`` / ``both`` / ``refresh`` on those records
  for any wipe rate, with the robot watching or away during the wait. Reading
  the same records for every policy and wipe rate removes simulation noise
  from the differences between them.
* ``info_bound``: an upper bound, up to read noise (a shut drawer misread as
  ajar), for *every* policy that may leave the drawer ajar, any memory size,
  including one that looks again at the choice. After the last wipe (after
  step tau) the robot knows only what it sees later. If it later sees the
  target open in front or reads it ajar, it can answer right. If not, the
  target is a drawer it tried at or before tau; with thresholded reads every
  such "no sign" history is the same, and a note's survival does not depend
  on its drawer, so even a robot told tau answers right with probability at
  most ``1 / (min(tau, N - 1) + 1)`` (``docs/theory.md`` section 6 has the
  inequality, also for drawers left unmarked).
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


def register_success(n: int, k_bits: int | None = None) -> float:
    """Success of the persistent-register control: ``k_bits`` internal bits that
    no wipe touches and that cost no motion. Wipes and vibration do not reach it,
    so only capacity limits it (the free state names drawer 0)."""
    return 1.0 if k_bits is None else capacity_bound(n, k_bits)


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


def _act(policy: str, env: DrawerRecall, mem: int, k_bits: int | None = None) -> tuple[int, int]:
    n, stage = env.n_drawers, env.stage
    if policy in ("note", "note_remark"):
        if stage < n:
            return (CLOSE_AJAR if env._front else CLOSE), 0
        if stage == n:
            if policy == "note_remark" and env.allow_remark and env._pattern:
                return OPEN0 + _lowest(env._pattern), 0
            return CLOSE, 0
        return OPEN0 + pick_from_pattern(env._pattern, n), 0
    if policy in ("memory", "register"):
        if stage < n:
            if env._front and (k_bits is None or stage < 2**k_bits):
                mem = stage
            return CLOSE, mem
        if stage == n:
            return CLOSE, mem
        return OPEN0 + mem, mem
    if policy in ("both", "refresh", "remark"):
        if policy in ("refresh", "remark") and mem == 0 and env._pattern and stage <= n:
            mem = _lowest(env._pattern)
        if stage < n:
            if env._front:
                mem = stage
            return (CLOSE_AJAR if env._front else CLOSE), mem
        if stage == n:
            if policy == "remark" and env.allow_remark and mem and not env._pattern:
                return OPEN0 + mem, mem
            return CLOSE, mem
        if mem:
            return OPEN0 + mem, mem
        if env._pattern:
            return OPEN0 + _lowest(env._pattern), mem
        if env.t == env.n_drawers + env.delay:
            return CLOSE, mem  # look again one step later
        return OPEN0 + mem, mem
    raise ValueError(policy)


def _lowest(pattern: int) -> int:
    return (pattern & -pattern).bit_length() - 1


def note_timelines(env: DrawerRecall, episodes: int) -> dict:
    """Run the always-write note policy and record, for each episode, the target
    and the ajar bits the robot reads at every step up to the choice and one
    step past it (``reads[e, t]``, t = 0 .. N + D + 1): at the choice a robot
    may waste one step (``CLOSE``) and read the drawers again before the
    time-out, so a second look is part of what any policy can see. Read with
    the env watching; pass ``watch=False`` to ``offline_success`` for a robot
    that is away."""
    n, t_choice = env.n_drawers, env.n_drawers + env.delay
    targets = np.zeros(episodes, dtype=int)
    reads = np.zeros((episodes, t_choice + 2), dtype=int)
    for e in range(episodes):
        env.reset()
        targets[e] = env.target
        for t in range(t_choice + 2):
            reads[e, t] = env._pattern
            if t <= t_choice:
                env.step(CLOSE_AJAR if env._front else CLOSE)
    return {"n": n, "delay": env.delay, "target": targets, "reads": reads}


def _lowest_vec(p: np.ndarray, n: int) -> np.ndarray:
    """Lowest set bit per entry (n where none is set)."""
    out = np.full(p.shape, n)
    for i in reversed(range(n)):
        out[(p >> i) & 1 == 1] = i
    return out


def offline_success(tl: dict, policy: str, wipe: float, watch: bool = True, seed: int = 0,
                    per_episode: bool = False) -> dict:
    """Success of a hand-built policy replayed on recorded timelines with wipes
    drawn here (after every step, as in ``run_policy``). Also returns
    ``info_bound`` for the same wipe draws (see the module notes).

    Policies at the choice (step N + D): ``memory`` opens the drawer in
    memory. ``note``: a drawer read as ajar, else look again one step later,
    else the last drawer. ``both`` / ``refresh``: memory first (a non-zero
    memory is never wrong: a wipe only sets it to 0), else a drawer read as
    ajar, else look again, else the drawer in memory (0). ``refresh`` also
    copies a drawer read as ajar into a zero memory at every step before the
    choice (drawer phase included)."""
    n, d = tl["n"], tl["delay"]
    target, reads = tl["target"], tl["reads"].copy()
    E, tc = len(target), n + d
    if not watch:
        reads[:, n:tc] = 0
    rng = np.random.default_rng(seed)
    wiped = rng.random((E, tc + 1)) < wipe  # wipe after step t, t = 0 .. N + D
    mem = np.zeros(E, dtype=int)
    for t in range(tc):
        if t < n and policy in ("memory", "both", "refresh"):
            mem[target == t] = t
        if policy == "refresh":
            seen = (reads[:, t] != 0) & (mem == 0)
            mem[seen] = _lowest_vec(reads[seen, t], n)
        mem[wiped[:, t]] = 0
    r1, r2 = reads[:, tc], reads[:, tc + 1]
    low1, low2 = _lowest_vec(r1, n), _lowest_vec(r2, n)
    second = np.where(r2 != 0, low2, -1)  # after one wasted step
    if policy == "note":
        choice = np.where(r1 != 0, low1, np.where(second >= 0, second, n - 1))
    elif policy == "memory":
        choice = mem
    elif policy in ("both", "refresh"):
        mem2 = np.where(wiped[:, tc], 0, mem)  # memory after the wasted step
        late = np.where(second >= 0, second, mem2)
        choice = np.where(mem != 0, mem, np.where(r1 != 0, low1, late))
    else:
        raise ValueError(policy)
    ok = (choice == target).astype(float)
    bound = _info_bound(target, reads, wiped, n)
    out = {"success": float(ok.mean()), "info_bound": float(bound.mean()), "episodes": int(E)}
    if per_episode:
        out["ok"], out["bound"] = ok, bound
    return out


def _info_bound(target: np.ndarray, reads: np.ndarray, wiped: np.ndarray, n: int) -> np.ndarray:
    """Per-episode upper bound (module notes, ``docs/theory.md`` section 6),
    for a robot that knows all wipe draws in advance and sees every read, but
    must guess when no read after its last wipe shows the target. If the wipe
    after step N + D fires it may answer at once (wipes up to N + D - 1 count,
    reads up to N + D) or look again (that wipe counts too, plus the read at
    N + D + 1), whichever is better."""
    E, T = reads.shape
    tc = T - 2
    steps = np.arange(T)
    sees = ((reads >> target[:, None]) & 1 == 1) | (steps[None, :] == target[:, None])

    def value(w: np.ndarray, last_read: int) -> np.ndarray:
        any_w = w.any(axis=1)
        k = w.shape[1]
        tau = np.where(any_w, k - 1 - np.argmax(w[:, ::-1], axis=1), -1)
        window = (steps[None, :] > tau[:, None]) & (steps[None, :] <= last_read)
        info = (sees & window).any(axis=1)
        guess = 1.0 / (np.clip(tau, 0, n - 1) + 1)  # tau = -1 (no wipe) always has info
        return np.where(info, 1.0, guess)

    stop = value(wiped[:, :tc], tc)
    wait = value(wiped, tc + 1)
    return np.where(wiped[:, tc], np.maximum(stop, wait), wait)


def run_policy(env: DrawerRecall, policy: str, episodes: int, wipe: float = 0.0, seed: int = 0,
               k_bits: int | None = None) -> dict:
    """Mean success, return, notes and steps of a hand-built policy in ``env``.

    ``register`` is the persistent-register control: the ``memory`` policy on
    ``k_bits`` internal bits (all it needs if None) that wipes never reset. It
    leaves no note, so vibration and tidying cannot reach it either."""
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(episodes):
        env.reset()
        mem, total, done = 0, 0.0, False
        while not done:
            a, mem = _act(policy, env, mem, k_bits)
            _, r, done = env.step(a)
            total += r
            if wipe > 0 and rng.random() < wipe and policy != "register":
                mem = 0
        stats.append((float(env.success()), total, env.n_marks, env.t))
    s = np.array(stats, dtype=float)
    return {"success": float(s[:, 0].mean()), "return": float(s[:, 1].mean()),
            "marks": float(s[:, 2].mean()), "steps": float(s[:, 3].mean())}
