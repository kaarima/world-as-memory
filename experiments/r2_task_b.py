"""R2 Task B (MuJoCo): which drawer opens, recalled after a delay.

Same tabular agents and learner protocol as Task C (k-bit finite-state
controller, Sarsa(lambda = 0.9), optimistic initial values 1.5, two
exploration schedules per cell and seed, the one with the higher mean return
over the last 2000 training episodes reported) on ``DrawerRecall``. Grids:

- ``delay``: N in {2, 4} drawers, delay D in {0, 4, 8, 16} steps, wipes 0 or
  0.03 per step, note cost 0.02. No notes with k in {0, ..., ceil(log2 N)}
  bits; notes with k = 0 and k = ceil(log2 N).
- ``vibration``: notes that decay. N = 4, D in {4, 8, 16}, vibration 0.05 /
  0.1 / 0.15 m/s per delay step, no wipes; notes with k = 0 and 2, and the
  2-bit memory without notes.

Probe: every drawer is pushed shut after step N + D // 2 (during the delay, or
right before the choice when D = 0).

References (``wam.agents.drawer_reference``): the hand-built note policy
(memoryless) and the best policy without notes for the agent's k bits (an upper
bound), in closed form for the delay grid; for the vibration grid the note policy is simulated in
the env with the same vibration (no closed form).

Usage:
    python experiments/r2_task_b.py --out docs/results/r2 [--episodes 20000] [--seeds 3] [--grid delay|vibration]
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from wam.agents import FSCAgent
from wam.agents.drawer_reference import (
    bits_needed,
    memory_success,
    misread_probs,
    note_gap_stats,
    note_success,
    run_policy,
)
from wam.envs.mj_drawer_recall import DrawerRecall

EPS_STARTS = (0.3, 0.1)
Q_INIT = 1.5
LAM = 0.9
MARK_COST = 0.02


def clear_step(n: int, delay: int) -> int:
    return n + delay // 2


def make_env(cfg: dict, seed: int, **extra) -> DrawerRecall:
    return DrawerRecall(n_drawers=cfg["N"], delay=cfg["D"], allow_notes=cfg["notes"],
                        mark_cost=cfg["mark_cost"], vibration=cfg["vibration"], seed=seed, **extra)


def run(cfg: dict) -> dict:
    env = make_env(cfg, cfg["seed"])
    agent = FSCAgent(env.n_obs, env.n_actions, memory_bits=cfg["k"], wipe_prob=cfg["wipe"],
                     lam=LAM, q_init=Q_INIT, seed=cfg["seed"])
    curve = agent.train(env, cfg["episodes"], eps_start=cfg["eps_start"])
    out = dict(cfg)
    out["final_train_return"] = float(np.mean(curve[-2000:]))
    out["eval"] = agent.evaluate(make_env(cfg, 10_000 + cfg["seed"]), cfg["eval_episodes"])
    out["eval_cleared"] = agent.evaluate(
        make_env(cfg, 20_000 + cfg["seed"], clear_notes_at=clear_step(cfg["N"], cfg["D"])),
        cfg["eval_episodes"])
    return out


def note_read_probs(n: int) -> tuple[float, float]:
    env = DrawerRecall(n_drawers=n, delay=0, seed=123)
    return misread_probs(env, *note_gap_stats(env, 2000))


def reference(N: int, D: int, k: int, notes: bool, wipe: float, read_probs) -> dict:
    """Best of the hand-built policies the agent could represent (closed form).

    Note: success note_success(N, p_up, p_down), return 2 * success - 1 - cost.
    Memory: success memory_success(N, D, wipe, k), the best any policy without
    notes can do with k bits (theory section 5); k = 0 is a guess, 1 / N. The
    note policy is hand-built, not an optimum (mixtures are not counted).
    """
    succ = {"memory": memory_success(N, D, wipe, k)}
    options = {"memory": 2 * succ["memory"] - 1}
    if notes:
        succ["note"] = note_success(N, *read_probs[N])
        options["note"] = 2 * succ["note"] - 1 - MARK_COST
    best = max(options, key=options.get)
    return {"policy": best, "return": options[best], "success": succ[best]}


def grid_delay(episodes: int, seeds: int, eval_episodes: int) -> list[dict]:
    read_probs = {n: note_read_probs(n) for n in (2, 4)}
    cells = []
    for N, D, w in itertools.product([2, 4], [0, 4, 8, 16], [0.0, 0.03]):
        b = bits_needed(N)
        cells += [(N, D, False, k, w, 0.0) for k in range(b + 1)]
        cells += [(N, D, True, k, w, 0.0) for k in (0, b)]
    return [dict(c, reference=reference(c["N"], c["D"], c["k"], c["notes"], c["wipe"], read_probs))
            for c in _expand(cells, episodes, seeds, eval_episodes, "delay")]


def grid_vibration(episodes: int, seeds: int, eval_episodes: int) -> list[dict]:
    cells = []
    for D, vib in itertools.product([4, 8, 16], [0.05, 0.1, 0.15]):
        cells += [(4, D, True, 0, 0.0, vib), (4, D, True, 2, 0.0, vib), (4, D, False, 2, 0.0, vib)]
    runs = _expand(cells, episodes, seeds, eval_episodes, "vibration")
    refs = {}
    for D, vib in itertools.product([4, 8, 16], [0.05, 0.1, 0.15]):
        env = DrawerRecall(n_drawers=4, delay=D, vibration=vib, mark_cost=MARK_COST, seed=777)
        sim = run_policy(env, "note", 3000, seed=777)
        refs[(D, vib)] = {"note_success": sim["success"], "note_return": sim["return"],
                          "memory_success": memory_success(4, D, 0.0, 2)}
    return [dict(r, reference=refs[(r["D"], r["vibration"])]) for r in runs]


def _expand(cells, episodes, seeds, eval_episodes, grid) -> list[dict]:
    return [dict(grid=grid, N=N, D=D, notes=n, k=k, wipe=w, vibration=vib, mark_cost=MARK_COST,
                 seed=s, eps_start=e, episodes=episodes, eval_episodes=eval_episodes)
            for (N, D, n, k, w, vib) in cells for s in range(seeds) for e in EPS_STARTS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results/r2")
    ap.add_argument("--episodes", type=int, default=20000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--eval-episodes", type=int, default=300)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--grid", choices=["delay", "vibration"], default="delay")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    make = {"delay": grid_delay, "vibration": grid_vibration}[args.grid]
    with Pool(args.workers) as pool:
        results = pool.map(run, make(args.episodes, args.seeds, args.eval_episodes), chunksize=1)
    meta = {"commit": commit, "q_init": Q_INIT, "lam": LAM, "eps_starts": EPS_STARTS,
            "mark_cost": MARK_COST, "clear_step": "N + D // 2", "max_steps": "N + D + 2",
            "command": f"python experiments/r2_task_b.py --out {args.out} --episodes {args.episodes} "
                       f"--seeds {args.seeds} --eval-episodes {args.eval_episodes} --grid {args.grid}"}
    name = f"b1_{args.grid}"
    (out / f"{name}.json").write_text(json.dumps({"meta": meta, "runs": results}, indent=1))
    print(f"{name}: {len(results)} runs")


if __name__ == "__main__":
    main()
