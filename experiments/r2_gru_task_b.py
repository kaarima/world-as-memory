"""R2 Task B with a GRU actor-critic: is the long-delay failure of the tabular
learner a property of the task or of the learner?

The 2-bit tabular Sarsa learner fails Task B at long delays even without wipes
(4 drawers: 0.76 at D 8, 0.64 at D 16, bound 1.00; ``b1_delay``). Here the same
``DrawerRecall`` env is learned by the NumPy GRU actor-critic of R1 / Task A
(``wam.agents.gru_pg``), input ``encode_drawer_recall`` (one-hot stage, front
drawer open, ajar bit per drawer).

Grid: N in {4, 8} drawers, delay D in {0, 4, 16, 64}, internal wipes w in
{0, 0.03} (the hidden state goes back to zero, as in ``FSCAgent``), note cost
0.02. Arms:

- ``memory``: no notes, hidden 16 and 64;
- ``note``: notes allowed, hidden 16 and 64;
- ``note_memoryless``: notes allowed, hidden 16 reset after every step
  (wipe 1.0), so the policy can only use the ajar drawer (w is irrelevant:
  run once per N, D).

Learning rate per hidden size (16: 1e-2, 64: 3e-3), fixed from a pilot at
N 4, D 16 (no tuning per cell). Reported per run: stochastic evaluation
(500 episodes), the clearing probe (every drawer pushed shut at step
N + D // 2) and the training curve in blocks of 3200 episodes, from which the
report computes episodes to 95 % of the reference.

References (``wam.agents.drawer_reference``): without notes the best any policy
can do, ``memory_success(N, D, w)`` (1.0 without wipes; ``docs/theory.md``
section 5; a GRU above it would be a bug); with notes the hand-built note
policy ``note_success`` (closed form, no wipes needed).

Each finished run is appended to ``b2_gru.partial.jsonl`` so a stopped job
keeps what it has done.

Usage:
    python experiments/r2_gru_task_b.py --out docs/results/r2 [--episodes 96000] [--seeds 3]
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from wam.agents.drawer_reference import memory_success, misread_probs, note_gap_stats, note_success
from wam.agents.gru_pg import GRUAgent
from wam.envs.mj_drawer_recall import DrawerRecall, encode_drawer_recall, encode_size

MARK_COST = 0.02
LR = {16: 1e-2, 64: 3e-3}
BLOCK = 3200  # curve block size in episodes


def clear_step(n: int, delay: int) -> int:
    return n + delay // 2


def make_env(cfg: dict, seed: int, **extra) -> DrawerRecall:
    return DrawerRecall(n_drawers=cfg["N"], delay=cfg["D"], allow_notes=cfg["notes"],
                        mark_cost=MARK_COST, seed=seed, **extra)


def run(cfg: dict) -> dict:
    env = make_env(cfg, cfg["seed"])
    agent = GRUAgent(encode_size(cfg["N"]), env.n_actions, hidden=cfg["hidden"], lr=cfg["lr"],
                     encode=encode_drawer_recall, wipe_prob=cfg["wipe"], seed=cfg["seed"])
    curve = agent.train(env, cfg["episodes"])
    out = dict(cfg)
    n = cfg["eval_episodes"]
    out["eval"] = agent.evaluate(make_env(cfg, 10_000 + cfg["seed"]), n)
    out["eval_cleared"] = agent.evaluate(
        make_env(cfg, 20_000 + cfg["seed"], clear_notes_at=clear_step(cfg["N"], cfg["D"])), n)
    per = BLOCK // agent.batch
    out["curve"] = [float(np.mean(curve[i:i + per])) for i in range(0, len(curve), per)]
    return out


def reference(N: int, D: int, wipe: float, notes: bool, read_probs: dict) -> dict:
    succ = note_success(N, *read_probs[N]) if notes else memory_success(N, D, wipe)
    ret = 2 * succ - 1 - (MARK_COST if notes else 0.0)
    return {"policy": "note" if notes else "memory", "success": succ, "return": ret}


def configs(episodes: int, seeds: int, eval_episodes: int) -> list[dict]:
    arms = []
    for N, D in itertools.product([4, 8], [0, 4, 16, 64]):
        for w, h in itertools.product([0.0, 0.03], [16, 64]):
            arms.append(("memory", N, D, False, h, w))
            arms.append(("note", N, D, True, h, w))
        arms.append(("note_memoryless", N, D, True, 16, 1.0))
    return [dict(arm=a, N=N, D=D, notes=m, hidden=h, wipe=w, lr=LR[h], seed=s,
                 episodes=episodes, eval_episodes=eval_episodes)
            for (a, N, D, m, h, w), s in itertools.product(arms, range(seeds))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results/r2")
    ap.add_argument("--episodes", type=int, default=96000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--eval-episodes", type=int, default=500)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    partial = out / "b2_gru.partial.jsonl"
    done = set()
    results = []
    if partial.exists():
        for line in partial.read_text().splitlines():
            r = json.loads(line)
            results.append(r)
            done.add((r["arm"], r["N"], r["D"], r["hidden"], r["wipe"], r["seed"]))
    cfgs = [c for c in configs(args.episodes, args.seeds, args.eval_episodes)
            if (c["arm"], c["N"], c["D"], c["hidden"], c["wipe"], c["seed"]) not in done]
    cfgs.sort(key=lambda c: -c["D"])  # longest runs first so the pool finishes evenly
    with Pool(args.workers) as pool, partial.open("a") as f:
        for r in pool.imap_unordered(run, cfgs):
            results.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{len(results)} runs done", file=sys.stderr, flush=True)
    read_probs = {}
    for n in (4, 8):
        env = DrawerRecall(n_drawers=n, delay=0, seed=123)
        read_probs[n] = misread_probs(env, *note_gap_stats(env, 2000))
    for r in results:
        r["reference"] = reference(r["N"], r["D"], r["wipe"] if r["arm"] != "note_memoryless" else 0.0,
                                   r["notes"], read_probs)
    meta = {"commit": commit, "mark_cost": MARK_COST, "lr": LR, "curve_block": BLOCK,
            "clear_step": "N + D // 2",
            "command": f"python experiments/r2_gru_task_b.py --out {args.out} --episodes {args.episodes} "
                       f"--seeds {args.seeds} --eval-episodes {args.eval_episodes}"}
    (out / "b2_gru.json").write_text(json.dumps({"meta": meta, "runs": results}, indent=1))
    partial.unlink()
    print(f"b2_gru: {len(results)} runs")


if __name__ == "__main__":
    main()
