"""R2 Task A with a GRU actor-critic: does a large recurrent memory close the
interruption gap with real boxes too? (R1 E6 showed it does in the toy.)

Same GRU and hyperparameters as experiments/r1_gru.py (e6), on ``ProcessOnce``
(6 slots, 3 boxes, 40 steps, note cost 0.02, yaw notes). Input: one-hot slot,
box here, raw note signal (``encode_process_once``). Clearing probe: every box
put back in canonical pose after step 10.

Each finished run is appended to ``a2_gru.partial.jsonl`` so a stopped job keeps
what it has done. Long on CPU (roughly 15 CPU-minutes per 64-unit run): the full
grid is for notebooks/r2_gru_task_a.ipynb.

Usage:
    python experiments/r2_gru.py --out docs/results/r2 [--episodes 96000] [--seeds 5]
        [--hidden 4 16 64] [--conds interrupt wipe]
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

from wam.agents.gru_pg import GRUAgent
from wam.envs.mj_process_once import N_ACTIONS, ProcessOnce, encode_process_once

BASE = dict(n_slots=6, n_objects=3, max_steps=40, mark_cost=0.02, note_kind="yaw")
CLEAR_STEP = 10


def make_env(cfg: dict, seed: int, **extra) -> ProcessOnce:
    return ProcessOnce(**BASE, allow_notes=cfg["notes"], interrupt_prob=cfg["interrupt"],
                       seed=seed, **extra)


def run(cfg: dict) -> dict:
    env = make_env(cfg, cfg["seed"])
    agent = GRUAgent(BASE["n_slots"] + 2, N_ACTIONS, hidden=cfg["hidden"], lr=1e-2,
                     encode=encode_process_once, wipe_prob=cfg["wipe"], seed=cfg["seed"])
    curve = agent.train(env, cfg["episodes"])
    out = dict(cfg)
    n = cfg["eval_episodes"]
    out["eval"] = agent.evaluate(make_env(cfg, 10_000 + cfg["seed"]), n)
    out["eval_cleared"] = agent.evaluate(
        make_env(cfg, 20_000 + cfg["seed"], clear_notes_at=CLEAR_STEP), n)
    out["curve"] = [float(np.mean(curve[i:i + 50])) for i in range(0, len(curve), 50)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results/r2")
    ap.add_argument("--episodes", type=int, default=96000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--eval-episodes", type=int, default=500)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--hidden", type=int, nargs="+", default=[4, 16, 64])
    ap.add_argument("--conds", nargs="+", choices=["interrupt", "wipe"],
                    default=["interrupt", "wipe"])
    args = ap.parse_args()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    loss = {"interrupt": (0.1, 0.0), "wipe": (0.0, 0.2)}
    conds = [(m, h, *loss[c]) for m, h in itertools.product([False, True], args.hidden)
             for c in args.conds]
    cfgs = [dict(notes=m, hidden=h, interrupt=ip, wipe=w, seed=s, episodes=args.episodes,
                 eval_episodes=args.eval_episodes)
            for (m, h, ip, w), s in itertools.product(conds, range(args.seeds))]
    # longest runs first so the pool finishes evenly
    cfgs.sort(key=lambda c: -c["hidden"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    partial = out / "a2_gru.partial.jsonl"
    results = []
    with Pool(args.workers) as pool, partial.open("a") as f:
        for r in pool.imap_unordered(run, cfgs):
            results.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{len(results)}/{len(cfgs)} done", file=sys.stderr, flush=True)
    meta = {"commit": commit, "base_env": BASE, "clear_step": CLEAR_STEP,
            "command": f"python experiments/r2_gru.py --out {args.out} --episodes {args.episodes} "
                       f"--seeds {args.seeds} --eval-episodes {args.eval_episodes} "
                       f"--hidden {' '.join(map(str, args.hidden))} --conds {' '.join(args.conds)}"}
    (out / "a2_gru.json").write_text(json.dumps({"meta": meta, "runs": results}, indent=1))
    partial.unlink()
    print(f"a2_gru: {len(results)} runs")


if __name__ == "__main__":
    main()
