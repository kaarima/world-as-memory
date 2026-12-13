"""R1 check of H3 with a stronger internal-memory learner: GRU actor-critic.

Usage:
    python experiments/r1_gru.py --out docs/results/r1 [--episodes 96000] [--seeds 5]

Same task as experiments/r1_marks.py (length 6, 3 items, 40 steps, note cost 0.02).
The GRU is evaluated with sampled actions (its training policy); the mark-erasure
probe erases all notes after step 10.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from wam.agents.gru_pg import GRUAgent
from wam.envs.visit_once import N_ACTIONS, VisitOnce

BASE = dict(length=6, n_items=3, max_steps=40)
SCRAMBLE_STEP = 10


def run(cfg: dict) -> dict:
    env = VisitOnce(**BASE, allow_marks=cfg["marks"], mark_cost=0.02,
                    interrupt_prob=cfg["interrupt"], seed=cfg["seed"])
    agent = GRUAgent(BASE["length"] + 2, N_ACTIONS, hidden=cfg["hidden"], lr=1e-2,
                     wipe_prob=cfg["wipe"], seed=cfg["seed"])
    curve = agent.train(env, cfg["episodes"])
    out = dict(cfg)
    n = cfg["eval_episodes"]
    out["eval"] = agent.evaluate(replace(env, seed=10_000 + cfg["seed"]), n)
    out["eval_greedy"] = agent.evaluate(replace(env, seed=10_000 + cfg["seed"]), n, greedy=True)
    out["eval_scrambled"] = agent.evaluate(
        replace(env, seed=20_000 + cfg["seed"], clear_marks_at=SCRAMBLE_STEP), n)
    out["curve"] = [float(np.mean(curve[i:i + 50])) for i in range(0, len(curve), 50)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results/r1")
    ap.add_argument("--episodes", type=int, default=96000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--eval-episodes", type=int, default=500)
    args = ap.parse_args()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    cfgs = []
    conds = [(m, h, ip, w) for m, h in itertools.product([False, True], [4, 16, 64])
             for ip, w in [(0.1, 0.0), (0.0, 0.2)]]
    for (marks, hidden, interrupt, wipe), seed in itertools.product(conds, range(args.seeds)):
        cfgs.append(dict(exp="e6", marks=marks, hidden=hidden, interrupt=interrupt, wipe=wipe,
                         seed=seed, episodes=args.episodes, eval_episodes=args.eval_episodes))
    with Pool() as pool:
        results = pool.map(run, cfgs)
    meta = {"commit": commit, "base_env": BASE, "scramble_step": SCRAMBLE_STEP,
            "command": "python experiments/r1_gru.py " + " ".join(
                f"--{k.replace('_', '-')} {v}" for k, v in vars(args).items())}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "e6_gru.json").write_text(json.dumps({"meta": meta, "runs": results}, indent=1))
    print(f"e6_gru: {len(results)} runs")


if __name__ == "__main__":
    main()
