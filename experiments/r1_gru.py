"""R1 check of H3 with a stronger internal-memory learner: GRU actor-critic.

Usage:
    python experiments/r1_gru.py --out docs/results/r1 [--episodes 96000] [--seeds 5] [--exp e6|e8]

e6: hidden size x (interruptions | memory wipes), 3 items.
e8: GRU scaling in the number of items (corridor of 8, 60 steps, interruptions 0.1),
    the GRU version of e5. Long on CPU: run it from notebooks/r1_gru_scaling.ipynb.
e9: information bottleneck on the carried state of a 64-unit GRU (price beta per nat
    per step), interruptions 0.1: no notes vs notes at cost 0.02 and 0.3.
e9w: e9 without notes, the price ramped up over the first half of training (checks
    whether the e9 collapse without notes is an optimization failure).
e10: e9 with the stabilized bottleneck: noisy carried state clipped to [-1, 1], noise
    scale capped at the prior's, learned prior (mean and scale per unit).
e11: what do the notes carry? e10's cheap-note runs (cost 0.02), with each write sorted
    into new item mark / repeat on a marked cell / breadcrumb on an empty cell, and an
    extra evaluation where breadcrumbs are charged but leave no mark.
e13: is e10's no-notes curve the real trade-off? The no-notes runs at prices 0.003, 0.01
    and 0.03 trained longer (run with --episodes 384000, 4x e10). Compare with the
    hand-built reference (experiments/r1_reference.py). Long on CPU: run it from
    notebooks/r1_long_priced_memory.ipynb.
e14 (main R1 setting from 2026-12-22): e10 with a cost of 0.01 per step, so the free
    40-step time-out found in e11 no longer hides the "all done" memory. Same prices
    and note settings as e10. Long on CPU: notebooks/r1_step_cost.ipynb.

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
    base = dict(BASE, **cfg.get("env", {}))
    env = VisitOnce(**base, allow_marks=cfg["marks"], mark_cost=cfg.get("mark_cost", 0.02),
                    interrupt_prob=cfg["interrupt"], step_cost=cfg.get("step_cost", 0.0),
                    seed=cfg["seed"])
    agent = GRUAgent(base["length"] + 2, N_ACTIONS, hidden=cfg["hidden"], lr=1e-2,
                     wipe_prob=cfg["wipe"], info_cost=cfg.get("info_cost"),
                     info_warmup=cfg.get("info_warmup", 0.0), carry_clip=cfg.get("carry_clip"),
                     max_noise=cfg.get("max_noise"), learned_prior=cfg.get("learned_prior", False),
                     seed=cfg["seed"])
    curve = agent.train(env, cfg["episodes"])
    out = dict(cfg)
    n = cfg["eval_episodes"]
    out["eval"] = agent.evaluate(replace(env, seed=10_000 + cfg["seed"]), n)
    out["eval_greedy"] = agent.evaluate(replace(env, seed=10_000 + cfg["seed"]), n, greedy=True)
    out["eval_scrambled"] = agent.evaluate(
        replace(env, seed=20_000 + cfg["seed"], clear_marks_at=SCRAMBLE_STEP), n)
    if cfg.get("probe_breadcrumbs"):
        out["eval_no_breadcrumbs"] = agent.evaluate(
            replace(env, seed=10_000 + cfg["seed"], block_empty_marks=True), n)
    out["curve"] = [float(np.mean(curve[i:i + 50])) for i in range(0, len(curve), 50)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results/r1")
    ap.add_argument("--episodes", type=int, default=96000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--eval-episodes", type=int, default=500)
    ap.add_argument("--exp", choices=["e6", "e8", "e9", "e9w", "e10", "e11", "e13", "e14"],
                    default="e6")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    cfgs = []
    if args.exp == "e6":
        conds = [(m, h, ip, w) for m, h in itertools.product([False, True], [4, 16, 64])
                 for ip, w in [(0.1, 0.0), (0.0, 0.2)]]
        for (marks, hidden, interrupt, wipe), seed in itertools.product(conds, range(args.seeds)):
            cfgs.append(dict(exp="e6", marks=marks, hidden=hidden, interrupt=interrupt, wipe=wipe,
                             seed=seed, episodes=args.episodes, eval_episodes=args.eval_episodes))
    elif args.exp == "e9":
        notes = [(False, 0.02), (True, 0.02), (True, 0.3)]
        for (marks, cost), beta, seed in itertools.product(
                notes, [0.0, 0.001, 0.003, 0.01, 0.03, 0.1], range(args.seeds)):
            cfgs.append(dict(exp="e9", marks=marks, mark_cost=cost, info_cost=beta, hidden=64,
                             interrupt=0.1, wipe=0.0, seed=seed, episodes=args.episodes,
                             eval_episodes=args.eval_episodes))
    elif args.exp == "e10":
        notes = [(False, 0.02), (True, 0.02), (True, 0.3)]
        for (marks, cost), beta, seed in itertools.product(
                notes, [0.0, 0.001, 0.003, 0.01, 0.03, 0.1], range(args.seeds)):
            cfgs.append(dict(exp="e10", marks=marks, mark_cost=cost, info_cost=beta, hidden=64,
                             carry_clip=1.0, max_noise=1.0, learned_prior=True,
                             interrupt=0.1, wipe=0.0, seed=seed, episodes=args.episodes,
                             eval_episodes=args.eval_episodes))
    elif args.exp == "e14":
        notes = [(False, 0.02), (True, 0.02), (True, 0.3)]
        for (marks, cost), beta, seed in itertools.product(
                notes, [0.0, 0.001, 0.003, 0.01, 0.03, 0.1], range(args.seeds)):
            cfgs.append(dict(exp="e14", marks=marks, mark_cost=cost, info_cost=beta, hidden=64,
                             carry_clip=1.0, max_noise=1.0, learned_prior=True, step_cost=0.01,
                             interrupt=0.1, wipe=0.0, seed=seed, episodes=args.episodes,
                             eval_episodes=args.eval_episodes, probe_breadcrumbs=True))
    elif args.exp == "e11":
        for beta, seed in itertools.product([0.0, 0.003, 0.01, 0.1], range(args.seeds)):
            cfgs.append(dict(exp="e11", marks=True, mark_cost=0.02, info_cost=beta, hidden=64,
                             carry_clip=1.0, max_noise=1.0, learned_prior=True,
                             interrupt=0.1, wipe=0.0, seed=seed, episodes=args.episodes,
                             eval_episodes=args.eval_episodes, probe_breadcrumbs=True))
    elif args.exp == "e13":
        for beta, seed in itertools.product([0.003, 0.01, 0.03], range(args.seeds)):
            cfgs.append(dict(exp="e13", marks=False, mark_cost=0.02, info_cost=beta, hidden=64,
                             carry_clip=1.0, max_noise=1.0, learned_prior=True,
                             interrupt=0.1, wipe=0.0, seed=seed, episodes=args.episodes,
                             eval_episodes=args.eval_episodes))
    elif args.exp == "e9w":
        for beta, seed in itertools.product([0.001, 0.003, 0.01, 0.03], range(args.seeds)):
            cfgs.append(dict(exp="e9w", marks=False, mark_cost=0.02, info_cost=beta,
                             info_warmup=0.5, hidden=64, interrupt=0.1, wipe=0.0, seed=seed,
                             episodes=args.episodes, eval_episodes=args.eval_episodes))
    else:
        for marks, hidden, n, seed in itertools.product([False, True], [16, 64], [2, 3, 4, 5],
                                                        range(args.seeds)):
            cfgs.append(dict(exp="e8", marks=marks, hidden=hidden, interrupt=0.1, wipe=0.0,
                             n_items=n, env=dict(length=8, n_items=n, max_steps=60),
                             seed=seed, episodes=args.episodes, eval_episodes=args.eval_episodes))
    with Pool(args.workers) as pool:
        results = pool.map(run, cfgs)
    meta = {"commit": commit, "base_env": BASE, "scramble_step": SCRAMBLE_STEP,
            "command": "python experiments/r1_gru.py " + " ".join(
                f"--{k.replace('_', '-')} {v}" for k, v in vars(args).items() if k != "workers")}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = {"e6": "e6_gru", "e8": "e8_gru_scaling", "e9": "e9_info_cost",
            "e9w": "e9w_info_warmup", "e10": "e10_info_cost_stable",
            "e11": "e11_note_content", "e13": "e13_long_priced_memory",
            "e14": "e14_step_cost"}[args.exp]
    (out / f"{name}.json").write_text(json.dumps({"meta": meta, "runs": results}, indent=1))
    print(f"{name}: {len(results)} runs")


if __name__ == "__main__":
    main()
