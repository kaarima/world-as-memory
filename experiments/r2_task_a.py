"""R2 Task A (MuJoCo): do tabular agents learn to leave pose notes on real boxes?

Same agent as R1 (k-bit finite-state controller, Sarsa(lambda)), on
``ProcessOnce``: notes are rotated (yaw) or pushed-back (offset) place poses that
settle under MuJoCo contact dynamics and are read back through a noisy pose
estimate. Probe: every box put back in canonical pose after step 10.

``--env gripper`` runs the same agents on ``GripperProcessOnce`` (mocap hand,
weld grasp; a note is charged by its extra motion time, ``time_cost`` per
second) and adds a note-cost crossover: k=2 with time_cost 0.5 and 2.0 (a yaw
note then costs about 0.2 and 0.8).

Usage:
    python experiments/r2_task_a.py --out docs/results/r2 [--episodes 15000] [--seeds 5] [--env gripper]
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

from wam.agents import FSCAgent
from wam.envs.mj_gripper_process_once import GripperProcessOnce
from wam.envs.mj_process_once import N_ACTIONS, ProcessOnce

BASE = dict(n_slots=6, n_objects=3, max_steps=40)
CLEAR_STEP = 10


def make_env(cfg: dict, seed: int, **extra) -> ProcessOnce:
    if cfg.get("env") == "gripper":
        return GripperProcessOnce(
            **BASE, allow_notes=cfg["notes"], note_kind=cfg["kind"], time_cost=cfg["time_cost"],
            interrupt_prob=cfg["interrupt"], seed=seed, **extra,
        )
    return ProcessOnce(
        **BASE, allow_notes=cfg["notes"], note_kind=cfg["kind"], mark_cost=cfg["mark_cost"],
        interrupt_prob=cfg["interrupt"], seed=seed, **extra,
    )


def run(cfg: dict) -> dict:
    env = make_env(cfg, cfg["seed"])
    agent = FSCAgent(env.n_obs, N_ACTIONS, memory_bits=cfg["k"], seed=cfg["seed"])
    curve = agent.train(env, cfg["episodes"])
    out = dict(cfg)
    out["eval"] = agent.evaluate(make_env(cfg, 10_000 + cfg["seed"]), cfg["eval_episodes"])
    out["eval_cleared"] = agent.evaluate(
        make_env(cfg, 20_000 + cfg["seed"], clear_notes_at=CLEAR_STEP), cfg["eval_episodes"]
    )
    out["final_train_return"] = float(np.mean(curve[-500:]))
    if cfg.get("env") == "gripper":
        out["nominal_note_cost"] = env.nominal_note_cost
    return out


def grid_gripper(episodes: int, seeds: int, eval_episodes: int) -> list[dict]:
    cells = [(n, kd, k, ip, 0.05) for n, kd, k, ip in
             list(itertools.product([False, True], ["yaw"], [0, 2], [0.0, 0.1]))
             + list(itertools.product([True], ["offset"], [0, 2], [0.0, 0.1]))]
    cells += [(True, "yaw", 2, ip, tc) for ip in (0.0, 0.1) for tc in (0.5, 2.0)]
    return [dict(env="gripper", notes=n, kind=kd, k=k, interrupt=ip, time_cost=tc, seed=s,
                 episodes=episodes, eval_episodes=eval_episodes)
            for (n, kd, k, ip, tc) in cells for s in range(seeds)]


def grid(episodes: int, seeds: int, eval_episodes: int) -> list[dict]:
    cfgs = []
    main = itertools.product([False, True], ["yaw"], [0, 2], [0.0, 0.1])
    extra = itertools.product([True], ["offset"], [0, 2], [0.0, 0.1])
    for notes, kind, k, interrupt in list(main) + list(extra):
        for seed in range(seeds):
            cfgs.append(dict(notes=notes, kind=kind, k=k, interrupt=interrupt, mark_cost=0.02,
                             seed=seed, episodes=episodes, eval_episodes=eval_episodes))
    return cfgs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results/r2")
    ap.add_argument("--episodes", type=int, default=15000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--eval-episodes", type=int, default=300)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--env", choices=["kinematic", "gripper"], default="kinematic")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    with Pool(args.workers) as pool:
        make = grid_gripper if args.env == "gripper" else grid
        results = pool.map(run, make(args.episodes, args.seeds, args.eval_episodes), chunksize=1)
    meta = {"commit": commit, "base_env": BASE, "clear_step": CLEAR_STEP,
            "command": f"python experiments/r2_task_a.py --out {args.out} --episodes {args.episodes} "
                       f"--seeds {args.seeds} --eval-episodes {args.eval_episodes} --env {args.env}"}
    name = "a3_fsc_gripper" if args.env == "gripper" else "a1_fsc"
    (out / f"{name}.json").write_text(json.dumps({"meta": meta, "runs": results}, indent=1))
    print(f"{name}: {len(results)} runs")


if __name__ == "__main__":
    main()
