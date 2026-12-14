"""R1 first result: do tabular agents learn to mark items when internal memory is scarce?

Usage:
    python experiments/r1_marks.py --out docs/results/r1 [--episodes 20000] [--seeds 5] [--only e4 e5]

Writes one JSON per experiment and figures to docs/figures/. CPU only, a few minutes.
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
from wam.envs.visit_once import N_ACTIONS, VisitOnce

BASE = dict(length=6, n_items=3, max_steps=40)
SCRAMBLE_STEP = 10


def run(cfg: dict) -> dict:
    env = VisitOnce(
        length=cfg.get("length", BASE["length"]),
        n_items=cfg.get("n_items", BASE["n_items"]),
        max_steps=cfg.get("max_steps", BASE["max_steps"]),
        combined_note=cfg.get("combined_note", True),
        allow_marks=cfg["marks"],
        mark_cost=cfg["mark_cost"],
        interrupt_prob=cfg["interrupt"],
        seed=cfg["seed"],
    )
    agent = FSCAgent(
        env.n_obs, N_ACTIONS, memory_bits=cfg["k"], wipe_prob=cfg["wipe"],
        bit_cost=cfg.get("bit_cost", 0.0), seed=cfg["seed"],
    )
    curve = agent.train(env, cfg["episodes"])
    out = dict(cfg)
    out["eval"] = agent.evaluate(replace(env, seed=10_000 + cfg["seed"]), cfg["eval_episodes"])
    scrambled = replace(env, seed=20_000 + cfg["seed"], clear_marks_at=SCRAMBLE_STEP)
    out["eval_scrambled"] = agent.evaluate(scrambled, cfg["eval_episodes"])
    out["final_train_return"] = float(np.mean(curve[-500:]))
    return out


def grid(name: str, episodes: int, seeds: int, eval_episodes: int, **axes) -> list[dict]:
    keys = list(axes)
    cfgs = []
    for values in itertools.product(*axes.values()):
        for seed in range(seeds):
            cfg = dict(zip(keys, values))
            cfg.update(exp=name, seed=seed, episodes=episodes, eval_episodes=eval_episodes)
            cfgs.append(cfg)
    return cfgs


def experiments(episodes: int, seeds: int, eval_episodes: int) -> dict[str, list[dict]]:
    common = dict(episodes=episodes, seeds=seeds, eval_episodes=eval_episodes)
    return {
        # H1 / H3: marks vs internal memory, with and without interruptions
        "e1_memory_vs_marks": grid(
            "e1", marks=[False, True], k=[0, 1, 2, 3], interrupt=[0.0, 0.1],
            mark_cost=[0.02], wipe=[0.0], **common,
        ),
        # H2: does a more expensive note push the agent to internal memory?
        "e2_mark_cost": grid(
            "e2", marks=[True], k=[0, 2], interrupt=[0.0],
            mark_cost=[0.0, 0.1, 0.25, 0.5, 0.9], wipe=[0.0], **common,
        ),
        # H3: internal memory loss
        "e3_memory_wipe": grid(
            "e3", marks=[False, True], k=[2], interrupt=[0.0],
            mark_cost=[0.02], wipe=[0.0, 0.05, 0.2], **common,
        ),
        # Ablation: a note needs its own MARK step (no combined collect-and-mark)
        "e4_separate_note": grid(
            "e4", marks=[True], combined_note=[False, True], k=[0, 1, 2, 3],
            interrupt=[0.0, 0.1], mark_cost=[0.02], wipe=[0.0], **common,
        ),
        # H4: scaling in the number of items (longer corridor, interruptions)
        "e5_scaling": grid(
            "e5", marks=[False, True], n_items=[2, 3, 4, 5], k=[0, 2, 3],
            length=[8], max_steps=[60], interrupt=[0.1], mark_cost=[0.02], wipe=[0.0],
            **common,
        ),
        # Soft memory cost: lambda per held bit per step vs note cost (which memory is used?)
        "e7_bit_cost": grid(
            "e7", marks=[True], k=[2], interrupt=[0.0, 0.1],
            mark_cost=[0.0, 0.1, 0.25, 0.5, 0.9], bit_cost=[0.0, 0.01, 0.03, 0.1],
            wipe=[0.0], **common,
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results/r1")
    ap.add_argument("--episodes", type=int, default=20000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--eval-episodes", type=int, default=500)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--only", nargs="*", default=None, help="experiment prefixes, e.g. e4 e5")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    exps = experiments(args.episodes, args.seeds, args.eval_episodes)
    with Pool(args.workers) as pool:
        for name, cfgs in exps.items():
            if args.only and not any(name.startswith(p) for p in args.only):
                continue
            results = pool.map(run, cfgs)
            meta = {"commit": commit, "base_env": BASE, "scramble_step": SCRAMBLE_STEP,
                    "command": "python experiments/r1_marks.py " + " ".join(
                        f"--{k.replace('_', '-')} {v}" for k, v in vars(args).items()
                        if k not in ("workers", "only")) + f" --only {name[:2]}"}
            (out / f"{name}.json").write_text(json.dumps({"meta": meta, "runs": results}, indent=1))
            print(f"{name}: {len(results)} runs")


if __name__ == "__main__":
    main()
