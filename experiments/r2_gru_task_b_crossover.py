"""Learned agents on the Task B crossover map (wipes x vibration).

Same ``DrawerRecall`` env as ``r2_task_b_crossover.py`` (N 4, shut drawers on
their catch, robot watching during the delay), learned by the NumPy GRU
actor-critic (``wam.agents.gru_pg``), as in ``r2_gru_task_b.py``. Arms:

- ``note``: GRU (hidden 16) that may leave the drawer ajar;
- ``memory``: GRU (hidden 16), no notes; must stay at or below S*;
- ``note_memoryless``: notes allowed, hidden state reset every step, so it can
  only use the note (run once per vibration level and delay);
- ``note_remark`` (only with ``--remark``, then the only arm): ``note`` plus the
  re-mark action during the wait (``allow_remark=True``), so the GRU may nudge
  a drawer that is still off its catch back to the note gap.

Per run: stochastic evaluation on ``--eval-episodes`` (in batches of 500) and
two clearing probes, every drawer pushed shut early (after step N + D // 4) or
late (after step N + 3 D // 4) in the wait. A policy that refreshes an
internal copy from the note keeps more when the note is cleared late.

Cells are given as ``wipe:vibration`` pairs; references for each cell come
from ``b3_map.json`` in the report. Each finished run is appended to
``<name>.partial.jsonl`` (default ``b4_gru_map``).

Usage:
    python experiments/r2_gru_task_b_crossover.py --out docs/results/r2 \
        --cells 0:0 0.01:0.15 0.03:0.2 --delay 16 [--episodes 48000] [--seeds 5] [--remark]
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
from wam.envs.mj_drawer_recall import DrawerRecall, encode_drawer_recall, encode_size

N = 4
MARK_COST = 0.02
HIDDEN, LR = 16, 1e-2
BLOCK = 3200
EVAL_BATCH = 500


def make_env(cfg: dict, seed: int, **extra) -> DrawerRecall:
    return DrawerRecall(n_drawers=N, delay=cfg["D"], allow_notes=cfg["notes"], mark_cost=MARK_COST,
                        vibration=cfg["vibration"], vibrate_shut=False, allow_remark=cfg.get("remark", False),
                        seed=seed, **extra)


def evaluate(agent: GRUAgent, cfg: dict, seed0: int, n: int, **extra) -> dict:
    parts = [agent.evaluate(make_env(cfg, seed0 + b, **extra), EVAL_BATCH)
             for b in range(max(1, n // EVAL_BATCH))]
    return {k: float(np.mean([p[k] for p in parts])) for k in parts[0]}


def run(cfg: dict) -> dict:
    agent = GRUAgent(encode_size(N), DrawerRecall(n_drawers=N).n_actions, hidden=HIDDEN, lr=LR,
                     encode=encode_drawer_recall, wipe_prob=cfg["wipe"], seed=cfg["seed"])
    curve = agent.train(make_env(cfg, cfg["seed"]), cfg["episodes"])
    out = dict(cfg)
    s, n, d = cfg["seed"], cfg["eval_episodes"], cfg["D"]
    out["eval"] = evaluate(agent, cfg, 10_000 + 100 * s, n)
    out["eval_cleared_early"] = evaluate(agent, cfg, 20_000 + 100 * s, n, clear_notes_at=N + d // 4)
    out["eval_cleared_late"] = evaluate(agent, cfg, 30_000 + 100 * s, n, clear_notes_at=N + 3 * d // 4)
    per = BLOCK // agent.batch
    out["curve"] = [float(np.mean(curve[i:i + per])) for i in range(0, len(curve), per)]
    return out


def configs(cells: list[tuple[float, float]], delay: int, episodes: int, seeds: int,
            eval_episodes: int, remark: bool = False) -> list[dict]:
    if remark:
        return [dict(arm="note_remark", notes=True, remark=True, wipe=w, vibration=v, D=delay,
                     seed=s, episodes=episodes, eval_episodes=eval_episodes)
                for (w, v), s in itertools.product(cells, range(seeds))]
    arms = []
    for w, v in cells:
        arms += [("note", True, w, v), ("memory", False, w, v)]
    for v in sorted({v for _, v in cells}):
        arms.append(("note_memoryless", True, 1.0, v))
    return [dict(arm=a, notes=m, wipe=w, vibration=v, D=delay, seed=s, episodes=episodes,
                 eval_episodes=eval_episodes)
            for (a, m, w, v), s in itertools.product(arms, range(seeds))]


def key(c: dict) -> tuple:
    return (c["arm"], c["wipe"], c["vibration"], c["D"], c["seed"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results/r2")
    ap.add_argument("--cells", nargs="+", required=True, help="wipe:vibration pairs")
    ap.add_argument("--delay", type=int, default=16)
    ap.add_argument("--episodes", type=int, default=48000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--eval-episodes", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--name", default="b4_gru_map", help="output file stem")
    ap.add_argument("--remark", action="store_true", help="run only the note_remark arm")
    args = ap.parse_args()
    cells = [tuple(float(x) for x in c.split(":")) for c in args.cells]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    partial = out / f"{args.name}.partial.jsonl"
    results = [json.loads(x) for x in partial.read_text().splitlines()] if partial.exists() else []
    done = {key(r) for r in results}
    cfgs = [c for c in configs(cells, args.delay, args.episodes, args.seeds, args.eval_episodes,
                                 args.remark)
            if key(c) not in done]
    with Pool(args.workers) as pool, partial.open("a") as f:
        for r in pool.imap_unordered(run, cfgs):
            results.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{len(results)} runs done", file=sys.stderr, flush=True)
    meta = {"commit": commit, "N": N, "mark_cost": MARK_COST, "hidden": HIDDEN, "lr": LR,
            "curve_block": BLOCK, "clear_steps": "N + D // 4 (early), N + 3 D // 4 (late)",
            "env": f"DrawerRecall(vibrate_shut=False, watch_delay=True, allow_remark={args.remark})",
            "command": f"python experiments/r2_gru_task_b_crossover.py --out {args.out} --cells "
                       f"{' '.join(args.cells)} --delay {args.delay} --episodes {args.episodes} "
                       f"--seeds {args.seeds} --eval-episodes {args.eval_episodes} --name {args.name}"
                       + (" --remark" if args.remark else "")}
    (out / f"{args.name}.json").write_text(json.dumps({"meta": meta, "runs": results}, indent=1))
    partial.unlink()
    print(f"{args.name}: {len(results)} runs")


if __name__ == "__main__":
    main()
