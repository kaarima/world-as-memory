"""R2 Task B: re-mark action during the wait (two-way repair).

Hand-built policies run in ``DrawerRecall`` with ``allow_remark=True``,
``vibrate_shut=False``, watching, N = 4, D = 16: ``memory``, ``note``,
``refresh`` (note refills memory), ``note_remark`` (the visible note is
nudged back out, no memory) and ``remark`` (``refresh``, plus a nudge to the
drawer in memory when no note is visible). Cells: the four GRU cells of the crossover map plus
w 0 / vibration 0.3 (sudden note loss, no wipes).

Usage:
    python experiments/r2_task_b_remark.py --out docs/results/r2 [--episodes 2000] [--seed 3]
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from wam.agents.drawer_reference import run_policy
from wam.envs.mj_drawer_recall import DrawerRecall

CELLS = [(0.05, 0.3), (0.02, 0.2), (0.05, 0.1), (0.005, 0.25), (0.0, 0.3)]
POLICIES = ["memory", "note", "refresh", "note_remark", "remark"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results/r2")
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--delay", type=int, default=16)
    args = ap.parse_args()
    rows = []
    for w, v in CELLS:
        for pol in POLICIES:
            env = DrawerRecall(n_drawers=4, delay=args.delay, vibration=v, vibrate_shut=False,
                               allow_remark=True, seed=args.seed)
            r = run_policy(env, pol, args.episodes, wipe=w if pol != "note" else 0.0, seed=args.seed)
            rows.append({"wipe": w, "vibration": v, "policy": pol, **r})
            print(w, v, pol, round(r["success"], 3), round(r["marks"], 1), flush=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "src"]).returncode:
        commit += "+uncommitted src changes"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"episodes": args.episodes, "seed": args.seed, "delay": args.delay, "n_drawers": 4, "commit": commit}
    (out / "b5_remark.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
