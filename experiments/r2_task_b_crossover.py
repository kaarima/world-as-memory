"""R2 Task B crossover: memory wipes against notes that creep shut.

Both stores now decay with the delay: internal memory through wipes (rate w
per step), the note (the drawer left ajar) through vibration that random-walks
it below the read threshold. This script maps which store wins, and what using
both buys, over (w, vibration) at several delays. N = 4 drawers.

Env: ``DrawerRecall(vibrate_shut=False)``: a fully shut drawer sits on its
catch and is not kicked, so only a note moves. (With the default, the shut
unlocked drawer creeps out and gives the answer away: a policy with no memory
and no note beats chance. The ``none`` control below checks the fix in every
cell: it must sit at 1 / N.)

Per cell (vibration, D, w, robot watching or away during the wait):

- ``memory``: best possible success without notes, S*(N, D, w) (closed form,
  a bound for every policy, ``docs/theory.md`` section 5); also replayed;
- ``note``: hand-built note policy, no memory, with a second look at the
  choice (simulated);
- ``both``: note and memory, no refresh, memory first; closed form
  ``both_success`` and replayed;
- ``refresh``: as ``both``, and the note copied into a zero memory whenever
  it is seen (during the wait only while watching);
- ``info_bound``: upper bound for every policy that may write the note, any
  memory size, up to read noise (``wam.agents.drawer_reference``);
- ``none``: leak control, simulated once per (vibration, D) with notes
  disabled: the note policy (a drawer read as ajar, else the last one) with
  no memory. It catches a leak that shows as an ajar drawer, the only way the
  scene can show the answer here; it must sit at 1 / N.

Every policy is replayed on the same recorded timelines (``note_timelines``)
with the same wipe draws, so differences between them carry no simulation
noise from the env.

Usage:
    python experiments/r2_task_b_crossover.py --out docs/results/r2 [--episodes 4000]
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from wam.agents.drawer_reference import (
    both_success,
    memory_success,
    note_timelines,
    offline_success,
    run_policy,
)
from wam.envs.mj_drawer_recall import DrawerRecall

N = 4
DELAYS = [4, 16, 64]
VIBRATIONS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
WIPES = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
POLICIES = ["note", "memory", "both", "refresh"]


def make_env(vibration: float, delay: int, seed: int, **extra) -> DrawerRecall:
    return DrawerRecall(n_drawers=N, delay=delay, vibration=vibration, vibrate_shut=False,
                        seed=seed, **extra)


def cell(job: tuple) -> list[dict]:
    vib, d, episodes, seed = job
    tl = note_timelines(make_env(vib, d, seed), episodes)
    none = run_policy(make_env(vib, d, seed + 1, allow_notes=False), "note", episodes // 4)["success"]
    rows = []
    for w, watch in itertools.product(WIPES, [True, False]):
        row = {"vibration": vib, "D": d, "wipe": w, "watch": watch, "none": none,
               "memory_bound": memory_success(N, d, w)}
        for p in POLICIES:
            r = offline_success(tl, p, w, watch=watch, seed=seed + 2, per_episode=True)
            row[p] = r["success"]
            row["info_bound"] = r["info_bound"]  # same wipe draws for every policy
            gap = r["ok"] - r["bound"]  # paired, per episode
            row[f"{p}_minus_bound"] = float(gap.mean())
            row[f"{p}_minus_bound_se"] = float(gap.std() / np.sqrt(len(gap)))
        row["both_closed_form"] = both_success(N, row["memory_bound"], row["note"])
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results/r2")
    ap.add_argument("--episodes", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    jobs = [(v, d, args.episodes, args.seed + 1000 * i)
            for i, (v, d) in enumerate(itertools.product(VIBRATIONS, DELAYS))]
    jobs.sort(key=lambda j: -j[1])
    with Pool(args.workers) as pool:
        rows = [r for rs in pool.map(cell, jobs) for r in rs]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"commit": commit, "N": N, "episodes": args.episodes, "seed": args.seed,
            "env": "DrawerRecall(vibrate_shut=False)",
            "command": f"python experiments/r2_task_b_crossover.py --out {args.out} "
                       f"--episodes {args.episodes} --seed {args.seed}"}
    (out / "b3_map.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
    print(f"b3_map: {len(rows)} rows")


if __name__ == "__main__":
    main()
