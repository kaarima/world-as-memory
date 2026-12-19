"""Tables and figure for R2 Task C (count to K).

For every cell (K, notes, k, wipe, note cost) and seed, the exploration schedule
with the higher mean return over the last 2000 training episodes is kept (see
experiments/r2_task_c.py); evaluation numbers are then averaged over seeds.

Usage:
    python experiments/r2_task_c_report.py docs/results/r2 [docs/figures]
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CELL = ("K", "notes", "k", "wipe", "mark_cost")


def select(runs: list[dict]) -> dict[tuple, list[dict]]:
    """Per cell and seed, the run whose schedule had the best training return."""
    by_seed = defaultdict(list)
    for r in runs:
        by_seed[tuple(r[c] for c in CELL) + (r["seed"],)].append(r)
    cells = defaultdict(list)
    for key, rs in by_seed.items():
        cells[key[:-1]].append(max(rs, key=lambda r: r["final_train_return"]))
    return cells


def stat(rs: list[dict], part: str, key: str) -> str:
    v = [r[part][key] for r in rs]
    return f"{np.mean(v):.2f} ± {np.std(v):.2f}"


def table(cells: dict, title: str) -> str:
    lines = [f"### {title}", "",
             "| K | wipe | notes | k | note cost | success | return | notes / ep | success, tidied | "
             "schedule (ε start) | reference |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(cells, key=lambda c: (c[0], c[3], c[1], c[2], c[4])):
        K, notes, k, wipe, cost = key
        rs = cells[key]
        sched = "/".join(f"{r['eps_start']:.1f}" for r in sorted(rs, key=lambda r: r["seed"]))
        ref = rs[0]["reference"]
        lines.append(
            f"| {K} | {wipe} | {'yes' if notes else 'no'} | {k} | {cost if notes else '–'} | "
            f"{stat(rs, 'eval', 'success')} | {stat(rs, 'eval', 'return')} | "
            f"{np.mean([r['eval']['marks'] for r in rs]):.2f} | {stat(rs, 'eval_cleared', 'success')} | "
            f"{sched} | {ref['policy']} {ref['return']:.2f} |")
    return "\n".join(lines)


def figure(cells: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    series = [(False, 1, "1 bit, no notes"), (False, 2, "2 bits, no notes"),
              (False, 3, "3 bits, no notes"), (True, 0, "tally, no memory")]
    for ax, wipe in zip(axes, (0.0, 0.05)):
        for notes, k, label in series:
            ks, m, s = [], [], []
            for K in (2, 3, 5, 7):
                rs = cells.get((K, notes, k, wipe, 0.02))
                if rs:
                    v = [r["eval"]["success"] for r in rs]
                    ks.append(K)
                    m.append(np.mean(v))
                    s.append(np.std(v))
            ax.errorbar(ks, m, yerr=s, marker="o", capsize=3, label=label)
        if wipe > 0:
            kk = np.arange(2, 8)
            ax.plot(kk, (1 - wipe) ** kk, "k--", lw=1, label="ideal counter, (1 - wipe)^K")
        ax.set_title(f"memory wipes {wipe} per step")
        ax.set_xlabel("K (repetitions to count)")
        ax.set_xticks([2, 3, 5, 7])
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("success")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")


def main() -> None:
    res = Path(sys.argv[1])
    figs = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    for name in ("c1_scaling", "c1_cost"):
        path = res / f"{name}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        cells = select(data["runs"])
        print(f"commit {data['meta']['commit']}: {data['meta']['command']}\n")
        print(table(cells, name) + "\n")
        if figs is not None and name == "c1_scaling":
            figure(cells, figs / "r2_task_c_scaling.png")


if __name__ == "__main__":
    main()
