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
OBS_NOISE = 0.005  # default read noise; runs before the read grid do not store it


def cell_key(r: dict) -> tuple:
    key = tuple(r[c] for c in CELL)
    sigma = r.get("obs_noise", OBS_NOISE)
    return key if sigma == OBS_NOISE else key + (sigma,)


def select(runs: list[dict]) -> dict[tuple, list[dict]]:
    """Per cell and seed, the run whose schedule had the best training return."""
    by_seed = defaultdict(list)
    for r in runs:
        by_seed[cell_key(r) + (r["seed"],)].append(r)
    cells = defaultdict(list)
    for key, rs in by_seed.items():
        cells[key[:-1]].append(max(rs, key=lambda r: r["final_train_return"]))
    return cells


def stat(rs: list[dict], part: str, key: str) -> str:
    v = [r[part][key] for r in rs]
    return f"{np.mean(v):.2f} ± {np.std(v):.2f}"


def table(cells: dict, title: str) -> str:
    lines = [f"### {title}", "",
             "| K | wipe | notes | k | note cost | read σ | success | return | notes / ep | success, tidied | "
             "schedule (ε start) | reference |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(cells, key=lambda c: (c[0], c[3], c[1], c[2], c[4], c[5:])):
        K, notes, k, wipe, cost = key[:5]
        rs = cells[key]
        sched = "/".join(f"{r['eps_start']:.1f}" for r in sorted(rs, key=lambda r: r["seed"]))
        ref = rs[0]["reference"]
        lines.append(
            f"| {K} | {wipe} | {'yes' if notes else 'no'} | {k} | {cost if notes else '–'} | "
            f"{key[5] if len(key) > 5 else OBS_NOISE} | {stat(rs, 'eval', 'success')} | {stat(rs, 'eval', 'return')} | "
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


def read_table(cells: dict, ref_rows: list[dict] | None) -> str:
    """Readability sweep: success per read noise, learned agents next to hand-built ones."""
    hand = {}
    for r in ref_rows or []:
        hand[(r["K"], r["wipe"], r["policy"], r["obs_noise"])] = r["success"]
    series = [(True, 0, "tally"), (True, 2, "tally + 2 bits"), (False, None, "counter")]
    lines = ["### read noise (success; hand-built in brackets)", "",
             "| K | wipe | agent | σ 0.005 | σ 0.01 | σ 0.015 | σ 0.02 |", "|---|---|---|---|---|---|---|"]
    for K in (3, 7):
        for wipe in (0.0, 0.05):
            for notes, k, label in series:
                kk = (2 if K == 3 else 3) if k is None else k
                row = []
                for sigma in (0.005, 0.01, 0.015, 0.02):
                    key = (K, notes, kk, wipe, 0.02) + (() if sigma == OBS_NOISE else (sigma,))
                    rs = cells.get(key)
                    txt = stat(rs, "eval", "success") if rs else "–"
                    ref = {"tally": "tally", "counter": "counter", "tally + 2 bits": "redundant"}[label]
                    h = hand.get((K, wipe, ref, sigma))
                    if h is not None and (label != "tally + 2 bits" or K == 3):
                        txt += f" [{h:.2f}]"
                    row.append(txt)
                lines.append(f"| {K} | {wipe} | {label} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def read_figure(cells: dict, ref_rows: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sigmas = (0.005, 0.01, 0.015, 0.02)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, K in zip(axes, (3, 7)):
        for wipe, ls in ((0.0, "-"), (0.05, ":")):
            for notes, k, label, color in ((True, 0, "tally", "C0"), (True, 2, "tally + 2 bits", "C1"),
                                           (False, 2 if K == 3 else 3, "counter", "C2")):
                m, s, xs = [], [], []
                for sigma in sigmas:
                    rs = cells.get((K, notes, k, wipe, 0.02) + (() if sigma == OBS_NOISE else (sigma,)))
                    if rs:
                        v = [r["eval"]["success"] for r in rs]
                        xs.append(sigma * 1000)
                        m.append(np.mean(v))
                        s.append(np.std(v))
                ax.errorbar(xs, m, yerr=s, marker="o", capsize=3, ls=ls, color=color,
                            label=f"{label}, wipes {wipe}")
        hand = sorted((r["obs_noise"], r["success"]) for r in ref_rows
                      if r["K"] == K and r["policy"] == "tally" and r["wipe"] == 0.0)
        ax.plot([h[0] * 1000 for h in hand], [h[1] for h in hand], "k--", lw=1, label="hand-built tally")
        ax.set_title(f"K = {K}")
        ax.set_xlabel("read noise σ (mm); threshold 25 mm")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("success")
    axes[0].legend(fontsize=7, loc="lower left")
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
    read_path, ref_path = res / "c1_read.json", res / "c1_read_reference.json"
    if read_path.exists():
        data = json.loads(read_path.read_text())
        runs = data["runs"] + json.loads((res / "c1_scaling.json").read_text())["runs"]
        cells = select(runs)
        ref_rows = json.loads(ref_path.read_text())["rows"] if ref_path.exists() else []
        print(f"commit {data['meta']['commit']}: {data['meta']['command']}\n")
        print(table({k: v for k, v in cells.items() if len(k) == 6}, "c1_read") + "\n")
        print(read_table(cells, ref_rows) + "\n")
        if figs is not None and ref_rows:
            read_figure(cells, ref_rows, figs / "r2_task_c_read.png")


if __name__ == "__main__":
    main()
