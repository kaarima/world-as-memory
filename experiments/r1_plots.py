"""Figures for R1. Usage: python experiments/r1_plots.py docs/results/r1 docs/figures"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, GRID = "#191919", "#e5e5e5"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": TEXT,
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
})


def series(runs, x_key, y_path, **match):
    rs = [r for r in runs if all(r[k] == v for k, v in match.items())]
    xs = sorted({r[x_key] for r in rs})
    src, name = y_path.split(".")
    ys = [np.array([r[src][name] for r in rs if r[x_key] == x]) for x in xs]
    return np.array(xs), np.array([y.mean() for y in ys]), np.array([y.std() for y in ys])


def line(ax, x, m, s, color, label):
    ax.errorbar(x, m, yerr=s, color=color, marker="o", capsize=3, label=label)


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    e1 = json.loads((src / "e1_memory_vs_marks.json").read_text())["runs"]
    e2 = json.loads((src / "e2_mark_cost.json").read_text())["runs"]
    e3 = json.loads((src / "e3_memory_wipe.json").read_text())["runs"]

    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), constrained_layout=True)
    for ax, ip, title in [(axes[0], 0.0, "(a) no interruptions"),
                          (axes[1], 0.1, "(b) interruptions, p=0.1")]:
        for marks, color, label in [(True, BLUE, "notes available"), (False, ORANGE, "no notes")]:
            line(ax, *series(e1, "k", "eval.success", marks=marks, interrupt=ip), color, label)
        ax.set(title=title, xlabel="internal memory k (bits)", ylabel="success rate",
               ylim=(-0.05, 1.05), xticks=[0, 1, 2, 3])
    for marks, color, label in [(True, BLUE, "notes available"), (False, ORANGE, "no notes")]:
        line(axes[2], *series(e3, "wipe", "eval.success", marks=marks), color, label)
    axes[2].set(title="(c) memory wipes, k=2", xlabel="wipe probability per step",
                ylabel="success rate", ylim=(-0.05, 1.05))
    axes[0].legend(loc="lower right")
    fig.savefig(dst / "r1_notes_vs_internal_memory.png", dpi=200)

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), constrained_layout=True)
    for k, color in [(0, BLUE), (2, ORANGE)]:
        line(axes[0], *series(e2, "mark_cost", "eval.marks", k=k), color, f"k={k}")
        line(axes[1], *series(e2, "mark_cost", "eval_scrambled.recollect", k=k), color, f"k={k}")
    axes[0].axhline(3, color="#999999", lw=1, ls="--")
    axes[0].text(0.55, 2.45, "one note per item", ha="left", color="#666666", fontsize=8)
    axes[0].set(title="(a) notes written", xlabel="cost per note", ylabel="notes per episode")
    axes[1].set(title="(b) re-collections after notes erased", xlabel="cost per note",
                ylabel="re-collections per episode")
    axes[0].legend()
    fig.savefig(dst / "r1_note_cost_crossover.png", dpi=200)


if __name__ == "__main__":
    main()
