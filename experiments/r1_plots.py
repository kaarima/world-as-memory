"""Figures for R1. Usage: python experiments/r1_plots.py docs/results/r1 docs/figures"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, GRID = "#191919", "#e5e5e5"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": TEXT,
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
})


def series(runs, x_key, y_path, **match):
    defaults = {"combined_note": True, "n_items": 3}
    rs = [r for r in runs if all(r.get(k, defaults.get(k)) == v for k, v in match.items())]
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

    e4_path, e5_path = src / "e4_separate_note.json", src / "e5_scaling.json"
    if e4_path.exists() and e5_path.exists():
        e4 = json.loads(e4_path.read_text())["runs"]
        e5 = json.loads(e5_path.read_text())["runs"]
        fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), constrained_layout=True)
        for comb, color, label in [(True, BLUE, "note while putting down"),
                                   (False, AQUA, "note as extra step")]:
            line(axes[0], *series(e4, "k", "eval.success", combined_note=comb, interrupt=0.1),
                 color, label)
        line(axes[0], *series(e1, "k", "eval.success", marks=False, interrupt=0.1), ORANGE,
             "no notes")
        axes[0].set(title="(a) note interface, interruptions", xlabel="internal memory k (bits)",
                    ylabel="success rate", ylim=(-0.05, 1.05), xticks=[0, 1, 2, 3])
        axes[0].legend(loc="lower right", fontsize=7)
        for marks, k, color, label in [(True, 3, BLUE, "notes, k=3"), (True, 0, AQUA, "notes, k=0"),
                                       (False, 3, ORANGE, "no notes, k=3")]:
            line(axes[1], *series(e5, "n_items", "eval.success", marks=marks, k=k), color, label)
        axes[1].set(title="(b) scaling, corridor of 8, interruptions", xlabel="number of items",
                    ylabel="success rate", ylim=(-0.05, 1.05), xticks=[2, 3, 4, 5])
        axes[1].legend(loc="center left", fontsize=7)
        fig.savefig(dst / "r1_ablation_scaling.png", dpi=200)


if __name__ == "__main__":
    main()


def gru_figure(src: Path, dst: Path) -> None:
    path = src / "e6_gru.json"
    if not path.exists():
        return
    e6 = json.loads(path.read_text())["runs"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), constrained_layout=True)
    settings = [(0.1, 0.0, "interruptions p=0.1"), (0.0, 0.2, "memory wipes p=0.2")]
    for ax, (ip, w, title), tag in zip(axes[:2], settings, "ab"):
        for marks, color, label in [(True, BLUE, "notes available"), (False, ORANGE, "no notes")]:
            x, m, s = series(e6, "hidden", "eval.return", marks=marks, interrupt=ip, wipe=w)
            line(ax, np.log2(x), m, s, color, label)
        ax.set(title=f"({tag}) GRU, {title}", xlabel="GRU hidden units", ylabel="return",
               xticks=[2, 4, 6], xticklabels=["4", "16", "64"], ylim=(-1.2, 3.2))
    axes[0].legend(loc="lower right")
    for (ip, w, title), color in zip(settings, [BLUE, AQUA]):
        x, m, s = series(e6, "hidden", "eval_scrambled.recollect", marks=True, interrupt=ip, wipe=w)
        line(axes[2], np.log2(x), m, s, color, title)
    axes[2].set(title="(c) notes erased: re-collections", xlabel="GRU hidden units",
                ylabel="re-collections per episode", xticks=[2, 4, 6], xticklabels=["4", "16", "64"])
    axes[2].legend(loc="lower left", fontsize=7)
    fig.savefig(dst / "r1_gru_capacity.png", dpi=200)


if __name__ == "__main__":
    gru_figure(Path(sys.argv[1]), Path(sys.argv[2]))
