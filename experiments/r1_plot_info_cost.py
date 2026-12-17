"""Figure for E9 / E10 (information cost on the GRU state vs notes).

Usage: python experiments/r1_plot_info_cost.py docs/results/r1 docs/figures [e9|e10]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from r1_plots import plt, series

CONDS = [(False, 0.02, "#c0392b", "no notes"),
         (True, 0.02, "#257de0", "notes, cost 0.02"),
         (True, 0.3, "#00b894", "notes, cost 0.3")]
PANELS = [("eval.return", "return"), ("eval.mem_bits", "memory bits per step (KL bound)"),
          ("eval.marks", "notes per episode"), ("eval_scrambled.return", "return, notes erased")]


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    exp = sys.argv[3] if len(sys.argv) > 3 else "e9"
    name, fig_name = {"e9": ("e9_info_cost", "r1_info_cost"),
                      "e10": ("e10_info_cost_stable", "r1_info_cost_stable")}[exp]
    runs = json.loads((src / f"{name}.json").read_text())["runs"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.9), constrained_layout=True)
    for marks, cost, color, label in CONDS:
        for ax, (path, ylabel) in zip(axes, PANELS):
            x, m, s = series(runs, "info_cost", path, marks=marks, mark_cost=cost)
            ax.errorbar(np.arange(len(x)), m, yerr=s, color=color, marker="o", capsize=3,
                        label=label)
            ax.set_xticks(range(len(x)), [f"{v:g}" for v in x])
            ax.set(xlabel="price per nat per step", ylabel=ylabel)
    axes[1].set_yscale("symlog", linthresh=0.1)
    axes[1].set_ylim(bottom=0)
    axes[0].legend(fontsize=7)
    for ax, t in zip(axes, "abcd"):
        ax.set_title(f"({t})")
    fig.savefig(dst / f"{fig_name}.png", dpi=200)


if __name__ == "__main__":
    main()
