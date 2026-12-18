"""Figure for E12: E10's priced GRUs against the hand-built cheapest memory.

Usage (from experiments/): python r1_plot_reference.py ../docs/results/r1 ../docs/figures
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from r1_plots import plt

GRU = [((False, 0.02), "#c0392b", "GRU, no notes"),
       ((True, 0.02), "#257de0", "GRU, notes cost 0.02"),
       ((True, 0.3), "#00b894", "GRU, notes cost 0.3")]


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    d = json.loads((src / "e12_reference.json").read_text())
    groups = defaultdict(list)
    for r in d["e10"]:
        groups[(r["marks"], r["mark_cost"], r["price"])].append(r)
    prices = sorted({r["price"] for r in d["e10"]})
    pos = {p: i for i, p in enumerate(prices)}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.0), constrained_layout=True)
    for ax, key, ylabel in [(axes[0], "return", "return"),
                            (axes[1], "objective", "return − price × nats")]:
        for (marks, cost), color, label in GRU:
            m = [np.mean([r[key] for r in groups[(marks, cost, p)]]) for p in prices]
            s = [np.std([r[key] for r in groups[(marks, cost, p)]]) for p in prices]
            ax.errorbar(range(len(prices)), m, yerr=s, color=color, marker="o", capsize=3,
                        label=label)
        rows = [r for r in d["rows"] if r["price"] in pos]
        for which, style, label in [("ideal", "-", "frontier memory, ideal cost"),
                                    ("channel", "--", "frontier memory, GRU channel")]:
            ax.plot([pos[r["price"]] for r in rows], [r[which][key] for r in rows], style,
                    color="#555555", label=label)
        ax.set_xticks(range(len(prices)), [f"{p:g}" for p in prices])
        ax.set(xlabel="price per nat per step", ylabel=ylabel)
    axes[1].legend(fontsize=7)
    for ax, t in zip(axes, "ab"):
        ax.set_title(f"({t})")
    fig.savefig(dst / "r1_reference.png", dpi=200)


if __name__ == "__main__":
    main()
