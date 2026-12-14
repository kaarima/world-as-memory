"""Figure for E7 (soft memory cost vs note cost).

Usage: python experiments/r1_plot_bit_cost.py docs/results/r1 docs/figures
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from r1_plots import plt, series

COLORS = ["#257de0", "#00b894", "#f4b400", "#f47230", "#c0392b"]


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    e7 = json.loads((src / "e7_bit_cost.json").read_text())["runs"]
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5), constrained_layout=True, sharex=True)
    for col, ip in enumerate([0.0, 0.1]):
        for mc, color in zip([0.0, 0.1, 0.25, 0.5, 0.9], COLORS):
            for row, path in enumerate(["eval.bits_held", "eval.marks"]):
                x, m, s = series(e7, "bit_cost", path, mark_cost=mc, interrupt=ip)
                xs = np.arange(len(x))
                axes[row, col].errorbar(xs, m, yerr=s, color=color, marker="o", capsize=3,
                                        label=f"note cost {mc}")
        title = "no interruptions" if ip == 0 else "interruptions p=0.1"
        axes[0, col].set(title=f"({'ab'[col]}) {title}", ylabel="bits held (mean per step)")
        axes[1, col].set(title=f"({'cd'[col]}) {title}", ylabel="notes per episode",
                         xlabel="cost per held bit per step")
        axes[1, col].axhline(3, color="#999999", lw=1, ls="--")
        axes[1, col].set_xticks(range(4), ["0", "0.01", "0.03", "0.1"])
    axes[0, 1].legend(fontsize=7, loc="upper right")
    fig.savefig(dst / "r1_bit_cost.png", dpi=200)


if __name__ == "__main__":
    main()
