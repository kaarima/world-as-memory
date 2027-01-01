"""One Task B crossover panel for the paper, at delay D = 16.

Background: which store wins when both can fail. Colour is the best possible memory
without notes (S*, under memory wipes) minus the note policy (under vibration that pushes
ajar drawers shut), from ``b3_map.json``. Black line: equal; hatched: tie within 0.02.

Markers: the four cells where GRU agents were trained (``b4_gru_map.json``). The number is
the learned gain from notes, GRU + notes minus GRU without notes (mean over seeds). It
checks that learned agents follow the map: the gain should be large where the map is red
and small where it is blue.

Usage:
    python experiments/r2_task_b_paper_panel.py docs/results/r2 docs/figures
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BLUE, RED, GRAY_MID = "#257de0", "#ec4647", "#efefef"
TEXT, TEXT2 = "#191919", "#666666"
D = 16
TIE = 0.02  # same tie rule as experiments/r2_task_b_crossover_report.py


def map_grid(rows: list[dict]):
    """S* minus note on the (vibration, wipe) grid at delay D, watching the drawers."""
    W = sorted({r["wipe"] for r in rows})
    V = sorted({r["vibration"] for r in rows})
    Z = np.full((len(V), len(W)), np.nan)
    for r in rows:
        if r["D"] == D and r["watch"]:
            Z[V.index(r["vibration"]), W.index(r["wipe"])] = r["memory_bound"] - r["note"]
    return W, V, Z


def learned_gains(runs: list[dict]) -> dict:
    """(wipe, vibration) -> (mean, std, seeds) of GRU + notes minus GRU without notes, paired by seed."""
    out = {}
    cells = {(r["wipe"], r["vibration"]) for r in runs if r["arm"] == "note"}
    for w, v in sorted(cells):
        note = {r["seed"]: r["eval"]["success"] for r in runs
                if r["arm"] == "note" and r["wipe"] == w and r["vibration"] == v}
        mem = {r["seed"]: r["eval"]["success"] for r in runs
               if r["arm"] == "memory" and r["wipe"] == w and r["vibration"] == v}
        diffs = [note[s] - mem[s] for s in sorted(note) if s in mem]
        out[(w, v)] = (float(np.mean(diffs)), float(np.std(diffs)), len(diffs))
    return out


def main() -> None:
    res, figs = Path(sys.argv[1]), Path(sys.argv[2])
    figs.mkdir(parents=True, exist_ok=True)
    m = json.loads((res / "b3_map.json").read_text())
    g = json.loads((res / "b4_gru_map.json").read_text())
    assert g["runs"][0]["D"] == D, "GRU runs must be at the panel's delay"
    print(f"b3_map: {m['meta']['command']} (commit {m['meta']['commit']})")
    print(f"b4_gru_map: {g['meta']['command']} (commit {g['meta']['commit']})")

    W, V, Z = map_grid(m["rows"])
    gains = learned_gains(g["runs"])
    print(f"\nD = {D}: map value (S* - note) and learned gain from notes at the GRU cells")
    print("| w | vibration | S* - note | GRU + notes - GRU no notes (mean ± std, seeds) |")
    print("|---|---|---|---|")
    for (w, v), (mu, sd, n) in gains.items():
        z = Z[V.index(v), W.index(w)]
        print(f"| {w:g} | {v:g} | {z:+.2f} | {mu:+.2f} ± {sd:.2f} ({n}) |")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    cmap = LinearSegmentedColormap.from_list("div", [RED, GRAY_MID, BLUE])
    fig, ax = plt.subplots(figsize=(4.6, 3.6), constrained_layout=True)
    x, y = np.arange(len(W)), np.arange(len(V))
    im = ax.imshow(Z, origin="lower", cmap=cmap, norm=TwoSlopeNorm(0.0, -0.75, 0.75), aspect="auto")
    ax.contour(x, y, Z, levels=[0.0], colors=TEXT, linewidths=1.5)
    for yi, xi in zip(*np.nonzero(np.abs(Z) < TIE)):
        ax.add_patch(matplotlib.patches.Rectangle((xi - 0.5, yi - 0.5), 1, 1, fill=False,
                                                  hatch="///", edgecolor="#b0b0b0", linewidth=0))
    for (w, v), (mu, _, _) in gains.items():
        xi, yi = W.index(w), V.index(v)
        ax.plot(xi, yi, "o", ms=9, mfc="white", mec=TEXT, mew=1.2)
        ax.annotate(f"{mu:+.2f}", (xi, yi), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=8, color=TEXT, fontweight="bold")
    ax.set_xticks(x, [f"{w:g}" for w in W], rotation=45, fontsize=8, color=TEXT2)
    ax.set_yticks(y, [f"{v:g}" for v in V], fontsize=8, color=TEXT2)
    ax.set_xlabel("memory wipe rate w per step", fontsize=9, color=TEXT)
    ax.set_ylabel("vibration (m/s): note decay", fontsize=9, color=TEXT)
    ax.set_title(f"Task B, 4 drawers, D = {D}: which store wins", fontsize=9, color=TEXT)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.9)
    cb.ax.tick_params(labelsize=8, colors=TEXT2)
    cb.set_label("best memory S* minus note\n(blue: memory better, red: note better)", fontsize=8, color=TEXT)
    out = figs / "r2_task_b_paper_panel.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
