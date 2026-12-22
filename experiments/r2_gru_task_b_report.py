"""Table and figure for the GRU on Task B (``b2_gru.json``).

Per cell (arm, N, D, hidden, wipe): stochastic evaluation success (mean ± std
over seeds), success with every drawer pushed shut mid-delay, notes per
episode, and training episodes until the training return first gets 90 % of
the way from -1 (always wrong) to the cell's reference return (sample cost;
"–" if a seed never gets there, counted as the full budget in the mean).

References are recomputed here (``memory_success`` without notes; the note
policy's success is read from the JSON).

Usage:
    python experiments/r2_gru_task_b_report.py docs/results/r2 [docs/figures]
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from wam.agents.drawer_reference import memory_success

CELL = ("arm", "N", "D", "hidden", "wipe")
FRACTION = 0.9


def ref_return(r: dict) -> float:
    if r["notes"]:
        return r["reference"]["return"]
    return 2 * memory_success(r["N"], r["D"], r["wipe"]) - 1


def episodes_to(r: dict, block: int) -> int | None:
    target = -1 + FRACTION * (ref_return(r) + 1)
    for i, v in enumerate(r["curve"]):
        if v >= target:
            return (i + 1) * block
    return None


def cells_of(runs: list[dict]) -> dict[tuple, list[dict]]:
    cells = defaultdict(list)
    for r in runs:
        cells[tuple(r[c] for c in CELL)].append(r)
    return cells


def ms(v) -> str:
    return f"{np.mean(v):.2f} ± {np.std(v):.2f}"


def table(cells: dict, block: int, budget: int) -> str:
    lines = ["| N | D | wipe | agent | hidden | success | reference | success, drawers shut | notes / ep | "
             "episodes to 90 % (k) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    order = {"memory": 0, "note": 1, "note_memoryless": 2}
    for key in sorted(cells, key=lambda c: (c[1], c[4] if c[0] != "note_memoryless" else -1, c[2],
                                            order[c[0]], c[3])):
        arm, N, D, h, w = key
        rs = cells[key]
        ref = memory_success(N, D, w) if arm == "memory" else rs[0]["reference"]["success"]
        eps = [episodes_to(r, block) for r in rs]
        never = sum(e is None for e in eps)
        mean_eps = np.mean([e if e is not None else budget for e in eps]) / 1000
        eps_s = f"{mean_eps:.0f}" + (f" ({never} never)" if never else "")
        wipe = "1 (memoryless)" if arm == "note_memoryless" else f"{w:g}"
        agent = {"memory": "GRU, no notes", "note": "GRU + notes", "note_memoryless": "notes, no memory"}[arm]
        lines.append(f"| {N} | {D} | {wipe} | {agent} | {h} | {ms([r['eval']['success'] for r in rs])} | "
                     f"{ref:.2f} | {ms([r['eval_cleared']['success'] for r in rs])} | "
                     f"{np.mean([r['eval']['marks'] for r in rs]):.2f} | {eps_s} |")
    return "\n".join(lines)


def figure(cells: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Ns = sorted({k[1] for k in cells})
    Ds = sorted({k[2] for k in cells})
    fig, axes = plt.subplots(len(Ns), 2, figsize=(9, 3.2 * len(Ns)), sharey=True, squeeze=False)
    xs = np.arange(len(Ds))
    for row, N in enumerate(Ns):
        for col, w in enumerate([0.0, 0.03]):
            ax = axes[row][col]
            for arm, h, style, name in [("memory", 64, "o-", "GRU 64, no notes"),
                                        ("memory", 16, "o--", "GRU 16, no notes"),
                                        ("note", 64, "s-", "GRU 64 + notes"),
                                        ("note_memoryless", 16, "^:", "notes, no memory")]:
                ww = 1.0 if arm == "note_memoryless" else w
                ys = [np.mean([r["eval"]["success"] for r in cells.get((arm, N, D, h, ww), [])] or [np.nan])
                      for D in Ds]
                ax.plot(xs, ys, style, label=name)
            ax.plot(xs, [memory_success(N, D, w) for D in Ds], "k-", lw=0.8, alpha=0.6,
                    label="best possible without notes")
            ax.set_xticks(xs, [str(D) for D in Ds])
            ax.set_title(f"{N} drawers, wipe {w:g}")
            ax.set_xlabel("delay D (steps)")
            if col == 0:
                ax.set_ylabel("success")
            ax.set_ylim(0, 1.05)
    axes[0][0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "r2_task_b_gru.png", dpi=150)


def main() -> None:
    res = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/results/r2")
    data = json.loads((res / "b2_gru.json").read_text())
    runs, meta = data["runs"], data["meta"]
    cells = cells_of(runs)
    budget = runs[0]["episodes"]
    print(f"commit {meta['commit']}; {meta['command']}\n")
    print(table(cells, meta["curve_block"], budget))
    if len(sys.argv) > 2:
        out = Path(sys.argv[2])
        out.mkdir(parents=True, exist_ok=True)
        figure(cells, out)


if __name__ == "__main__":
    main()
