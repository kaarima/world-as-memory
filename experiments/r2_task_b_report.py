"""Tables and figure for R2 Task B (which drawer opens, after a delay).

For every cell and seed the exploration schedule with the higher mean return
over the last 2000 training episodes is kept (as in Task C); evaluation numbers
are then averaged over seeds.

References are recomputed here from ``wam.agents.drawer_reference`` (the
bound without notes for the agent's k bits; the hand-built note policy from the
JSON), so a run made before a reference formula changed still reports the
current one.

Usage:
    python experiments/r2_task_b_report.py docs/results/r2 [docs/figures]
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from wam.agents.drawer_reference import memory_success

CELL = ("N", "D", "notes", "k", "wipe", "vibration")


def select(runs: list[dict]) -> dict[tuple, list[dict]]:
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


def label(notes: bool, k: int) -> str:
    if notes:
        return "note, no memory" if k == 0 else f"note + {k} bit{'s' * (k > 1)}"
    return f"{k} bit{'s' * (k != 1)}, no notes"


def table(cells: dict, title: str) -> str:
    lines = [f"### {title}", "",
             "| N | D | wipe | vibration | agent | success | return | notes / ep | success, drawers shut | "
             "schedule (ε start) | reference |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(cells, key=lambda c: (c[0], c[4], c[5], c[1], c[2], c[3])):
        N, D, notes, k, wipe, vib = key
        rs = cells[key]
        sched = "/".join(f"{r['eps_start']:.1f}" for r in sorted(rs, key=lambda r: r["seed"]))
        ref = rs[0]["reference"]
        ref_txt = f"no notes ≤ {memory_success(N, D, wipe, k):.2f}"
        if notes and "note_success" in ref:
            ref_txt += f"; note {ref['note_success']:.2f}"
        elif notes and ref.get("policy") == "note":
            ref_txt += f"; note {ref['success']:.2f}"
        lines.append(
            f"| {N} | {D} | {wipe} | {vib} | {label(notes, k)} | {stat(rs, 'eval', 'success')} | "
            f"{stat(rs, 'eval', 'return')} | {np.mean([r['eval']['marks'] for r in rs]):.2f} | "
            f"{stat(rs, 'eval_cleared', 'success')} | {sched} | {ref_txt} |")
    return "\n".join(lines)


def compact(cells: dict) -> str:
    """Success against delay, one row per agent (the paper-sized table)."""
    lines = ["### success against delay (mean over 3 seeds; best possible without notes for that many bits in brackets)", "",
             "| N | wipe | agent | D = 0 | D = 4 | D = 8 | D = 16 |", "|---|---|---|---|---|---|---|"]
    for N in (2, 4):
        b = 1 if N == 2 else 2
        agents = [(False, k) for k in range(b + 1)] + [(True, 0), (True, b)]
        for wipe in (0.0, 0.03):
            for notes, k in agents:
                row = []
                for D in (0, 4, 8, 16):
                    rs = cells.get((N, D, notes, k, wipe, 0.0))
                    if not rs:
                        row.append("–")
                        continue
                    txt = f"{np.mean([r['eval']['success'] for r in rs]):.2f}"
                    if not notes:
                        txt += f" [{memory_success(N, D, wipe, k):.2f}]"
                    row.append(txt)
                lines.append(f"| {N} | {wipe} | {label(notes, k)} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def figure(cells: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    delays = (0, 4, 8, 16)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, N in zip(axes, (2, 4)):
        b = 1 if N == 2 else 2
        for wipe, ls in ((0.0, "-"), (0.03, ":")):
            for notes, k, color in ((False, b, "C2"), (True, 0, "C0"), (True, b, "C1")):
                m, s = [], []
                for D in delays:
                    v = [r["eval"]["success"] for r in cells[(N, D, notes, k, wipe, 0.0)]]
                    m.append(np.mean(v))
                    s.append(np.std(v))
                ax.errorbar(delays, m, yerr=s, marker="o", capsize=3, ls=ls, color=color,
                            label=f"{label(notes, k)}, wipes {wipe}")
            dd = np.arange(0, 17)
            ax.plot(dd, [memory_success(N, d, wipe) for d in dd], color="k", ls=ls, lw=1,
                    label=f"best without notes, wipes {wipe}")
        ax.axhline(1 / N, color="grey", lw=0.8)
        ax.set_title(f"N = {N} drawers")
        ax.set_xlabel("delay D (steps)")
        ax.set_xticks(delays)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("success")
    axes[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")


def vibration_table(cells: dict) -> str:
    lines = ["### notes that creep shut (N = 4, no wipes; success, hand-built note policy in brackets)", "",
             "| vibration (m/s) | agent | D = 4 | D = 8 | D = 16 |", "|---|---|---|---|---|"]
    for vib in (0.05, 0.1, 0.15):
        for notes, k in ((True, 0), (True, 2), (False, 2)):
            row = []
            for D in (4, 8, 16):
                rs = cells.get((4, D, notes, k, 0.0, vib))
                if not rs:
                    row.append("–")
                    continue
                txt = f"{np.mean([r['eval']['success'] for r in rs]):.2f}"
                if notes and k == 0:
                    txt += f" [{rs[0]['reference']['note_success']:.2f}]"
                row.append(txt)
            lines.append(f"| {vib} | {label(notes, k)} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> None:
    res = Path(sys.argv[1])
    figs = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    path = res / "b1_delay.json"
    if path.exists():
        data = json.loads(path.read_text())
        cells = select(data["runs"])
        print(f"commit {data['meta']['commit']}: {data['meta']['command']}\n")
        print(compact(cells) + "\n")
        print(table(cells, "b1_delay") + "\n")
        if figs is not None:
            figure(cells, figs / "r2_task_b_delay.png")
    path = res / "b1_vibration.json"
    if path.exists():
        data = json.loads(path.read_text())
        cells = select(data["runs"])
        print(f"commit {data['meta']['commit']}: {data['meta']['command']}\n")
        print(vibration_table(cells) + "\n")
        print(table(cells, "b1_vibration") + "\n")


if __name__ == "__main__":
    main()
