"""Figure and table for the re-mark (two-way repair) results on Task B, one cell.

Pools the hand-built references (``b5_remark.json``) and every learned-agent run of the
nudging GRU (``b6``-``b10``) into one figure for the paper:

  (a) success of each learned agent by training setting, against the hand-built lines;
  (b) success against the share of repair chances the agent missed (probe runs only).

Usage:
    python experiments/r2_remark_report.py docs/results/r2 docs/figures
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2 = "#191919", "#666666"

CELL = (0.05, 0.3)  # (wipe, vibration) of every learned run

# label, files, colour; seeds of the files in one group are pooled
GROUPS = [
    ("48k episodes", ["b7_gru_remark_probe.json"], BLUE),
    ("96k episodes", ["b8_gru_remark_long.json", "b9_gru_remark_long_seeds4to7.json"], ORANGE),
    ("48k, nudge cost\nstarts at 0", ["b10_gru_remark_cost_schedule.json"], AQUA),
]
REFERENCES = [("memory", "memory only", ":"), ("note", "note only", "--"),
              ("refresh", "refresh", "-."), ("remark", "remark (two-way repair)", "-")]


def run_success(run: dict) -> float:
    """Evaluation success of one run, from either the probe or the plain evaluation."""
    if "probe" in run:
        return float(run["probe"]["success"])
    return float(run["eval"]["success"])


def missed_share(run: dict) -> float:
    """Share of repair chances (note out of view, drawer still movable) the agent did not take."""
    p = run["probe"]
    return p["missed"] / p["chances"] if p["chances"] else float("nan")


def mean_se(xs) -> tuple[float, float]:
    xs = np.asarray(xs, dtype=float)
    se = xs.std(ddof=1) / np.sqrt(len(xs)) if len(xs) > 1 else float("nan")
    return float(xs.mean()), float(se)


def load_runs(res: Path, files: list[str]) -> list[dict]:
    runs = []
    for f in files:
        for r in json.loads((res / f).read_text())["runs"]:
            if (r["wipe"], r["vibration"]) == CELL:
                runs.append(r)
    return sorted(runs, key=lambda r: r["seed"])


def references(res: Path) -> dict[str, float]:
    rows = json.loads((res / "b5_remark.json").read_text())["rows"]
    return {r["policy"]: r["success"] for r in rows if (r["wipe"], r["vibration"]) == CELL}


def table(refs: dict[str, float], groups: list[tuple[str, list[dict]]]) -> None:
    print(f"Task B, w {CELL[0]:g} / vibration {CELL[1]:g}, D 16, 4 drawers")
    print("| policy | seeds | success (mean ± SE) | per seed | missed repair chances |")
    print("|---|---|---|---|---|")
    for key, label, _ in REFERENCES:
        print(f"| {label} (hand-built) | | {refs[key]:.3f} | | |")
    for label, runs in groups:
        s = [run_success(r) for r in runs]
        m, se = mean_se(s)
        miss = np.mean([missed_share(r) for r in runs])
        per = " ".join(f"{x:.3f}" for x in s)
        print(f"| GRU + nudges, {label.replace(chr(10), ' ')} | {len(runs)} | {m:.3f} ± {se:.3f} "
              f"| {per} | {miss:.2f} |")


def plot(refs: dict[str, float], groups: list[tuple[str, list[dict], str]], figs: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 3.6), constrained_layout=True,
                                 gridspec_kw={"width_ratios": [1.15, 1.0]})
    rng = np.random.default_rng(0)  # horizontal jitter only
    for key, label, ls in REFERENCES:
        ax.axhline(refs[key], color=TEXT2, linestyle=ls, linewidth=1.1, label=label)
        if key in ("refresh", "remark"):  # (b) is zoomed in on the learned agents
            bx.axhline(refs[key], color=TEXT2, linestyle=ls, linewidth=1.1)
    for i, (label, runs, col) in enumerate(groups):
        s = np.array([run_success(r) for r in runs])
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(s)), s, s=30, color=col, edgecolor="white",
                   linewidth=1.0, zorder=3)
        m, se = mean_se(s)
        ax.errorbar(i + 0.3, m, yerr=se, fmt="D", ms=6, color=col, capsize=3, zorder=3)
        bx.scatter([missed_share(r) for r in runs], s, s=30, color=col, edgecolor="white",
                   linewidth=1.0, zorder=3, label=label.replace("\n", " "))
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=8, color=TEXT2)
    ax.set_xlim(-0.5, len(groups) - 0.3)
    ax.set_ylabel("success", fontsize=9, color=TEXT)
    ax.set_title("(a) learned agents (dots: seeds, diamond: mean ± SE)", fontsize=9, color=TEXT)
    ax.legend(fontsize=7, frameon=False, loc="lower right")

    xs = np.array([missed_share(r) for _, runs, _ in groups for r in runs])
    ys = np.array([run_success(r) for _, runs, _ in groups for r in runs])
    rho = float(np.corrcoef(xs, ys)[0, 1])
    bx.set_xlabel("share of repair chances missed", fontsize=9, color=TEXT)
    bx.set_title(f"(b) success against missed repair ({len(xs)} agents, r = {rho:.2f})", fontsize=9, color=TEXT)
    bx.legend(fontsize=7, frameon=False, loc="lower left")
    ax.set_ylim(0.5, 0.92)
    bx.set_ylim(0.81, 0.89)
    for a in (ax, bx):
        a.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        a.tick_params(labelsize=8, colors=TEXT2)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.savefig(figs / "r2_task_b_remark.png", dpi=150)
    plt.close(fig)
    print(f"\nCorrelation of success with missed share over {len(xs)} agents: {rho:.2f}")


def main() -> None:
    res = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/results/r2")
    figs = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/figures")
    figs.mkdir(parents=True, exist_ok=True)
    refs = references(res)
    groups = [(label, load_runs(res, files), col) for label, files, col in GROUPS]
    table(refs, [(g[0], g[1]) for g in groups])
    plot(refs, groups, figs)


if __name__ == "__main__":
    main()
