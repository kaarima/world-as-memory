"""Tables and figures for the Task B crossover (``b3_map.json``, ``b4_gru_map.json``).

Usage:
    python experiments/r2_task_b_crossover_report.py docs/results/r2 docs/figures
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RED, GRAY_MID = "#ec4647", "#efefef"
TEXT, TEXT2 = "#191919", "#666666"


def load_map(res: Path) -> tuple[dict, list[dict]]:
    d = json.loads((res / "b3_map.json").read_text())
    return d["meta"], d["rows"]


def grid(rows: list[dict], D: int, field, watch: bool = True):
    W = sorted({r["wipe"] for r in rows})
    V = sorted({r["vibration"] for r in rows})
    Z = np.zeros((len(V), len(W)))
    for r in rows:
        if r["D"] == D and r["watch"] == watch:
            Z[V.index(r["vibration"]), W.index(r["wipe"])] = field(r)
    return W, V, Z


TIE = 0.02  # |S* - note| below this is called a tie (about 2 SE of a 4000-episode note estimate)


def checks(rows: list[dict]) -> None:
    watch = [r for r in rows if r["watch"]]
    away = [r for r in rows if not r["watch"]]
    leak = {(r["vibration"], r["D"]): r["none"] for r in rows}
    print("Checks over all cells")
    print(f"- leak control (no memory, note policy without notes), {len(leak)} runs: "
          f"{min(leak.values()):.2f} to {max(leak.values()):.2f} (chance 0.25)")
    print(f"- both, replay minus closed form: max |diff| "
          f"{max(abs(r['both'] - r['both_closed_form']) for r in rows):.3f}")
    print(f"- memory, replay minus S*: max |diff| {max(abs(r['memory'] - r['memory_bound']) for r in rows):.3f}")
    for name, rs, pol in [("watching, refresh", watch, "refresh"), ("away, refresh", away, "refresh"),
                          ("away, both", away, "both")]:
        g = [r[f"{pol}_minus_bound"] for r in rs]
        z = [r[f"{pol}_minus_bound"] / max(r[f"{pol}_minus_bound_se"], 1e-9) for r in rs]
        se = max(r[f"{pol}_minus_bound_se"] for r in rs)
        print(f"- {name} minus information bound (paired): {min(g):+.3f} to {max(g):+.3f}, "
              f"max paired SE {se:.3f}, cells above the bound by > 2 SE: "
              f"{sum(x > 2 for x in z)} of {len(rs)}")
    for D in sorted({r["D"] for r in rows}):
        rs = [r for r in watch if r["D"] == D]
        print(f"- D {D}: max gain of refresh over the better pure store "
              f"{max(r['refresh'] - max(r['memory_bound'], r['note']) for r in rs):+.2f}, "
              f"of refresh over both {max(r['refresh'] - r['both'] for r in rs):+.2f}, "
              f"of both over the better pure store {max(r['both'] - max(r['memory_bound'], r['note']) for r in rs):+.2f}")


def map_table(rows: list[dict], D: int) -> None:
    W, V, _ = grid(rows, D, lambda r: 0)
    print(f"\nD = {D}: cell = better pure store (M memory, N note, = tie within 0.02) and refresh gain over it")
    print("| vibration \\ w | " + " | ".join(f"{w:g}" for w in W) + " |")
    print("|---" * (len(W) + 1) + "|")
    for v in V:
        cells = []
        for w in W:
            r = next(r for r in rows if r["D"] == D and r["watch"] and r["wipe"] == w and r["vibration"] == v)
            best = max(r["memory_bound"], r["note"])
            gap = r["memory_bound"] - r["note"]
            tag = "=" if abs(gap) < TIE else ("M" if gap > 0 else "N")
            cells.append(f"{tag} {best:.2f} {r['refresh'] - best:+.2f}")
        print(f"| {v:g} | " + " | ".join(cells) + " |")


def plot_map(rows: list[dict], figs: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    div = LinearSegmentedColormap.from_list("div", [RED, GRAY_MID, BLUE])
    seq = LinearSegmentedColormap.from_list("seq", ["#fff4ee", ORANGE, "#8a3208"])
    delays = sorted({r["D"] for r in rows})
    fig, axes = plt.subplots(2, len(delays), figsize=(4.0 * len(delays), 6.6), constrained_layout=True)
    for j, D in enumerate(delays):
        W, V, diff = grid(rows, D, lambda r: r["memory_bound"] - r["note"])
        _, _, gain = grid(rows, D, lambda r: r["refresh"] - max(r["memory_bound"], r["note"]))
        x = np.arange(len(W))
        y = np.arange(len(V))
        for i, (Z, cmap, norm, title) in enumerate([
            (diff, div, TwoSlopeNorm(0.0, -0.75, 0.75), f"D = {D}: best memory S* minus note"),
            (gain, seq, matplotlib.colors.Normalize(0, 0.25), f"D = {D}: both stores (refresh) over the better one"),
        ]):
            ax = axes[i, j]
            im = ax.imshow(Z, origin="lower", cmap=cmap, norm=norm, aspect="auto")
            ax.contour(x, y, diff, levels=[0.0], colors=TEXT, linewidths=1.5)
            for yi, xi in zip(*np.nonzero(np.abs(diff) < TIE)):
                ax.add_patch(matplotlib.patches.Rectangle((xi - 0.5, yi - 0.5), 1, 1, fill=False,
                                                          hatch="///", edgecolor="#b0b0b0", linewidth=0))
            ax.set_xticks(x, [f"{w:g}" for w in W], rotation=45, fontsize=8, color=TEXT2)
            ax.set_yticks(y, [f"{v:g}" for v in V], fontsize=8, color=TEXT2)
            ax.set_title(title, fontsize=9, color=TEXT)
            if j == 0:
                ax.set_ylabel("vibration (m/s): note decay", fontsize=9, color=TEXT)
            if i == 1:
                ax.set_xlabel("memory wipe rate w per step", fontsize=9, color=TEXT)
            for s in ax.spines.values():
                s.set_visible(False)
            if j == len(delays) - 1:
                cb = fig.colorbar(im, ax=axes[i, :], shrink=0.85)
                cb.ax.tick_params(labelsize=8, colors=TEXT2)
                cb.set_label("memory better (blue) / note better (red)" if i == 0 else "success gained",
                             fontsize=8, color=TEXT)
    fig.suptitle("Task B, 4 drawers: which store wins (black line: equal; hatched: tie within 0.02), "
                 "and what using both buys",
                 fontsize=10, color=TEXT)
    fig.savefig(figs / "r2_task_b_crossover.png", dpi=150)
    plt.close(fig)


def gru_summary(res: Path, rows: list[dict], figs: Path) -> None:
    path = res / "b4_gru_map.json"
    if not path.exists():
        print("\n(no b4_gru_map.json yet)")
        return
    runs = json.loads(path.read_text())["runs"]
    D = runs[0]["D"]
    cells = sorted({(r["wipe"], r["vibration"]) for r in runs if r["arm"] != "note_memoryless"},
                   key=lambda c: (c[1], c[0]))

    probe = probe_references(cells, D, N=4)

    def ref(w, v):
        return next(r for r in rows if r["D"] == D and r["watch"] and r["wipe"] == w and r["vibration"] == v)

    def stat(arm, w, v, field="eval", key="success"):
        xs = [r[field][key] for r in runs if r["arm"] == arm and r["vibration"] == v
              and (arm == "note_memoryless" or r["wipe"] == w)]
        return float(np.mean(xs)), float(np.std(xs)), len(xs)

    print(f"\nLearned agents, D = {D} (mean ± std over seeds; references in brackets)")
    print("| w | vibration | S* | note | both | refresh (bound) | GRU no notes | GRU + notes | notes / ep "
          "| cleared early [refresh] | cleared late [refresh] | memoryless + notes |")
    print("|---" * 12 + "|")
    for w, v in cells:
        r = ref(w, v)
        m, ms, _ = stat("memory", w, v)
        n, ns, k = stat("note", w, v)
        mk, _, _ = stat("note", w, v, key="marks")
        ce, ces, _ = stat("note", w, v, "eval_cleared_early")
        cl, cls, _ = stat("note", w, v, "eval_cleared_late")
        ml, mls, _ = stat("note_memoryless", w, v)
        pe, pl = probe[(w, v)]
        print(f"| {w:g} | {v:g} | {r['memory_bound']:.2f} | {r['note']:.2f} | {r['both']:.2f} | "
              f"{r['refresh']:.2f} ({r['info_bound']:.2f}) | {m:.2f} ± {ms:.2f} | {n:.2f} ± {ns:.2f} | "
              f"{mk:.2f} | {ce:.2f} ± {ces:.2f} [{pe:.2f}] | {cl:.2f} ± {cls:.2f} [{pl:.2f}] | "
              f"{ml:.2f} ± {mls:.2f} |")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(1.9 * len(cells) + 2, 3.6), constrained_layout=True)
    for i, (w, v) in enumerate(cells):
        r = ref(w, v)
        for val, lab, ls in [(r["memory_bound"], "S* (best memory)", ":"), (r["note"], "note only", "--"),
                             (r["both"], "both, no refresh", "-."), (r["info_bound"], "information bound", "-")]:
            ax.hlines(val, i - 0.38, i + 0.38, colors=TEXT2, linestyles=ls, linewidth=1.2,
                      label=lab if i == 0 else None)
        for dx, arm, col, lab in [(-0.2, "memory", ORANGE, "GRU, no notes"), (0.0, "note", BLUE, "GRU + notes"),
                                  (0.2, "note_memoryless", AQUA, "memoryless + notes")]:
            mu, sd, _ = stat(arm, w, v)
            ax.errorbar(i + dx, mu, yerr=sd, fmt="o", ms=7, color=col, mec="white", mew=1.5,
                        capsize=3, label=lab if i == 0 else None)
    ax.set_xticks(range(len(cells)), [f"w {w:g}\nvib {v:g}" for w, v in cells], fontsize=8, color=TEXT2)
    ax.set_ylabel("success", fontsize=9, color=TEXT)
    ax.set_ylim(0.4, 1.02)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_title(f"Learned agents on the map, D = {D} (5 seeds, mean ± std)", fontsize=9, color=TEXT)
    fig.savefig(figs / "r2_task_b_crossover_gru.png", dpi=150)
    plt.close(fig)


def probe_references(cells, D: int, N: int, episodes: int = 3000) -> dict:
    """Success of the hand-built refresh policy when every drawer is pushed shut
    after step N + D // 4 (early) or N + 3 D // 4 (late), as in the GRU probes:
    the recorded reads from that step on are set to 0 (nothing reads ajar)."""
    from wam.agents.drawer_reference import note_timelines, offline_success
    from wam.envs.mj_drawer_recall import DrawerRecall

    out, cache = {}, {}
    for w, v in cells:
        if v not in cache:
            cache[v] = note_timelines(DrawerRecall(n_drawers=N, delay=D, vibration=v, vibrate_shut=False,
                                                   seed=777), episodes)
        vals = []
        for clear in (N + D // 4, N + 3 * D // 4):
            tl = dict(cache[v])
            tl["reads"] = tl["reads"].copy()
            tl["reads"][:, clear:] = 0
            vals.append(offline_success(tl, "refresh", w, seed=5)["success"])
        out[(w, v)] = tuple(vals)
    return out


def main() -> None:
    res, figs = Path(sys.argv[1]), Path(sys.argv[2])
    figs.mkdir(parents=True, exist_ok=True)
    meta, rows = load_map(res)
    print(f"b3_map: {meta['command']} (commit {meta['commit']})")
    checks(rows)
    for D in sorted({r["D"] for r in rows}):
        map_table(rows, D)
    plot_map(rows, figs)
    gru_summary(res, rows, figs)


if __name__ == "__main__":
    main()
