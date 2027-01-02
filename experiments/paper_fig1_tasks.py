"""Fig. 1 of the paper: the three MuJoCo tasks, each with its physical note.

Each panel is a top-down view drawn from the MuJoCo state of a real episode, run with the
scripted expert's actions up to a moment where notes are on the scene:

- Task A (process each object once): 6 slots, 3 boxes; two boxes processed and put back
  rotated by 45 degrees (the note), one not processed yet.
- Task B (which drawer opens, across a delay): 4 drawers, the one that opens was closed
  ajar by the note gap (3 cm); the robot is now away for the delay.
- Task C (do an action exactly K times): K = 7 tokens; 4 repetitions done, so 4 tokens were
  slid to the "done" line (a tally).

Poses and sizes come from ``env.data`` and the env constants, not from hand-placed shapes.
The figure is drawn with matplotlib, so it needs no OpenGL.

Usage:
    python experiments/paper_fig1_tasks.py docs/figures
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from wam.envs import mj_count_to_k as mc
from wam.envs import mj_drawer_recall as md
from wam.envs import mj_process_once as mp

SEED = 3
BLUE, RED, GRAY, GRAY_MID = "#257de0", "#ec4647", "#bdbdbd", "#efefef"
TEXT, TEXT2 = "#191919", "#666666"
WOOD = "#b98b5e"
# x range of each panel in metres; every panel shows 0.2 m in y, drawn at the same height
PANEL_X = {"A": (-0.36, 0.36), "B": (-0.26, 0.26), "C": (-0.17, 0.24)}
PANEL_H_IN, GAP_IN, FIG_W_IN = 0.8, 0.3, 7.2


# --- states from real episodes ------------------------------------------------------------
def task_a_state(seed: int = SEED, n_noted: int = 2) -> mp.ProcessOnce:
    """Walk the hand along the row and process the first ``n_noted`` boxes with a note."""
    env = mp.ProcessOnce(seed=seed)
    env.reset()
    done_boxes = 0
    for i in range(env.n_slots):
        if env.has_box[i] and done_boxes < n_noted:
            env.step(mp.PROCESS_NOTE)
            done_boxes += 1
        if i < env.n_slots - 1:
            env.step(mp.RIGHT)
    return env


def task_b_state(seed: int = SEED) -> md.DrawerRecall:
    """Try the drawers one by one, leave the one that opens ajar, then start the delay."""
    env = md.DrawerRecall(n_drawers=4, delay=16, seed=seed)
    env.reset()
    for i in range(env.n_drawers):
        env.step(md.CLOSE_AJAR if i == env.target else md.CLOSE)
    return env


def task_c_state(seed: int = SEED, n_done: int = 4) -> mc.CountToK:
    """Repeat the action ``n_done`` times, each time sliding a token to the "done" line."""
    env = mc.CountToK(k_target=7, seed=seed)
    env.reset()
    for _ in range(n_done):
        env.step(mc.PRESS_NOTE)
    return env


# --- drawing ------------------------------------------------------------------------------
def _square(ax, x: float, y: float, half: float, yaw: float, color: str) -> None:
    from matplotlib.patches import Polygon

    c, s = np.cos(yaw), np.sin(yaw)
    corners = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    pts = corners @ np.array([[c, s], [-s, c]]) + (x, y)
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor=TEXT, lw=0.6))


def _clean(ax, title: str) -> None:
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=9, color=TEXT)


def draw_task_a(ax, env: mp.ProcessOnce) -> None:
    from matplotlib.patches import Rectangle

    half_w = env.n_slots * mp.SLOT_SPACING / 2 + 0.1
    ax.add_patch(Rectangle((-half_w, -0.12), 2 * half_w, 0.24, facecolor=GRAY_MID, edgecolor="none"))
    for i in range(env.n_slots):
        ax.plot([env.slot_x(i)] * 2, [-0.06, -0.045], color=GRAY, lw=1)
        if not env.has_box[i]:
            continue
        p, yaw = env._box_pose(i)
        _square(ax, p[0], p[1], mp.BOX_HALF, yaw, RED if env.processed[i] else BLUE)
        label = "done,\nturned 45°" if env.processed[i] else "not yet"
        ax.text(p[0], -0.095, label, ha="center", va="center", fontsize=7, color=TEXT2)
    _clean(ax, "A: process each box once")
    ax.set_xlim(*PANEL_X["A"])
    ax.set_ylim(-0.13, 0.07)


def draw_task_b(ax, env: md.DrawerRecall) -> None:
    from matplotlib.patches import Rectangle

    n, w = env.n_drawers, md.DRAWER_WIDTH
    half = w / 2 - 0.005
    x0 = -n * w / 2
    ax.add_patch(Rectangle((x0, -0.15), n * w, 0.3, facecolor=GRAY_MID, edgecolor=TEXT2, lw=0.6))
    for i in range(n):
        x = (i - (n - 1) / 2) * w
        g = env.gap(i)
        color = RED if g > env.note_gap / 2 else WOOD
        # the drawer moves along -y as it opens; draw the part that sticks out of the cabinet
        ax.add_patch(Rectangle((x - half, -0.15 - g), 2 * half, g + 0.02, facecolor=color,
                               edgecolor=TEXT, lw=0.6))
        label = f"ajar\n{g * 100:.1f} cm" if g > env.note_gap / 2 else "shut"
        ax.text(x, -0.24, label, ha="center", va="center", fontsize=7, color=TEXT2)
    ax.text(0, -0.09, "cabinet, front edge (top view)\nrobot away for the delay", ha="center",
            va="center", fontsize=7, color=TEXT2)
    _clean(ax, "B: which drawer opens, after a delay")
    ax.set_xlim(*PANEL_X["B"])
    ax.set_ylim(-0.26, -0.06)


def draw_task_c(ax, env: mc.CountToK) -> None:
    from matplotlib.patches import Rectangle

    half_w = env.k_target * mc.TOKEN_SPACING / 2 + 0.03
    ax.add_patch(Rectangle((-half_w, -0.03), 2 * half_w, 0.11, facecolor=GRAY_MID, edgecolor="none"))
    for y, name in ((0.0, '"to do"'), (env.note_offset, '"done"')):
        ax.plot([-half_w + 0.005, half_w - 0.005], [y, y], color=GRAY, lw=0.8, ls="--", zorder=0)
        ax.text(half_w + 0.005, y, name, ha="left", va="center", fontsize=7, color=TEXT2)
    n_moved = 0
    for i in range(env.k_target):
        p = env.token_pos(i)
        moved = p[1] > env.note_offset / 2
        n_moved += int(moved)
        _square(ax, p[0], p[1], mc.TOKEN_HALF, 0.0, RED if moved else BLUE)
    ax.text(0, -0.05, f"{n_moved} of {env.k_target} done", ha="center", va="center",
            fontsize=7, color=TEXT2)
    _clean(ax, "C: do it exactly K times")
    ax.set_xlim(*PANEL_X["C"])
    ax.set_ylim(-0.08, 0.12)


def main(out_dir: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # place the axes by hand so the three panels share one height (equal aspect in each)
    widths = [(PANEL_X[k][1] - PANEL_X[k][0]) / 0.2 * PANEL_H_IN for k in "ABC"]
    fig_h = PANEL_H_IN + 0.7
    fig = plt.figure(figsize=(FIG_W_IN, fig_h))
    left = (FIG_W_IN - sum(widths) - 2 * GAP_IN) / 2
    axes = []
    for w in widths:
        axes.append(fig.add_axes((left / FIG_W_IN, 0.35 / fig_h, w / FIG_W_IN, PANEL_H_IN / fig_h)))
        left += w + GAP_IN
    draw_task_a(axes[0], task_a_state())
    draw_task_b(axes[1], task_b_state())
    draw_task_c(axes[2], task_c_state())
    fig.text(0.5, 0.1, "red: the physical note the robot left (blue: no note yet)",
             ha="center", fontsize=7.5, color=TEXT2)
    out = Path(out_dir) / "paper_fig1_tasks.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=250, bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "docs/figures")
