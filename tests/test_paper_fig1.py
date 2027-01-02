"""The Fig. 1 episode states really show the notes the figure claims."""

import sys
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import paper_fig1_tasks as fig1  # noqa: E402


def test_task_a_two_boxes_turned_one_not():
    env = fig1.task_a_state()
    boxes = np.flatnonzero(env.has_box)
    turned = [b for b in boxes if abs(env._box_pose(b)[1]) > env.note_threshold()]
    assert env.processed.sum() == 2
    assert sorted(turned) == sorted(np.flatnonzero(env.processed))


def test_task_b_only_the_drawer_that_opens_is_ajar():
    env = fig1.task_b_state()
    ajar = [i for i in range(env.n_drawers) if env.gap(i) > env.note_gap / 2]
    assert ajar == [env.target]
    assert env.stage == env.n_drawers  # in the delay


def test_task_c_tally_matches_repetitions():
    env = fig1.task_c_state()
    moved = sum(env.token_pos(i)[1] > env.note_offset / 2 for i in range(env.k_target))
    assert moved == env.count == 4
