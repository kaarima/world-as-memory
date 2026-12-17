import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from wam.envs.mj_process_once import (  # noqa: E402
    DONE, LEFT, PROCESS, PROCESS_NOTE, RIGHT, ProcessOnce, scripted_expert,
)


def _go_to_box(env):
    env.pos = int(np.flatnonzero(env.has_box)[0])
    env._obs()


@pytest.mark.parametrize("kind", ["yaw", "offset"])
def test_note_is_readable_from_the_box_pose(kind):
    env = ProcessOnce(note_kind=kind, seed=0)
    env.reset()
    _go_to_box(env)
    assert env.obs_index() % 3 == 1
    _, r, _ = env.step(PROCESS_NOTE)
    assert r == 1.0 and env.n_marks == 1
    assert env.obs_index() % 3 == 2
    _, r, _ = env.step(PROCESS)  # re-processing costs and puts the box back plain
    assert r == -1.0 and env.obs_index() % 3 == 1


def test_notes_disabled_place_box_plain_and_hidden_state_not_observed():
    env = ProcessOnce(allow_notes=False, mark_cost=0.5, seed=0)
    env.reset()
    _go_to_box(env)
    before = env.obs_index()
    _, r, _ = env.step(PROCESS_NOTE)
    assert r == 1.0 and env.n_marks == 0
    assert env.obs_index() == before  # processed and unprocessed look the same


def test_box_settles_on_the_table():
    env = ProcessOnce(seed=3)
    env.reset()
    _go_to_box(env)
    env.step(PROCESS_NOTE)
    p, _ = env._box_pose(env.pos)
    assert abs(p[2] - 0.025) < 2e-3


def test_clear_notes_probe_erases_notes():
    env = ProcessOnce(seed=0, clear_notes_at=2)
    env.reset()
    _go_to_box(env)
    env.step(PROCESS_NOTE)
    assert env.obs_index() % 3 == 2
    env.step(LEFT if env.pos > 0 else RIGHT)
    env.pos = int(np.flatnonzero(env.has_box)[0])
    env._obs()
    assert env.obs_index() % 3 == 1


def test_mark_cost_and_done_penalty():
    env = ProcessOnce(seed=0, mark_cost=0.2)
    env.reset()
    _go_to_box(env)
    _, r, _ = env.step(PROCESS_NOTE)
    assert np.isclose(r, 0.8)
    _, r, done = env.step(DONE)
    assert done and r == -(env.n_objects - 1)


def test_scripted_expert_solves_task_with_interruptions():
    env = ProcessOnce(seed=1, interrupt_prob=0.1)
    succ = []
    for _ in range(30):
        obs = env.reset()
        pol = scripted_expert(env)
        done = False
        while not done:
            obs, _, done = env.step(pol(obs))
        succ.append(env.success() and env.n_recollect == 0)
    assert np.mean(succ) > 0.9


def test_gru_encoding_reads_the_note_signal():
    from wam.envs.mj_process_once import encode_process_once

    env = ProcessOnce(n_slots=4, n_objects=1, seed=0)
    env.reset()
    _go_to_box(env)
    x = encode_process_once(env)
    assert x.shape == (6,) and x[env.pos] == 1.0 and x[4] == 1.0 and abs(x[5]) < 0.4
    env.step(PROCESS_NOTE)
    assert encode_process_once(env)[5] > 0.6
