import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from wam.envs.mj_gripper_process_once import GripperProcessOnce  # noqa: E402
from wam.envs.mj_process_once import PROCESS, PROCESS_NOTE, scripted_expert  # noqa: E402


def _go_to_box(env):
    env.pos = int(np.flatnonzero(env.has_box)[0])
    env._obs()


def test_hand_lifts_the_box_through_the_weld():
    env = GripperProcessOnce(seed=0)
    env.reset()
    _go_to_box(env)
    i = env.pos
    p, yaw = env._box_pose(i)
    env.data.mocap_pos[env._mocap] = (p[0], p[1], p[2])
    mujoco.mj_forward(env.model, env.data)
    env._grasp(i)
    env._move(np.array([p[0], p[1], env.lift_height]), yaw + 0.5)
    for _ in range(25):  # the box lags the moving hand a little; let it catch up
        mujoco.mj_step(env.model, env.data)
    q, qyaw = env._box_pose(i)
    assert abs(q[2] - env.lift_height) < 5e-3
    assert abs(qyaw - (yaw + 0.5)) < 0.05


@pytest.mark.parametrize("kind", ["yaw", "offset"])
def test_note_is_written_by_motion_and_costs_its_extra_time(kind):
    env = GripperProcessOnce(note_kind=kind, seed=0)
    env.reset()
    _go_to_box(env)
    assert env.obs_index() % 3 == 1
    _, r, _ = env.step(PROCESS_NOTE)
    assert env.obs_index() % 3 == 2 and env.n_marks == 1
    assert 0 < 1.0 - r < env.nominal_note_cost + 0.01
    p, _ = env._box_pose(env.pos)
    assert abs(p[2] - 0.025) < 2e-3  # resting on the table again
    _, r, _ = env.step(PROCESS)  # plain re-process puts it back and pays the way back
    assert env.obs_index() % 3 == 1 and r <= -1.0


def test_plain_process_costs_nothing_extra():
    env = GripperProcessOnce(seed=1)
    env.reset()
    _go_to_box(env)
    _, r, _ = env.step(PROCESS)
    assert np.isclose(r, 1.0, atol=2e-3)


def test_notes_disabled_writes_nothing():
    env = GripperProcessOnce(allow_notes=False, seed=0)
    env.reset()
    _go_to_box(env)
    env.step(PROCESS_NOTE)
    assert env.n_marks == 0 and env.obs_index() % 3 == 1


def test_scripted_expert_solves_the_gripper_task_with_interruptions():
    env = GripperProcessOnce(seed=2, interrupt_prob=0.1)
    succ = []
    for _ in range(15):
        obs = env.reset()
        pol = scripted_expert(env)
        done = False
        while not done:
            obs, _, done = env.step(pol(obs))
        succ.append(env.success() and env.n_recollect == 0)
    assert np.mean(succ) > 0.85
