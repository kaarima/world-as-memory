import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from wam.agents import FSCAgent  # noqa: E402
from wam.envs.mj_count_to_k import DONE, N_ACTIONS, PRESS, PRESS_NOTE, CountToK, scripted_expert  # noqa: E402


def test_tally_counts_presses_with_notes():
    env = CountToK(k_target=3, mark_cost=0.1, seed=0)
    env.reset()
    assert env.obs_index() == 0
    for i in range(1, 4):
        _, r, done = env.step(PRESS_NOTE)
        assert np.isclose(r, -0.1) and not done
        assert env.obs_index() == i
    _, r, done = env.step(DONE)
    assert done and r == 1.0 and env.success() and env.n_marks == 3


def test_plain_press_leaves_no_trace_and_wrong_count_fails():
    env = CountToK(k_target=2, seed=0)
    env.reset()
    env.step(PRESS)
    assert env.obs_index() == 0  # one press done, the scene looks unchanged
    _, r, done = env.step(DONE)
    assert done and r == -1.0 and not env.success()


def test_no_token_left_means_no_note_and_no_cost():
    env = CountToK(k_target=1, mark_cost=0.3, seed=0)
    env.reset()
    env.step(PRESS_NOTE)
    _, r, _ = env.step(PRESS_NOTE)
    assert r == 0.0 and env.n_marks == 1 and env.count == 2 and env.n_recollect == 1


def test_notes_disabled_and_timeout_penalty():
    env = CountToK(k_target=2, allow_notes=False, mark_cost=0.5, seed=0)
    env.reset()
    total, done = 0.0, False
    while not done:
        _, r, done = env.step(PRESS_NOTE)
        total += r
        assert env.obs_index() == 0
    assert env.t == env.max_steps == 8 and total == -1.0 and env.n_marks == 0


def test_tokens_settle_and_clear_probe_resets_them():
    env = CountToK(k_target=3, clear_notes_at=2, seed=1)
    env.reset()
    env.step(PRESS_NOTE)
    p = env.token_pos(0)
    assert abs(p[2] - 0.01) < 2e-3 and abs(p[1] - 0.05) < 0.015
    env.step(PRESS_NOTE)
    assert env.obs_index() == 0  # tidied after step 2


def test_scripted_expert_solves_every_k():
    for k in (1, 4, 7):
        env = CountToK(k_target=k, seed=k)
        for _ in range(5):
            obs = env.reset()
            pol = scripted_expert(env)
            done = False
            while not done:
                obs, _, done = env.step(pol(obs))
            assert env.success()


def test_memoryless_agent_learns_to_use_the_tally():
    env = CountToK(k_target=3, mark_cost=0.02, seed=0)
    agent = FSCAgent(env.n_obs, N_ACTIONS, memory_bits=0, seed=0)
    agent.train(env, 1500)
    ev = agent.evaluate(CountToK(k_target=3, mark_cost=0.02, seed=1), 50)
    assert ev["success"] > 0.95 and abs(ev["marks"] - 3) < 0.1
