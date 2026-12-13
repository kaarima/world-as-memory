import numpy as np

from wam.agents import FSCAgent
from wam.envs.visit_once import COLLECT, COLLECT_MARK, MARK, N_ACTIONS, RIGHT, VisitOnce


def test_obs_index_is_unique_and_in_range():
    env = VisitOnce(length=5, n_items=2, seed=1)
    env.reset()
    seen = set()
    for p in range(env.length):
        for item in (False, True):
            for mark in (False, True):
                env.pos, env.items[p], env.marks[p] = p, item, mark
                idx = env.obs_index()
                assert 0 <= idx < env.n_obs
                seen.add(idx)
    assert len(seen) == env.n_obs


def test_collect_mark_collects_marks_and_charges_cost():
    env = VisitOnce(length=4, n_items=4, mark_cost=0.1, seed=0)
    env.reset()
    _, r, _ = env.step(COLLECT_MARK)
    assert np.isclose(r, 0.9)
    assert env.marks[0] and env.collected[0] and env.n_marks == 1


def test_collect_mark_without_marks_is_plain_collect():
    env = VisitOnce(length=4, n_items=4, allow_marks=False, mark_cost=0.1, seed=0)
    env.reset()
    _, r, _ = env.step(COLLECT_MARK)
    assert r == 1.0 and not env.marks[0] and env.n_marks == 0
    _, r, _ = env.step(MARK)
    assert r == 0.0 and not env.marks.any()


def test_interruptions_move_the_agent():
    env = VisitOnce(length=10, n_items=1, interrupt_prob=1.0, max_steps=50, seed=0)
    env.reset()
    positions = set()
    for _ in range(30):
        env.step(COLLECT)
        positions.add(env.pos)
    assert len(positions) > 3


def test_joint_action_split_roundtrip():
    ag = FSCAgent(n_obs=8, n_env_actions=N_ACTIONS, memory_bits=2, seed=0)
    pairs = {ag.split(u) for u in range(ag.n_joint)}
    assert pairs == {(a, m) for a in range(N_ACTIONS) for m in range(4)}


def test_wipe_resets_memory():
    ag = FSCAgent(n_obs=8, n_env_actions=N_ACTIONS, memory_bits=2, wipe_prob=1.0, seed=0)
    assert ag._next_mem(3) == 0
    ag.wipe_prob = 0.0
    assert ag._next_mem(3) == 3


def test_memoryless_agent_learns_to_mark_and_solve():
    env = VisitOnce(length=4, n_items=2, max_steps=20, mark_cost=0.02, seed=0)
    ag = FSCAgent(env.n_obs, N_ACTIONS, memory_bits=0, seed=0)
    ag.train(env, 1500)
    ev = ag.evaluate(env, 100)
    assert ev["success"] > 0.9
    assert ev["marks"] >= 1.5  # it writes notes on the items


def test_memoryless_agent_fails_without_marks():
    env = VisitOnce(length=4, n_items=2, max_steps=20, allow_marks=False, seed=0)
    ag = FSCAgent(env.n_obs, N_ACTIONS, memory_bits=0, seed=0)
    ag.train(env, 1500)
    assert ag.evaluate(env, 100)["success"] < 0.5


def test_one_bit_of_internal_memory_solves_without_marks():
    env = VisitOnce(length=4, n_items=2, max_steps=20, allow_marks=False, seed=0)
    ag = FSCAgent(env.n_obs, N_ACTIONS, memory_bits=1, seed=0)
    ag.train(env, 3000)
    assert ag.evaluate(env, 100)["success"] > 0.9


def test_scripted_memoryless_collect_mark_policy():
    """Reactive rule: COLLECT_MARK on unmarked items, otherwise move right."""
    env = VisitOnce(length=6, n_items=3, max_steps=30, seed=3)
    obs = env.reset()
    for _ in range(12):
        _, item, mark = obs
        obs, _, _ = env.step(COLLECT_MARK if item and not mark else RIGHT)
    assert env.success() and env.n_marks == 3
    assert not np.any(env.collected & ~env.items)


def test_clear_marks_at_erases_notes():
    env = VisitOnce(length=4, n_items=4, clear_marks_at=2, seed=0)
    env.reset()
    env.step(COLLECT_MARK)
    assert env.marks[0]
    env.step(RIGHT)
    assert not env.marks.any() and env.collected[0]


def test_separate_note_ablation_disables_combined_mark():
    env = VisitOnce(length=4, n_items=4, combined_note=False, seed=0)
    env.reset()
    _, r, _ = env.step(COLLECT_MARK)
    assert r == 1.0 and env.collected[0] and not env.marks[0]
    env.step(MARK)
    assert env.marks[0]
