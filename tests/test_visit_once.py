import numpy as np

from wam.envs.visit_once import COLLECT, DONE, LEFT, MARK, RIGHT, VisitOnce


def sweep(env, use_marks):
    """Scripted reactive policy: collect any item, using marks if allowed."""
    obs = env.reset()
    total = 0.0
    for _ in range(2):  # two sweeps right then left: a memoryless policy re-collects
        for direction in (RIGHT, LEFT):
            for _ in range(env.length):
                _, item, mark = obs
                if item and not mark:
                    obs, r, _ = env.step(COLLECT)
                    total += r
                    if use_marks:
                        obs, r, _ = env.step(MARK)
                        total += r
                obs, r, _ = env.step(direction)
                total += r
    obs, r, _ = env.step(DONE)
    return total + r


def test_marks_let_a_memoryless_policy_succeed():
    env = VisitOnce(length=6, n_items=3, max_steps=500, seed=0)
    assert sweep(env, use_marks=True) == 3.0


def test_without_marks_the_same_policy_recollects():
    env = VisitOnce(length=6, n_items=3, allow_marks=False, max_steps=500, seed=0)
    assert sweep(env, use_marks=False) < 3.0


def test_note_kinds_are_counted():
    env = VisitOnce(length=6, n_items=3, max_steps=50, seed=0)
    env.reset()
    item = int(np.flatnonzero(env.items)[0])
    empty = int(np.flatnonzero(~env.items)[0])
    env.pos = item
    env.step(MARK)
    env.step(MARK)
    env.pos = empty
    env.step(MARK)
    assert (env.n_marks_item, env.n_marks_repeat, env.n_marks_empty) == (1, 1, 1)
    assert env.n_marks == 3 and env.marks[empty]


def test_blocked_empty_marks_cost_but_leave_no_trace():
    env = VisitOnce(length=6, n_items=3, max_steps=50, mark_cost=0.1,
                    block_empty_marks=True, seed=0)
    env.reset()
    empty = int(np.flatnonzero(~env.items)[0])
    env.pos = empty
    _, r, _ = env.step(MARK)
    assert r == -0.1 and not env.marks[empty] and env.n_marks_empty == 1
    item = int(np.flatnonzero(env.items)[0])
    env.pos = item
    env.step(MARK)
    assert env.marks[item]
