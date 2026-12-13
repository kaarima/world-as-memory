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
