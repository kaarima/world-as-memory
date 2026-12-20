import pytest

pytest.importorskip("mujoco")

from wam.agents.count_reference import (  # noqa: E402
    counter_success,
    min_notes,
    misread_probs,
    run_policy,
    tally_success,
)
from wam.envs.mj_count_to_k import CountToK  # noqa: E402


def test_min_notes_mixed_radix():
    assert min_notes(3, 2) == 0  # 4 memory states are enough
    assert min_notes(7, 2) == 1  # 4 states x 2 token readings = 8 counts
    assert min_notes(5, 2) == 1
    assert min_notes(7, 0) == 7  # pure tally
    assert min_notes(7, 3) == 0


def test_tally_formula_limits():
    assert tally_success(5, 0.0, 0.0) == 1.0
    # small p: about (1 - p)^(K + 1), the last press and the final read
    assert tally_success(5, 0.01, 0.01) == pytest.approx(0.99**6, abs=1e-3)


def test_policies_without_noise_or_wipes_are_perfect():
    env = CountToK(k_target=3, mark_cost=0.02, seed=0)
    assert run_policy(env, "tally", 50)["success"] == 1.0
    assert run_policy(env, "redundant", 50)["success"] == 1.0
    env = CountToK(k_target=3, allow_notes=False, seed=0)
    out = run_policy(env, "counter", 50)
    assert out["success"] == 1.0 and out["marks"] == 0


def test_tally_matches_formula_under_read_noise():
    env = CountToK(k_target=3, obs_noise=0.02, seed=3)
    p_up, p_down = misread_probs(env)
    assert 0.08 < p_up < 0.13
    out = run_policy(env, "tally", 600, seed=3)
    assert out["success"] == pytest.approx(tally_success(3, p_up, p_down), abs=0.06)


def test_tally_ignores_wipes_and_counter_follows_the_wipe_line():
    env = CountToK(k_target=3, seed=4)
    assert run_policy(env, "tally", 100, wipe=0.3, seed=4)["success"] == 1.0
    env = CountToK(k_target=3, allow_notes=False, seed=4)
    out = run_policy(env, "counter", 600, wipe=0.3, seed=4)
    assert out["success"] == pytest.approx(counter_success(3, 0.3), abs=0.06)
