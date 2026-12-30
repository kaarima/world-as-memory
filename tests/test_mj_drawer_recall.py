import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from wam.agents import FSCAgent  # noqa: E402
from wam.agents.drawer_reference import (  # noqa: E402
    bits_needed,
    both_success,
    capacity_bound,
    memory_success,
    misread_probs,
    note_gap_stats,
    note_success,
    note_timelines,
    offline_success,
    register_success,
    run_policy,
)
from wam.envs.mj_drawer_recall import CLOSE, CLOSE_AJAR, OPEN0, DrawerRecall, scripted_expert  # noqa: E402


def _walk_to_choice(env, ajar=True):
    while env.stage < env.n_drawers:
        env.step(CLOSE_AJAR if ajar else CLOSE)
    while env.stage == env.n_drawers:
        env.step(CLOSE)


def test_only_the_unlocked_drawer_opens_and_is_seen_only_in_front():
    env = DrawerRecall(n_drawers=3, delay=2, seed=0)
    for _ in range(10):
        env.reset()
        seen = []
        while env.stage < 3:
            seen.append(env._front)
            env.step(CLOSE)
        assert seen == [int(i == env.target) for i in range(3)]
        assert all(env.gap(i) < 1e-3 for i in range(3))  # all shut: nothing to read


def test_ajar_note_is_read_and_charged_once():
    env = DrawerRecall(n_drawers=4, delay=3, mark_cost=0.1, seed=1)
    env.reset()
    total = 0.0
    while env.stage < 4:
        _, r, _ = env.step(CLOSE_AJAR)
        total += r
    assert np.isclose(total, -0.1) and env.n_marks == 1
    assert env._pattern == 1 << env.target
    assert abs(env.gap(env.target) - env.note_gap) < 0.015


def test_choice_reward_and_timeout():
    env = DrawerRecall(n_drawers=2, delay=1, seed=2)
    env.reset()
    _walk_to_choice(env)
    _, r, done = env.step(OPEN0 + env.target)
    assert done and r == 1.0 and env.success()
    env.reset()
    _walk_to_choice(env)
    _, r, done = env.step(OPEN0 + 1 - env.target)
    assert done and r == -1.0 and not env.success()
    env.reset()
    _walk_to_choice(env)
    _, r1, d1 = env.step(CLOSE)
    _, r2, d2 = env.step(CLOSE)
    assert not d1 and d2 and r1 + r2 == -1.0 and env.t == env.max_steps


def test_notes_disabled_and_clear_probe():
    env = DrawerRecall(n_drawers=3, delay=2, allow_notes=False, mark_cost=0.5, seed=3)
    env.reset()
    _walk_to_choice(env)
    assert env._pattern == 0 and env.n_marks == 0
    env = DrawerRecall(n_drawers=3, delay=2, clear_notes_at=4, seed=3)
    env.reset()
    while env.t < 4:
        env.step(CLOSE_AJAR)
    assert env._pattern == 0  # tidied after step 4


def test_vibration_moves_only_the_unlocked_drawer():
    env = DrawerRecall(n_drawers=3, delay=6, vibration=0.2, seed=4)
    env.reset()
    while env.stage < 3:
        env.step(CLOSE_AJAR)
    g0 = env.gap(env.target)
    while env.stage == 3:
        env.step(CLOSE)
    assert abs(env.gap(env.target) - g0) > 1e-4
    assert all(env.gap(i) < 1e-4 for i in range(3) if i != env.target)


def test_scripted_expert_and_closed_forms():
    env = DrawerRecall(n_drawers=4, delay=3, seed=5)
    pol = scripted_expert(env)
    wins = 0
    for _ in range(40):
        obs = env.reset()
        done = False
        while not done:
            obs, _, done = env.step(pol(obs))
        wins += env.success()
    assert wins >= 39
    assert bits_needed(2) == 1 and bits_needed(3) == 2 and bits_needed(4) == 2
    assert np.isclose(memory_success(3, 2, 0.0), 1.0)
    assert np.isclose(memory_success(2, 0, 1.0), 0.5)
    assert np.isclose(memory_success(4, 3, 0.0, k_bits=1), capacity_bound(4, 1)) and capacity_bound(4, 3) == 1.0
    # the free memory state goes to drawer 0, whose index would face the most wipes
    w, n, d = 0.1, 3, 2
    last_free = (1 + sum((1 - w) ** (n + d - j) for j in range(n - 1))) / n
    assert memory_success(n, d, w) > last_free
    sim = run_policy(DrawerRecall(n_drawers=3, delay=4, seed=6), "memory", 1500, wipe=0.08, seed=6)
    assert abs(sim["success"] - memory_success(3, 4, 0.08)) < 0.04
    noisy = DrawerRecall(n_drawers=3, delay=1, obs_noise=0.009, seed=7)
    pu, pd = misread_probs(noisy, *note_gap_stats(noisy, 200))
    sim = run_policy(noisy, "note", 1500, seed=7)
    assert abs(sim["success"] - note_success(3, pu, pd)) < 0.04


def test_memoryless_agent_learns_the_ajar_note():
    env = DrawerRecall(n_drawers=2, delay=2, mark_cost=0.02, seed=0)
    agent = FSCAgent(env.n_obs, env.n_actions, memory_bits=0, q_init=1.5, seed=0)
    agent.train(env, 3000, eps_start=0.1)
    ev = agent.evaluate(DrawerRecall(n_drawers=2, delay=2, mark_cost=0.02, seed=1), 100)
    assert ev["success"] > 0.95 and abs(ev["marks"] - 1) < 0.1


def test_gru_encoding_matches_the_tabular_observation():
    from wam.envs.mj_drawer_recall import encode_drawer_recall, encode_size

    env = DrawerRecall(n_drawers=3, delay=2, seed=0)
    env.reset()
    x = encode_drawer_recall(env)
    assert x.shape == (encode_size(3),)
    assert x[env.stage] == 1.0 and x[: env.n_stages].sum() == 1.0
    _walk_to_choice(env)
    x = encode_drawer_recall(env)
    assert x[env.n_drawers + 1] == 1.0  # choice stage
    bits = [(env._pattern >> i) & 1 for i in range(3)]
    assert list(x[env.n_drawers + 3:]) == bits


def test_shut_drawers_on_their_catch_do_not_leak_the_answer():
    # With vibrate_shut (old default) the shut unlocked drawer creeps out and a
    # policy with no memory and no note beats chance; on the catch it cannot.
    env = DrawerRecall(n_drawers=4, delay=8, vibration=0.3, vibrate_shut=False, allow_notes=False, seed=8)
    for _ in range(20):
        env.reset()
        _walk_to_choice(env, ajar=False)
        assert env._pattern == 0 and all(env.gap(i) < 1e-3 for i in range(4))


def test_away_during_the_delay_sees_nothing_until_the_choice():
    env = DrawerRecall(n_drawers=3, delay=3, watch_delay=False, seed=9)
    env.reset()
    while env.stage < 3:
        env.step(CLOSE_AJAR)
    assert env._pattern == 0  # delay stage: away
    while env.stage == 3:
        env.step(CLOSE)
    assert env._pattern == 1 << env.target  # back at the choice


def test_offline_replay_matches_closed_forms_and_the_information_bound():
    env = DrawerRecall(n_drawers=4, delay=8, vibration=0.25, vibrate_shut=False, seed=10)
    tl = note_timelines(env, 600)
    w = 0.03
    r = {p: offline_success(tl, p, w, seed=1) for p in ("note", "memory", "both", "refresh")}
    away = {p: offline_success(tl, p, w, watch=False, seed=1) for p in ("both", "refresh")}
    assert abs(r["memory"]["success"] - memory_success(4, 8, w)) < 0.06
    closed = both_success(4, memory_success(4, 8, w), r["note"]["success"])
    assert abs(r["both"]["success"] - closed) < 0.04
    assert r["refresh"]["success"] >= r["both"]["success"]
    assert away["refresh"]["success"] >= away["both"]["success"]  # away: copies only in the drawer phase
    assert away["refresh"]["success"] <= r["refresh"]["success"] + 0.03
    assert r["refresh"]["success"] <= r["refresh"]["info_bound"] + 0.03
    assert away["both"]["success"] <= away["both"]["info_bound"] + 0.03
    online = run_policy(DrawerRecall(n_drawers=4, delay=8, vibration=0.25, vibrate_shut=False, seed=11),
                        "refresh", 400, wipe=w, seed=2)["success"]
    assert abs(online - r["refresh"]["success"]) < 0.07


def test_persistent_register_control():
    # wipes and vibration reach memory and the note, not the register
    env = DrawerRecall(n_drawers=4, delay=6, vibration=0.3, vibrate_shut=False, seed=11)
    reg = run_policy(env, "register", 300, wipe=0.3, seed=11)
    assert reg["success"] == 1.0 and reg["marks"] == 0.0
    assert register_success(4) == 1.0
    mem = run_policy(env, "memory", 300, wipe=0.3, seed=11)
    note = run_policy(env, "note", 300, seed=11)
    assert mem["success"] < 0.6 and note["success"] < 0.95
    # with too few bits only capacity limits it
    small = run_policy(DrawerRecall(n_drawers=4, delay=3, seed=12), "register", 600, wipe=0.5, seed=12, k_bits=1)
    assert abs(small["success"] - register_success(4, 1)) < 0.06 and register_success(4, 1) == 0.5


def test_remark_nudges_only_a_drawer_off_its_catch():
    env = DrawerRecall(n_drawers=4, delay=4, allow_remark=True, vibrate_shut=False, seed=5)
    env.reset()
    while env.t < env.n_drawers:
        env.step(CLOSE)  # no note: every drawer shut
    for i in range(env.n_drawers):
        env.step(OPEN0 + i)  # a nudge on a shut drawer does nothing, locked or not
    assert all(env.gap(i) < env.catch_gap for i in range(env.n_drawers))
    assert env.n_marks == 4
    # off by default: delay actions stay waits
    plain = DrawerRecall(n_drawers=3, delay=2, seed=5)
    plain.reset()
    while plain.t < plain.n_drawers:
        plain.step(CLOSE)
    plain.step(OPEN0)
    assert plain.n_marks == 0 and plain.gap(0) < plain.catch_gap
    with pytest.raises(ValueError):
        DrawerRecall(allow_remark=True, watch_delay=False)


def test_remark_cost_is_separate_from_the_note_cost():
    def wait_reward(**kw):
        env = DrawerRecall(n_drawers=3, delay=2, allow_remark=True, mark_cost=0.02, seed=3, **kw)
        env.reset()
        while env.t < env.n_drawers:
            env.step(CLOSE)
        return env.step(OPEN0)[1]

    assert wait_reward() == pytest.approx(-0.02)  # default: a nudge costs as much as a note
    assert wait_reward(remark_cost=0.005) == pytest.approx(-0.005)
    assert wait_reward(remark_cost=0.0) == 0.0


def test_remark_tops_up_a_creeping_note():
    # gradual creep (vibration 0.2): memory restores a faint note, beating refresh
    kw = dict(n_drawers=4, delay=16, vibration=0.2, vibrate_shut=False, allow_remark=True)
    rem = run_policy(DrawerRecall(seed=7, **kw), "remark", 400, wipe=0.02, seed=7)
    ref = run_policy(DrawerRecall(seed=7, **kw), "refresh", 400, wipe=0.02, seed=7)
    assert rem["success"] >= ref["success"] and rem["success"] > 0.95 and rem["marks"] > 1
