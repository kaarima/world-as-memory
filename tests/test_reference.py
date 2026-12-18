import numpy as np

from wam.agents.reference import decode, level, run_frontier
from wam.envs.visit_once import VisitOnce


def env(**kw):
    return VisitOnce(length=6, n_items=3, max_steps=40, allow_marks=False, seed=1, **kw)


def test_frontier_policy_is_perfect_without_notes_even_with_interruptions():
    out = run_frontier(env(interrupt_prob=0.1), 300)
    assert out["return"] == 3.0 and out["success"] == 1.0
    # f takes at most 7 values, so it can never hold more than log(7) nats per step
    assert 0 < out["discrete_nats"] <= np.log(7) * out["carried_steps"]


def test_levels_round_trip():
    f = np.arange(7)
    assert (decode(level(f, 6), 6) == f).all()


def test_channel_noise_trades_return_for_memory_cost():
    quiet = run_frontier(env(interrupt_prob=0.1), 300, noise_scale=0.01)
    loud = run_frontier(env(interrupt_prob=0.1), 300, noise_scale=0.5)
    assert quiet["return"] > loud["return"]
    assert quiet["channel_nats"] > loud["channel_nats"]
