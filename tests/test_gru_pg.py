import numpy as np
import pytest

from wam.agents.gru_pg import GRUAgent, GRUPolicy, encode_visit_once, pg_loss_grads
from wam.envs.visit_once import N_ACTIONS, VisitOnce


def _linear_loss(pol, xs, keeps, cl, cv):
    """Loss = sum_t <cl_t, logits_t> + <cv_t, v_t>; returns loss and cache."""
    p = pol.params
    h = np.zeros((xs.shape[1], pol.hidden))
    loss, cache = 0.0, []
    for t in range(len(xs)):
        h_new, c = pol.cell(xs[t], h)
        cache.append(c)
        logits = h_new @ p["Wp"] + p["bp"]
        value = (h_new @ p["wv"] + p["bv"])[:, 0]
        loss += (cl[t] * logits).sum() + (cv[t] * value).sum()
        h = h_new * keeps[t][:, None]
    return loss, cache


def test_bptt_matches_finite_differences():
    rng = np.random.default_rng(0)
    T, B, D, A = 5, 3, 4, 3
    pol = GRUPolicy(D, A, hidden=6, seed=1)
    for k in pol.params:  # make heads non-trivial
        pol.params[k] = pol.params[k] + rng.normal(0, 0.3, pol.params[k].shape)
    xs = rng.normal(size=(T, B, D))
    keeps = np.ones((T, B))
    keeps[2, 1] = 0.0  # one memory wipe
    cl, cv = rng.normal(size=(T, B, A)), rng.normal(size=(T, B))
    _, cache = _linear_loss(pol, xs, keeps, cl, cv)
    grads = pol.backward(cache, keeps, cl, cv)
    eps = 1e-6
    for k, w in pol.params.items():
        idx = tuple(rng.integers(s) for s in w.shape)
        old = w[idx]
        w[idx] = old + eps
        lp, _ = _linear_loss(pol, xs, keeps, cl, cv)
        w[idx] = old - eps
        lm, _ = _linear_loss(pol, xs, keeps, cl, cv)
        w[idx] = old
        num = (lp - lm) / (2 * eps)
        assert np.isclose(grads[k][idx], num, rtol=1e-4, atol=1e-6), k


def test_policy_loss_logit_gradient():
    rng = np.random.default_rng(2)
    T, B, A = 3, 2, 4
    logits = rng.normal(size=(T, B, A))
    values = rng.normal(size=(T, B))
    returns = rng.normal(size=(T, B))
    actions = rng.integers(A, size=(T, B))
    mask = np.ones((T, B))
    mask[2, 0] = 0.0

    def probs_of(lg):
        e = np.exp(lg - lg.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)

    _, dlogits, _ = pg_loss_grads(probs_of(logits), values, actions, returns, mask, 0.5, 0.1)
    eps = 1e-6
    for _ in range(10):
        idx = tuple(rng.integers(s) for s in logits.shape)
        lp, lm = logits.copy(), logits.copy()
        lp[idx] += eps
        lm[idx] -= eps
        fp = pg_loss_grads(probs_of(lp), values, actions, returns, mask, 0.5, 0.1)[0]
        fm = pg_loss_grads(probs_of(lm), values, actions, returns, mask, 0.5, 0.1)[0]
        assert np.isclose(dlogits[idx], (fp - fm) / (2 * eps), atol=1e-6)


def test_encoding():
    env = VisitOnce(length=5, n_items=5, seed=0)
    env.reset()
    env.marks[0] = True
    assert list(encode_visit_once(env)) == [1, 0, 0, 0, 0, 1, 1]


def test_gru_agent_learns_small_task_with_memory():
    """Without notes the task needs memory; the GRU must learn it."""
    env = VisitOnce(length=3, n_items=1, max_steps=12, allow_marks=False, seed=0)
    ag = GRUAgent(env.length + 2, N_ACTIONS, hidden=8, batch=32, lr=1e-2, seed=0)
    ag.train(env, 32 * 400)
    assert ag.evaluate(env, 200)["return"] > 0.6


def test_on_iter_runs_before_each_batch():
    env = VisitOnce(length=3, n_items=1, max_steps=12, allow_marks=False, seed=0)
    ag = GRUAgent(env.length + 2, N_ACTIONS, hidden=4, batch=8, lr=1e-2, seed=0)
    seen = []
    ag.train(env, 8 * 5, on_iter=lambda frac, envs: seen.append((frac, len(envs))))
    assert [f for f, _ in seen] == pytest.approx([0.0, 0.25, 0.5, 0.75, 1.0])
    assert all(n == 8 for _, n in seen)


def _bottleneck_loss(pol, xs, keeps, noise, cl, cv, klw):
    """Linear head loss plus weighted KL of each carried state, with fixed noise."""
    p = pol.params
    h = np.zeros((xs.shape[1], pol.hidden))
    loss, cache = 0.0, []
    for t in range(len(xs)):
        h_new, c = pol.cell(xs[t], h)
        cache.append(c)
        logits = h_new @ p["Wp"] + p["bp"]
        value = (h_new @ p["wv"] + p["bv"])[:, 0]
        loss += (cl[t] * logits).sum() + (cv[t] * value).sum()
        loss += (klw[t] * pol.kl_of(h_new)).sum()
        h = pol.carry(h_new, noise[t]) * keeps[t][:, None]
    return loss, cache


@pytest.mark.parametrize("carry_clip, learned_prior", [(None, False), (0.8, False),
                                                        (None, True), (0.8, True)])
def test_bottleneck_bptt_matches_finite_differences(carry_clip, learned_prior):
    rng = np.random.default_rng(3)
    T, B, D, A, H = 5, 3, 4, 3, 6
    pol = GRUPolicy(D, A, hidden=H, seed=4, bottleneck=True, carry_clip=carry_clip,
                    learned_prior=learned_prior)
    for k in pol.params:
        pol.params[k] = pol.params[k] + rng.normal(0, 0.3, pol.params[k].shape)
    if carry_clip is not None:
        pol.params["log_s"] += 1.5  # enough noise that some carried units are clipped
    xs = rng.normal(size=(T, B, D))
    keeps = np.ones((T, B))
    keeps[1, 2] = 0.0
    noise = rng.normal(size=(T, B, H))
    klw = rng.uniform(0, 1, size=(T, B))
    cl, cv = rng.normal(size=(T, B, A)), rng.normal(size=(T, B))
    _, cache = _bottleneck_loss(pol, xs, keeps, noise, cl, cv, klw)
    if carry_clip is not None:
        pre = np.array([c["h_new"] for c in cache]) + np.exp(pol.params["log_s"]) * noise
        assert 0.1 < (np.abs(pre) > carry_clip).mean() < 0.9
    grads = pol.backward(cache, keeps, cl, cv, noise, klw)
    eps = 1e-6
    for k, w in pol.params.items():
        for _ in range(3):
            idx = tuple(rng.integers(s) for s in w.shape)
            old = w[idx]
            w[idx] = old + eps
            lp, _ = _bottleneck_loss(pol, xs, keeps, noise, cl, cv, klw)
            w[idx] = old - eps
            lm, _ = _bottleneck_loss(pol, xs, keeps, noise, cl, cv, klw)
            w[idx] = old
            assert np.isclose(grads[k][idx], (lp - lm) / (2 * eps), rtol=1e-4, atol=1e-6), k


def test_kl_is_zero_for_the_prior_and_positive_otherwise():
    assert np.isclose(GRUPolicy.kl(np.zeros((1, 4)), np.zeros(4))[0], 0.0)
    assert GRUPolicy.kl(np.full((1, 4), 0.5), np.full(4, -1.0))[0] > 0
    # learned prior: zero when the posterior equals it
    mu, ls = np.full(4, 0.7), np.full(4, -0.5)
    assert np.isclose(GRUPolicy.kl(np.full((1, 4), 0.7), ls, mu, ls)[0], 0.0)


def test_learned_prior_removes_the_cost_of_a_constant_unit():
    """A unit that always holds the same value carries no information; with the
    fixed N(0, 1) prior it still pays h^2 / 2, with a learned prior it pays 0."""
    h = np.full((10, 1), 0.9)
    log_s = np.zeros(1)
    assert GRUPolicy.kl(h, log_s)[0] > 0.4
    assert np.isclose(GRUPolicy.kl(h, log_s, np.full(1, 0.9), np.zeros(1))[0], 0.0)


def test_carry_clip_bounds_the_noisy_state():
    pol = GRUPolicy(3, 2, hidden=5, seed=0, bottleneck=True, carry_clip=1.0)
    pol.params["log_s"][:] = np.log(3.0)
    c = pol.carry(np.full((4, 5), 0.9), np.random.default_rng(0).normal(size=(4, 5)))
    assert np.abs(c).max() <= 1.0


def test_max_noise_caps_the_learned_scale():
    env = VisitOnce(length=3, n_items=1, max_steps=12, allow_marks=False, seed=0)
    ag = GRUAgent(env.length + 2, N_ACTIONS, hidden=4, batch=8, info_cost=1.0,
                  max_noise=1.0, seed=0)
    ag.policy.params["log_s"][:] = 2.0
    ag.train(env, 8 * 2)
    assert ag.policy.params["log_s"].max() <= 0.0


def test_high_info_cost_shuts_internal_memory():
    """With a steep price per nat the agent stops carrying information."""
    env = VisitOnce(length=3, n_items=1, max_steps=12, allow_marks=False, seed=0)
    cheap = GRUAgent(env.length + 2, N_ACTIONS, hidden=8, lr=1e-2, info_cost=0.0, seed=0)
    dear = GRUAgent(env.length + 2, N_ACTIONS, hidden=8, lr=1e-2, info_cost=1.0, seed=0)
    cheap.train(env, 32 * 400)
    dear.train(env, 32 * 400)
    b_cheap, b_dear = cheap.evaluate(env, 200)["mem_bits"], dear.evaluate(env, 200)["mem_bits"]
    assert b_dear < 0.5 * b_cheap


def test_info_price_ramps_up_during_warmup():
    env = VisitOnce(length=3, n_items=1, max_steps=12, allow_marks=False, seed=0)
    ag = GRUAgent(env.length + 2, N_ACTIONS, hidden=4, batch=8, info_cost=0.1,
                  info_warmup=0.5, seed=0)
    ag.train(env, 8 * 3)  # 3 iterations: frac 0, 0.5, 1
    assert np.isclose(ag._price, 0.1)
    ag2 = GRUAgent(env.length + 2, N_ACTIONS, hidden=4, batch=8, info_cost=0.1,
                   info_warmup=0.5, seed=0)
    ag2.train(env, 8 * 1)
    assert ag2._price == 0.0
