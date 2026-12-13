import numpy as np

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
