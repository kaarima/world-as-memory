"""Recurrent (GRU) actor-critic trained with policy gradient, in NumPy.

Internal-memory baseline with a continuous hidden state of size ``hidden``.
Episodes are collected in batches; the loss per step is

    -log pi(a_t | h_t) * A_t + c_v / 2 * (v_t - G_t)^2 - beta * H(pi(. | h_t))

with Monte-Carlo returns G_t and advantages A_t = G_t - v_t (no gradient
through A_t). Gradients use backpropagation through time over full episodes;
the update is Adam with gradient-norm clipping.

``wipe_prob`` resets the hidden state to zero between steps (memory loss), as
in ``FSCAgent``.

``info_cost`` (beta) puts a variational information bottleneck on the state
carried to the next step: the carried state is ``h + s * eps`` with
``eps ~ N(0, I)`` and a learned per-unit noise scale ``s = exp(log_s)``, and each
carried step costs ``beta * KL(N(h, s^2) || N(0, I))`` nats. The KL upper-bounds
the information the carried state holds about the past, so beta is a price per
nat of internal memory per step (a soft, learned capacity instead of a fixed
hidden size). The policy and value heads read the noise-free ``h`` of the
current step: only memory across time is charged, not reading the current
observation.

``carry_clip`` (with the bottleneck) clips the noisy carried state to
``[-c, c]``. Without it the noise added at each step accumulates as a random walk
wherever the update gate keeps the old state (z near 1), which is exactly how a
GRU holds memory, so the state drifts far outside the range of ``tanh``. A clip is
a deterministic function of the channel output, so by the data-processing
inequality the KL is still an upper bound on the information carried.

``learned_prior`` replaces the N(0, I) prior with N(mu, sigma^2), mu and sigma
learned per unit. Any prior gives an upper bound on the information (the gap is
the KL from the true marginal to the prior), so learning it only tightens the
bound. With the fixed prior a unit that holds a constant value (no information)
still pays h^2 / 2 nats per step.

Envs must expose ``reset()``, ``step(a) -> (obs, r, done)``, ``success()`` and
a feature vector observation; ``encode`` turns an env into the input vector.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

GATES = ("z", "r", "n")
NOTE_KINDS = ("marks_item", "marks_repeat", "marks_empty")


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def encode_visit_once(env) -> np.ndarray:
    """One-hot position + [item here, mark here]."""
    x = np.zeros(env.length + 2)
    x[env.pos] = 1.0
    x[env.length] = float(env.items[env.pos])
    x[env.length + 1] = float(env.marks[env.pos])
    return x


@dataclass
class GRUPolicy:
    n_in: int
    n_actions: int
    hidden: int = 16
    seed: int | None = None
    bottleneck: bool = False
    carry_clip: float | None = None
    learned_prior: bool = False
    params: dict = field(init=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        d, h, a = self.n_in, self.hidden, self.n_actions
        p = {}
        for g in GATES:
            p[f"W{g}"] = rng.normal(0, 1 / np.sqrt(d), (d, h))
            p[f"U{g}"] = rng.normal(0, 1 / np.sqrt(h), (h, h))
            p[f"b{g}"] = np.zeros(h)
        p["Wp"] = rng.normal(0, 0.01, (h, a))
        p["bp"] = np.zeros(a)
        p["wv"] = rng.normal(0, 0.01, (h, 1))
        p["bv"] = np.zeros(1)
        if self.bottleneck:
            p["log_s"] = np.full(h, -2.0)
            if self.learned_prior:
                p["prior_mu"] = np.zeros(h)
                p["prior_log_sigma"] = np.zeros(h)
        self.params = p

    @staticmethod
    def kl(h: np.ndarray, log_s: np.ndarray, mu: np.ndarray | float = 0.0,
           log_sigma: np.ndarray | float = 0.0) -> np.ndarray:
        """KL(N(h, s^2) || N(mu, sigma^2)) per batch row, in nats."""
        v = np.exp(2 * (log_s - log_sigma))
        return 0.5 * (((h - mu) ** 2) * np.exp(-2 * log_sigma) + v - 1.0
                      - 2 * (log_s - log_sigma)).sum(-1)

    def kl_of(self, h: np.ndarray) -> np.ndarray:
        """KL of the carried state h under this policy's noise scale and prior."""
        p = self.params
        if self.learned_prior:
            return self.kl(h, p["log_s"], p["prior_mu"], p["prior_log_sigma"])
        return self.kl(h, p["log_s"])

    def carry(self, h_new: np.ndarray, eps: np.ndarray) -> np.ndarray:
        """State passed to the next step: h + s * eps, clipped if ``carry_clip``."""
        c = h_new + np.exp(self.params["log_s"]) * eps
        if self.carry_clip is not None:
            c = np.clip(c, -self.carry_clip, self.carry_clip)
        return c

    def cell(self, x: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, dict]:
        p = self.params
        z = sigmoid(x @ p["Wz"] + h @ p["Uz"] + p["bz"])
        r = sigmoid(x @ p["Wr"] + h @ p["Ur"] + p["br"])
        n = np.tanh(x @ p["Wn"] + (r * h) @ p["Un"] + p["bn"])
        h_new = (1 - z) * n + z * h
        return h_new, {"x": x, "h": h, "z": z, "r": r, "n": n, "h_new": h_new}

    def heads(self, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = self.params
        logits = h @ p["Wp"] + p["bp"]
        logits = logits - logits.max(axis=-1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=-1, keepdims=True)
        value = (h @ p["wv"] + p["bv"])[..., 0]
        return probs, value

    def backward(self, cache: list[dict], keep: np.ndarray, dlogits: np.ndarray,
                 dvalue: np.ndarray, noise: np.ndarray | None = None,
                 kl_weight: np.ndarray | None = None) -> dict:
        """BPTT. cache[t] from ``cell``; keep[t] (B,) masks the hidden passed to t+1;
        dlogits (T, B, A) and dvalue (T, B) are loss gradients at each step.

        With the bottleneck, noise[t] (B, H) is the eps used for the state carried
        from t to t+1, and kl_weight[t] (B,) the loss weight of that step's KL."""
        p = self.params
        g = {k: np.zeros_like(v) for k, v in p.items()}
        dh_next = np.zeros_like(cache[0]["h"])
        if self.bottleneck:
            s = np.exp(p["log_s"])
            mu, inv_var = 0.0, 1.0
            if self.learned_prior:
                mu, inv_var = p["prior_mu"], np.exp(-2 * p["prior_log_sigma"])
        for t in reversed(range(len(cache))):
            c = cache[t]
            hn = c["h_new"]
            g["Wp"] += hn.T @ dlogits[t]
            g["bp"] += dlogits[t].sum(0)
            g["wv"] += hn.T @ dvalue[t][:, None]
            g["bv"] += dvalue[t].sum(keepdims=True)
            dcarry = keep[t][:, None] * dh_next
            if self.bottleneck and self.carry_clip is not None:
                dcarry = dcarry * (np.abs(hn + s * noise[t]) < self.carry_clip)
            dh = dlogits[t] @ p["Wp"].T + dvalue[t][:, None] @ p["wv"].T + dcarry
            if self.bottleneck:
                g["log_s"] += (dcarry * s * noise[t]).sum(0)
                w = kl_weight[t][:, None]
                d = (hn - mu) * inv_var
                dh += w * d
                g["log_s"] += (w * (s**2 * inv_var - 1.0)).sum(0)
                if self.learned_prior:
                    g["prior_mu"] -= (w * d).sum(0)
                    g["prior_log_sigma"] += (w * (1.0 - (s**2 + (hn - mu) ** 2) * inv_var)).sum(0)
            z, r, n, h, x = c["z"], c["r"], c["n"], c["h"], c["x"]
            dn = dh * (1 - z)
            dz = dh * (h - n)
            dh_prev = dh * z
            da_n = dn * (1 - n**2)
            g["Wn"] += x.T @ da_n
            g["Un"] += (r * h).T @ da_n
            g["bn"] += da_n.sum(0)
            drh = da_n @ p["Un"].T
            dr = drh * h
            dh_prev += drh * r
            da_z = dz * z * (1 - z)
            g["Wz"] += x.T @ da_z
            g["Uz"] += h.T @ da_z
            g["bz"] += da_z.sum(0)
            dh_prev += da_z @ p["Uz"].T
            da_r = dr * r * (1 - r)
            g["Wr"] += x.T @ da_r
            g["Ur"] += h.T @ da_r
            g["br"] += da_r.sum(0)
            dh_prev += da_r @ p["Ur"].T
            dh_next = dh_prev
        return g


def pg_loss_grads(probs, values, actions, returns, mask, value_coef, entropy_coef):
    """Per-step gradients of the actor-critic loss w.r.t. logits and values.

    probs (T,B,A), values/returns/mask (T,B), actions (T,B) int. Normalized by the
    number of valid steps. Returns (loss, dlogits, dvalue)."""
    n_valid = max(1.0, mask.sum())
    T, B, A = probs.shape
    onehot = np.zeros_like(probs)
    np.put_along_axis(onehot, actions[..., None], 1.0, axis=-1)
    adv = (returns - values) * mask
    logp = np.log(np.clip(probs, 1e-12, None))
    ent = -(probs * logp).sum(-1)
    logp_a = (logp * onehot).sum(-1)
    loss = (-(logp_a * adv) + 0.5 * value_coef * (values - returns) ** 2 * mask
            - entropy_coef * ent * mask).sum() / n_valid
    dlogits = (probs - onehot) * adv[..., None]
    dlogits += entropy_coef * probs * (logp + ent[..., None]) * mask[..., None]
    dvalue = value_coef * (values - returns) * mask
    return loss, dlogits / n_valid, dvalue / n_valid


@dataclass
class Adam:
    lr: float = 3e-3
    b1: float = 0.9
    b2: float = 0.999
    eps: float = 1e-8
    t: int = 0
    m: dict = field(default_factory=dict)
    v: dict = field(default_factory=dict)

    def step(self, params: dict, grads: dict) -> None:
        self.t += 1
        for k, gk in grads.items():
            self.m[k] = self.b1 * self.m.get(k, 0) + (1 - self.b1) * gk
            self.v[k] = self.b2 * self.v.get(k, 0) + (1 - self.b2) * gk**2
            mh = self.m[k] / (1 - self.b1**self.t)
            vh = self.v[k] / (1 - self.b2**self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


@dataclass
class GRUAgent:
    n_in: int
    n_actions: int
    hidden: int = 16
    encode: callable = encode_visit_once
    gamma: float = 0.99
    lr: float = 3e-3
    batch: int = 32
    value_coef: float = 0.5
    entropy_start: float = 0.05
    entropy_end: float = 0.005
    clip: float = 1.0
    wipe_prob: float = 0.0
    info_cost: float | None = None
    info_warmup: float = 0.0
    carry_clip: float | None = None
    max_noise: float | None = None
    learned_prior: bool = False
    seed: int | None = None

    def __post_init__(self) -> None:
        """``info_cost=None``: plain GRU. A number (0 included) adds the bottleneck.
        ``info_warmup``: fraction of training over which the price ramps up from 0.
        ``carry_clip``: see ``GRUPolicy``. ``max_noise``: upper limit on the learned
        noise scale s after each update (s = 1 is the prior; more noise than the
        prior never lowers the KL, it only destroys information; with ``learned_prior``
        the limit is ``max_noise * sigma``). ``learned_prior``: see ``GRUPolicy``."""
        self._price = self.info_cost or 0.0
        self.rng = np.random.default_rng(self.seed)
        self.policy = GRUPolicy(self.n_in, self.n_actions, self.hidden, seed=self.seed,
                                bottleneck=self.info_cost is not None,
                                carry_clip=self.carry_clip,
                                learned_prior=self.learned_prior)
        self.opt = Adam(lr=self.lr)

    def rollout(self, envs: list, greedy: bool = False, record: bool = True) -> dict:
        """Run one episode in each env (in parallel)."""
        B, H = len(envs), self.hidden
        for e in envs:
            e.reset()
        h = np.zeros((B, H))
        alive = np.ones(B, dtype=bool)
        caches, keeps, probs_l, vals_l, acts, rews, masks, noises = [], [], [], [], [], [], [], []
        totals = np.zeros(B)
        kl_sum, kl_n = np.zeros(B), np.zeros(B)
        bn = self.policy.bottleneck
        while alive.any():
            x = np.stack([self.encode(e) for e in envs])
            h_new, cache = self.policy.cell(x, h)
            probs, value = self.policy.heads(h_new)
            if greedy:
                a = probs.argmax(-1)
            else:
                cum = probs.cumsum(-1)
                a = (self.rng.random((B, 1)) > cum).sum(-1).clip(0, self.n_actions - 1)
            r = np.zeros(B)
            now_alive = alive.copy()
            for i, e in enumerate(envs):
                if alive[i]:
                    _, r[i], done = e.step(int(a[i]))
                    if done:
                        alive[i] = False
            totals += r
            keep = (self.rng.random(B) >= self.wipe_prob).astype(float) if self.wipe_prob else np.ones(B)
            if record:
                caches.append(cache)
                keeps.append(keep)
                probs_l.append(probs)
                vals_l.append(value)
                acts.append(a)
                rews.append(r)
                masks.append(now_alive.astype(float))
            carry = h_new
            if bn:
                eps = self.rng.normal(size=h_new.shape)
                carry = self.policy.carry(h_new, eps)
                if record:
                    noises.append(eps)
                used = alive  # the carried state is read only if the episode goes on
                kl_sum += self.policy.kl_of(h_new) * used
                kl_n += used
            h = carry * keep[:, None]
        out = {
            "return": totals,
            "success": np.array([float(e.success()) for e in envs]),
            "marks": np.array([float(getattr(e, "n_marks", 0)) for e in envs]),
            "recollect": np.array([float(getattr(e, "n_recollect", 0)) for e in envs]),
            "steps": np.array([float(e.t) for e in envs]),
        }
        for kind in NOTE_KINDS:  # what the notes were written on (VisitOnce only)
            if hasattr(envs[0], f"n_{kind}"):
                out[kind] = np.array([float(getattr(e, f"n_{kind}")) for e in envs])
        if bn:  # mean nats per carried step, reported in bits
            out["mem_bits"] = kl_sum / np.maximum(kl_n, 1) / np.log(2)
        if record:
            out.update(cache=caches, keep=np.array(keeps), probs=np.array(probs_l),
                       values=np.array(vals_l), actions=np.array(acts),
                       rewards=np.array(rews), mask=np.array(masks))
            if bn:
                out["noise"] = np.array(noises)
        return out

    def update(self, ro: dict, entropy_coef: float) -> float:
        rew, mask = ro["rewards"], ro["mask"]
        G = np.zeros_like(rew)
        running = np.zeros(rew.shape[1])
        for t in reversed(range(len(rew))):
            running = rew[t] + self.gamma * running * mask[t]
            G[t] = running
        loss, dlogits, dvalue = pg_loss_grads(
            ro["probs"], ro["values"], ro["actions"], G, mask, self.value_coef, entropy_coef
        )
        noise = kl_weight = None
        if self.policy.bottleneck:
            noise = ro["noise"]
            carried = np.zeros_like(mask)  # step t's state is read at t+1
            carried[:-1] = mask[1:]
            kl_weight = self._price * carried / max(1.0, mask.sum())
        grads = self.policy.backward(ro["cache"], ro["keep"], dlogits, dvalue, noise, kl_weight)
        norm = np.sqrt(sum((g**2).sum() for g in grads.values()))
        if norm > self.clip:
            grads = {k: g * self.clip / norm for k, g in grads.items()}
        self.opt.step(self.policy.params, grads)
        if self.policy.bottleneck and self.max_noise is not None:
            p = self.policy.params
            top = np.log(self.max_noise) + p.get("prior_log_sigma", 0.0)
            p["log_s"] = np.minimum(p["log_s"], top)
        return float(loss)

    def train(self, env, episodes: int, on_iter=None) -> list[float]:
        """``on_iter(frac, envs)``, if given, runs before each batch (frac goes 0 -> 1),
        e.g. to change an env cost on a schedule."""
        envs = [copy.deepcopy(env) for _ in range(self.batch)]
        for i, e in enumerate(envs):
            e.rng = np.random.default_rng(self.rng.integers(1 << 31) + i)
        n_iter = max(1, episodes // self.batch)
        curve = []
        for it in range(n_iter):
            frac = it / max(1, n_iter - 1)
            beta = self.entropy_start + (self.entropy_end - self.entropy_start) * frac
            if self.info_cost:
                ramp = min(1.0, frac / self.info_warmup) if self.info_warmup > 0 else 1.0
                self._price = self.info_cost * ramp
            if on_iter is not None:
                on_iter(frac, envs)
            ro = self.rollout(envs)
            self.update(ro, beta)
            curve.append(float(ro["return"].mean()))
        return curve

    def evaluate(self, env, episodes: int = 200, greedy: bool = False) -> dict:
        """Stochastic by default: a greedy recurrent policy can get stuck in loops."""
        envs = [copy.deepcopy(env) for _ in range(episodes)]
        for i, e in enumerate(envs):
            e.rng = np.random.default_rng((env.seed or 0) * 100_003 + i)
        ro = self.rollout(envs, greedy=greedy, record=False)
        keys = ("return", "success", "marks", "recollect", "steps") + NOTE_KINDS + (
            ("mem_bits",) if self.policy.bottleneck else ())
        return {k: float(ro[k].mean()) for k in keys if k in ro}
