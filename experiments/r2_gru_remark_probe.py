"""Task B: when does the GRU that may nudge actually nudge?

Re-trains the ``note_remark`` GRU of ``r2_gru_task_b_crossover.py --remark``
(same config and seeds, so the same agents), then plays stochastic evaluation
episodes and logs every nudge (``OPEN_i`` during the wait) against what the
agent saw just before it acted:

- ``visible``: the noisy ajar bit of the opened drawer read 1 (note in view)
- ``none_seen``: no ajar bit read 1 (the case the hand-built ``remark`` nudges in)
- ``other_seen``: some other drawer read ajar, not the opened one

and whether the nudge hit the opened drawer and whether it moved it (the drawer
was still off its catch). It also counts missed chances: wait steps where the
note was out of view, the drawer could still be nudged, and the agent did not
nudge it.

Run:
    python experiments/r2_gru_remark_probe.py --cell 0.05:0.3 --delay 16 \
        [--episodes 48000] [--seeds 5] [--eval-episodes 2000]

``--nudge-cost-start c --nudge-cost-warmup f``: during training a nudge costs c
at first and the cost rises linearly to the note cost (MARK_COST) over the
first fraction f of training, so nudging is cheap to try early on. Notes and
evaluation always use MARK_COST.
"""

import argparse
import copy
import json
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from r2_gru_task_b_crossover import EVAL_BATCH, HIDDEN, LR, MARK_COST, N, make_env

from wam.agents.gru_pg import GRUAgent
from wam.envs.mj_drawer_recall import (
    OPEN0,
    DrawerRecall,
    encode_drawer_recall,
    encode_size,
)

KINDS = ("visible", "none_seen", "other_seen")


def probe(agent: GRUAgent, env: DrawerRecall, episodes: int) -> dict:
    """Stochastic rollouts with the agent's own sampling and memory wipes."""
    envs = [copy.deepcopy(env) for _ in range(episodes)]
    for i, e in enumerate(envs):
        e.rng = np.random.default_rng((env.seed or 0) * 100_003 + i)
        e.reset()
    B = len(envs)
    h = np.zeros((B, agent.hidden))
    alive = np.ones(B, dtype=bool)
    c = {f"{k}_{x}": 0 for k in KINDS for x in ("target", "wrong")}
    c.update(moved=0, nudges=0, chances=0, missed=0, wait_steps=0)
    c.update({f"wait_{k}": 0 for k in KINDS})
    while alive.any():
        x = np.stack([agent.encode(e) for e in envs])
        h_new, _ = agent.policy.cell(x, h)
        probs, _ = agent.policy.heads(h_new)
        a = (agent.rng.random((B, 1)) > probs.cumsum(-1)).sum(-1).clip(0, agent.n_actions - 1)
        for i, e in enumerate(envs):
            if not alive[i]:
                continue
            if e.stage == e.n_drawers:
                bits = [(e._pattern >> j) & 1 for j in range(e.n_drawers)]
                kind = "visible" if bits[e.target] else ("other_seen" if any(bits) else "none_seen")
                c["wait_steps"] += 1
                c[f"wait_{kind}"] += 1
                movable = e.gap(e.target) >= e.catch_gap
                nudged = int(a[i]) >= OPEN0
                hit = nudged and int(a[i]) - OPEN0 == e.target
                if kind != "visible" and movable:
                    c["chances"] += 1
                    c["missed"] += int(not hit)
                if nudged:
                    c["nudges"] += 1
                    c[f"{kind}_{'target' if hit else 'wrong'}"] += 1
                    c["moved"] += int(e.gap(int(a[i]) - OPEN0) >= e.catch_gap)
            _, _, done = e.step(int(a[i]))
            alive[i] = alive[i] and not done
        keep = (agent.rng.random(B) >= agent.wipe_prob).astype(float) if agent.wipe_prob else np.ones(B)
        h = h_new * keep[:, None]
    c["success"] = float(np.mean([e.success() for e in envs]))
    c["episodes"] = B
    return c


def nudge_cost(frac: float, start: float, warmup: float) -> float:
    """Nudge cost during training: ``start`` at frac 0, rising linearly to MARK_COST at
    ``warmup``, then flat. ``warmup`` 0 means MARK_COST from the start (no schedule)."""
    if warmup <= 0:
        return MARK_COST
    return start + (MARK_COST - start) * min(1.0, frac / warmup)


def run(cfg: dict) -> dict:
    agent = GRUAgent(encode_size(N), DrawerRecall(n_drawers=N).n_actions, hidden=HIDDEN, lr=LR,
                     encode=encode_drawer_recall, wipe_prob=cfg["wipe"], seed=cfg["seed"])
    start, warmup = cfg.get("nudge_cost_start", MARK_COST), cfg.get("nudge_cost_warmup", 0.0)

    def schedule(frac: float, envs: list) -> None:
        for e in envs:
            e.remark_cost = nudge_cost(frac, start, warmup)

    agent.train(make_env(cfg, cfg["seed"]), cfg["episodes"], on_iter=schedule)
    s, n = cfg["seed"], cfg["eval_episodes"]
    parts = [probe(agent, make_env(cfg, 10_000 + 100 * s + b), EVAL_BATCH) for b in range(max(1, n // EVAL_BATCH))]
    out = {k: sum(p[k] for p in parts) for k in parts[0] if k != "success"}
    out["success"] = float(np.mean([p["success"] for p in parts]))
    return dict(cfg, probe=out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results/r2")
    ap.add_argument("--cell", default="0.05:0.3", help="wipe:vibration")
    ap.add_argument("--delay", type=int, default=16)
    ap.add_argument("--episodes", type=int, default=48000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=0, help="first seed; runs seeds start .. start + seeds - 1")
    ap.add_argument("--eval-episodes", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--nudge-cost-start", type=float, default=MARK_COST,
                    help="nudge cost at the start of training (evaluation always uses MARK_COST)")
    ap.add_argument("--nudge-cost-warmup", type=float, default=0.0,
                    help="fraction of training over which the nudge cost rises to MARK_COST; 0 = no schedule")
    ap.add_argument("--name", default="b7_gru_remark_probe")
    args = ap.parse_args()
    w, v = (float(t) for t in args.cell.split(":"))
    cfgs = [dict(arm="note_remark", notes=True, remark=True, wipe=w, vibration=v, D=args.delay,
                 seed=s, episodes=args.episodes, eval_episodes=args.eval_episodes,
                 nudge_cost_start=args.nudge_cost_start, nudge_cost_warmup=args.nudge_cost_warmup)
            for s in range(args.seed_start, args.seed_start + args.seeds)]
    with Pool(args.workers) as pool:
        runs = pool.map(run, cfgs)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = {"commit": commit, "N": N, "mark_cost": MARK_COST, "hidden": HIDDEN, "lr": LR,
            "env": "DrawerRecall(vibrate_shut=False, watch_delay=True, allow_remark=True)",
            "command": "python " + " ".join(sys.argv)}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    path = Path(args.out) / f"{args.name}.json"
    path.write_text(json.dumps({"meta": meta, "runs": runs}, indent=1))
    for r in runs:
        p = r["probe"]
        print(r["seed"], f"succ {p['success']:.3f}", {k: p[k] for k in p if k not in ("success", "episodes")})
    print("wrote", path)


if __name__ == "__main__":
    main()
