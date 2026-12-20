"""R2 Task C (MuJoCo): count to K with a tally of tokens, or in internal memory.

Same tabular agents as R1 and Task A (k-bit finite-state controller,
Sarsa(lambda)) on ``CountToK``. Two grids:

- ``scaling``: K in {2, 3, 5, 7}; no notes with k in {0, 1, 2, 3} bits, notes
  with k in {0, 2}; internal-memory wipes 0 or 0.05 per step; note cost 0.02.
  An internal counter needs ceil(log2(K + 1)) bits.
- ``cost``: note-cost crossover. K in {3, 7} with just enough bits for an
  internal counter, notes allowed, note cost 0.02 / 0.05 / 0.15 / 0.3, wipes 0
  or 0.05.
- ``read``: readability sweep. K in {3, 7}, tally read noise (``obs_noise``)
  0.01 / 0.015 / 0.02 m (the other grids use 0.005; the threshold is 0.025 m
  from both lines), wipes 0 or 0.05; tally with 0 or 2 bits, and the counter
  (no notes, just enough bits).

Learner protocol. Every run uses optimistic initial values (``q_init=1.5``)
and lambda 0.9. Two exploration schedules are trained for every cell and seed:
epsilon from 0.3 or from 0.1 down to 0.01. The schedule with the higher mean
return over the last 2000 training episodes (training data only) is reported
for that cell; both are kept in the JSON. Reason: in pilots the tally needs
little exploration (a single plain PRESS in an episode corrupts the count) and
the internal counter needs more, so one fixed schedule would favour one side.

Probe: every token is put back on the "to do" line after step K // 2 + 1.

Usage:
    python experiments/r2_task_c.py --out docs/results/r2 [--episodes 20000] [--seeds 3] [--grid scaling|cost|read]
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import subprocess
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from wam.agents import FSCAgent
from wam.envs.mj_count_to_k import N_ACTIONS, CountToK

EPS_STARTS = (0.3, 0.1)
Q_INIT = 1.5
LAM = 0.9
OBS_NOISE = 0.005  # env default; the scaling and cost grids use it


def bits_needed(k_target: int) -> int:
    return math.ceil(math.log2(k_target + 1))


def clear_step(k_target: int) -> int:
    return k_target // 2 + 1


def make_env(cfg: dict, seed: int, **extra) -> CountToK:
    return CountToK(k_target=cfg["K"], allow_notes=cfg["notes"], mark_cost=cfg["mark_cost"],
                    obs_noise=cfg.get("obs_noise", OBS_NOISE), seed=seed, **extra)


def run(cfg: dict) -> dict:
    env = make_env(cfg, cfg["seed"])
    agent = FSCAgent(env.n_obs, N_ACTIONS, memory_bits=cfg["k"], wipe_prob=cfg["wipe"],
                     lam=LAM, q_init=Q_INIT, seed=cfg["seed"])
    curve = agent.train(env, cfg["episodes"], eps_start=cfg["eps_start"])
    out = dict(cfg)
    out["final_train_return"] = float(np.mean(curve[-2000:]))
    out["eval"] = agent.evaluate(make_env(cfg, 10_000 + cfg["seed"]), cfg["eval_episodes"])
    out["eval_cleared"] = agent.evaluate(
        make_env(cfg, 20_000 + cfg["seed"], clear_notes_at=clear_step(cfg["K"])), cfg["eval_episodes"]
    )
    return out


def reference(k_target: int, k: int, notes: bool, wipe: float, mark_cost: float) -> dict:
    """Best return of two hand-built policies that the agent could represent.

    Tally (needs notes, no memory): note on every press, DONE at K tokens;
    return 1 - K * mark_cost, immune to wipes. Counter (needs k >= bits_needed):
    count in memory; a wipe after any of the K presses restarts the count and
    the episode fails, so success (1 - wipe) ** K and return 2 * success - 1.
    The best of the two (or -1 if neither fits) is an upper reference, not a
    proven optimum (mixtures of notes and memory are not counted).
    """
    options = {}
    if notes:
        options["tally"] = 1.0 - k_target * mark_cost
    if k >= bits_needed(k_target):
        options["counter"] = 2 * (1 - wipe) ** k_target - 1
    if not options:
        return {"policy": "none", "return": -1.0}
    best = max(options, key=options.get)
    return {"policy": best, "return": options[best]}


def grid_scaling(episodes: int, seeds: int, eval_episodes: int) -> list[dict]:
    cells = []
    for K, wipe in itertools.product([2, 3, 5, 7], [0.0, 0.05]):
        cells += [(K, False, k, wipe, 0.02) for k in (0, 1, 2, 3)]
        cells += [(K, True, k, wipe, 0.02) for k in (0, 2)]
    return _expand(cells, episodes, seeds, eval_episodes, "scaling")


def grid_cost(episodes: int, seeds: int, eval_episodes: int) -> list[dict]:
    cells = [(K, True, bits_needed(K), wipe, c)
             for K, wipe, c in itertools.product([3, 7], [0.0, 0.05], [0.02, 0.05, 0.15, 0.3])]
    return _expand(cells, episodes, seeds, eval_episodes, "cost")


def grid_read(episodes: int, seeds: int, eval_episodes: int) -> list[dict]:
    """Readability sweep: the same agents with a noisier tally read.

    obs_noise 0.005 is the scaling grid (same cells), so only the noisier
    levels are run here. Without notes the tokens never move, so the noise only
    makes phantom reads that carry no information.
    """
    cells = []
    for K, wipe, sigma in itertools.product([3, 7], [0.0, 0.05], [0.01, 0.015, 0.02]):
        cells += [(K, True, 0, wipe, 0.02, sigma), (K, True, 2, wipe, 0.02, sigma),
                  (K, False, bits_needed(K), wipe, 0.02, sigma)]
    return _expand(cells, episodes, seeds, eval_episodes, "read")


def _expand(cells, episodes, seeds, eval_episodes, grid) -> list[dict]:
    cells = [c if len(c) == 6 else (*c, OBS_NOISE) for c in cells]
    return [dict(grid=grid, K=K, notes=n, k=k, wipe=w, mark_cost=c, obs_noise=sig, seed=s,
                 eps_start=e, episodes=episodes, eval_episodes=eval_episodes,
                 reference=reference(K, k, n, w, c))
            for (K, n, k, w, c, sig) in cells for s in range(seeds) for e in EPS_STARTS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results/r2")
    ap.add_argument("--episodes", type=int, default=20000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--eval-episodes", type=int, default=300)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--grid", choices=["scaling", "cost", "read"], default="scaling")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    make = {"scaling": grid_scaling, "cost": grid_cost, "read": grid_read}[args.grid]
    with Pool(args.workers) as pool:
        results = pool.map(run, make(args.episodes, args.seeds, args.eval_episodes), chunksize=1)
    meta = {"commit": commit, "q_init": Q_INIT, "lam": LAM, "eps_starts": EPS_STARTS,
            "clear_step": "K // 2 + 1", "max_steps": "2K + 4",
            "command": f"python experiments/r2_task_c.py --out {args.out} --episodes {args.episodes} "
                       f"--seeds {args.seeds} --eval-episodes {args.eval_episodes} --grid {args.grid}"}
    name = f"c1_{args.grid}"
    (out / f"{name}.json").write_text(json.dumps({"meta": meta, "runs": results}, indent=1))
    print(f"{name}: {len(results)} runs")


if __name__ == "__main__":
    main()
