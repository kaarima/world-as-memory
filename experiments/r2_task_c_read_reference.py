"""Hand-built references for the Task C readability sweep.

Runs the three hand-built policies of ``wam.agents.count_reference`` (tally,
counter, redundant) in ``CountToK`` for every K, read noise and wipe level of
the ``read`` grid (plus the default noise 0.005), and stores the closed forms
next to them.

Usage:
    python experiments/r2_task_c_read_reference.py --out docs/results/r2 [--episodes 5000]
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
from multiprocessing import Pool
from pathlib import Path

from wam.agents.count_reference import counter_success, misread_probs, run_policy, tally_success
from wam.envs.mj_count_to_k import CountToK

MARK_COST = 0.02
POLICIES = {"tally": True, "redundant": True, "counter": False}  # policy -> notes allowed


def run(cell: tuple) -> dict:
    K, sigma, wipe, policy, episodes, seed = cell
    env = CountToK(k_target=K, allow_notes=POLICIES[policy], mark_cost=MARK_COST,
                   obs_noise=sigma, seed=seed)
    out = run_policy(env, policy, episodes, wipe=wipe, seed=seed)
    p_up, p_down = misread_probs(env)
    closed = {"tally": tally_success(K, p_up, p_down), "counter": counter_success(K, wipe)}
    return dict(K=K, obs_noise=sigma, wipe=wipe, policy=policy, episodes=episodes, seed=seed,
                p_up=p_up, p_down=p_down, closed_form_success=closed.get(policy), **out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results/r2")
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cells = [(K, s, w, p, args.episodes, args.seed)
             for K, s, w, p in itertools.product([3, 7], [0.005, 0.01, 0.015, 0.02], [0.0, 0.05], POLICIES)]
    with Pool() as pool:
        rows = pool.map(run, cells, chunksize=1)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    meta = {"commit": commit, "mark_cost": MARK_COST,
            "command": f"python experiments/r2_task_c_read_reference.py --out {args.out} "
                       f"--episodes {args.episodes} --seed {args.seed}"}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "c1_read_reference.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
    for r in rows:
        cf = "" if r["closed_form_success"] is None else f" (closed form {r['closed_form_success']:.3f})"
        print(f"K={r['K']} sigma={r['obs_noise']} wipe={r['wipe']} {r['policy']:9s} "
              f"success {r['success']:.3f}{cf} return {r['return']:.3f}")


if __name__ == "__main__":
    main()
