"""E12: hand-built cheapest memory as a reference line for E10 (no notes).

Usage:
    python experiments/r1_reference.py --out docs/results/r1 [--episodes 20000]

Same task as E10 (length 6, 3 items, 40 steps, interruptions 0.1, no notes). For each
price per nat, the best of
  * the frontier policy priced at the ideal (H(f_t) summed over carried steps),
  * the frontier policy through the GRU's noisy channel, best noise scale for that price,
  * calling DONE at once (no memory, return -3),
picked by return minus price x nats. Compared with E10's GRUs, priced the same way
(return minus price x mean KL per carried step x carried steps).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from wam.agents.reference import run_frontier
from wam.envs.visit_once import VisitOnce

PRICES = [0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
NOISE = np.geomspace(0.005, 1.0, 41)
FLOOR = -3.0  # DONE at once: every item missed, no memory


def best(options: list[tuple[str, float, float]], price: float) -> dict:
    """options: (name, return, nats per episode); pick the best priced objective."""
    name, ret, nats = max(options, key=lambda o: o[1] - price * o[2])
    return {"policy": name, "return": ret, "nats": nats, "objective": ret - price * nats}


def gru_points(path: Path) -> list[dict]:
    """E10 runs with their priced objective (approximate: mean KL x mean carried steps)."""
    if not path.exists():
        return []
    out = []
    for r in json.loads(path.read_text())["runs"]:
        e = r["eval"]
        nats = e["mem_bits"] * np.log(2) * max(e["steps"] - 1, 0)
        out.append({"marks": r["marks"], "mark_cost": r["mark_cost"], "price": r["info_cost"],
                    "seed": r["seed"], "return": e["return"], "nats": nats,
                    "objective": e["return"] - r["info_cost"] * nats})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results/r1")
    ap.add_argument("--episodes", type=int, default=20000)
    args = ap.parse_args()
    env = VisitOnce(length=6, n_items=3, max_steps=40, allow_marks=False, interrupt_prob=0.1,
                    seed=10_000)
    ideal = run_frontier(env, args.episodes)
    channel = [dict(run_frontier(env, args.episodes, noise_scale=float(s), seed=1), noise_scale=float(s))
               for s in NOISE]
    rows = []
    for price in PRICES:
        opts_ideal = [("frontier", ideal["return"], ideal["discrete_nats"]), ("done", FLOOR, 0.0)]
        opts_chan = [(f"frontier s={c['noise_scale']:.3g}", c["return"], c["channel_nats"])
                     for c in channel] + [("done", FLOOR, 0.0)]
        rows.append({"price": price, "ideal": best(opts_ideal, price),
                     "channel": best(opts_chan, price)})
    out = Path(args.out)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    meta = {"commit": commit, "command": f"python experiments/r1_reference.py --out {args.out} "
                                         f"--episodes {args.episodes}",
            "env": "length 6, 3 items, 40 steps, interruptions 0.1, no notes, eval seed 10000"}
    data = {"meta": meta, "ideal": ideal, "channel": channel, "rows": rows,
            "e10": gru_points(out / "e10_info_cost_stable.json")}
    (out / "e12_reference.json").write_text(json.dumps(data, indent=1))
    print(f"ideal frontier: return {ideal['return']:.2f}, {ideal['discrete_nats']:.2f} nats/episode, "
          f"{ideal['discrete_nats'] / np.log(2) / ideal['carried_steps']:.2f} bits per carried step")
    print("| price / nat | ideal: return | ideal: objective | channel: policy | channel: return "
          "| channel: objective |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        i, c = r["ideal"], r["channel"]
        print(f"| {r['price']:g} | {i['return']:.2f} | {i['objective']:.2f} | {c['policy']} "
              f"| {c['return']:.2f} | {c['objective']:.2f} |")


if __name__ == "__main__":
    main()
