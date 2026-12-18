"""Summarize R1/R2 JSON results into markdown tables (mean ± std over seeds).

Usage: python experiments/r1_report.py docs/results/r1   (or docs/results/r2)
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

KEYS = ["marks", "notes", "kind", "combined_note", "n_items", "k", "hidden", "interrupt", "mark_cost",
        "bit_cost", "wipe", "info_cost", "time_cost"]
DEFAULTS = {"combined_note": True, "n_items": 3, "hidden": None, "k": None, "mark_cost": 0.02,
            "bit_cost": 0.0, "info_cost": None, "time_cost": None}


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def summarize(runs: list[dict], fields: list[str]) -> list[tuple[dict, dict]]:
    groups = defaultdict(list)
    for r in runs:
        groups[tuple(r.get(k, DEFAULTS.get(k)) for k in KEYS)].append(r)
    rows = []
    for key, rs in groups.items():
        stats = {}
        for f in fields:
            src, name = f.split(".")
            vals = np.array([r[src][name] for r in rs])
            stats[f] = (vals.mean(), vals.std(), len(vals))
        rows.append((dict(zip(KEYS, key)), stats))
    return rows


def table(rows, show: list[str], fields: list[str]) -> str:
    head = "| " + " | ".join(show + fields) + " |"
    sep = "|" + "---|" * (len(show) + len(fields))
    lines = [head, sep]
    for cfg, st in rows:
        cells = [str(cfg[s]) for s in show]
        cells += [f"{m:.2f} ± {s:.2f}" for m, s, _ in (st[f] for f in fields)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    d = Path(sys.argv[1])
    f = ["eval.success", "eval.return", "eval.marks", "eval.recollect",
         "eval_scrambled.return", "eval_scrambled.recollect"]
    f7 = ["eval.success", "eval.return", "eval.marks", "eval.bits_held", "eval.recollect",
          "eval_scrambled.return"]
    f11 = ["eval.return", "eval.marks", "eval.marks_item", "eval.marks_repeat", "eval.marks_empty",
           "eval.mem_bits", "eval_no_breadcrumbs.return"]
    fa = ["eval.success", "eval.return", "eval.marks", "eval.recollect",
          "eval_cleared.return", "eval_cleared.recollect"]
    f9 = ["eval.success", "eval.return", "eval.marks", "eval.mem_bits", "eval.recollect",
          "eval_scrambled.return"]
    for name, show, *fields in [("e1_memory_vs_marks", ["interrupt", "marks", "k"]),
                       ("e2_mark_cost", ["k", "mark_cost"]),
                       ("e3_memory_wipe", ["marks", "wipe"]),
                       ("e4_separate_note", ["interrupt", "combined_note", "k"]),
                       ("e5_scaling", ["n_items", "marks", "k"]),
                       ("e6_gru", ["interrupt", "wipe", "marks", "hidden"]),
                       ("e8_gru_scaling", ["n_items", "marks", "hidden"]),
                       ("e7_bit_cost", ["interrupt", "mark_cost", "bit_cost"], f7),
                       ("e9_info_cost", ["marks", "mark_cost", "info_cost"], f9),
                       ("e9w_info_warmup", ["marks", "info_cost"], f9),
                       ("e10_info_cost_stable", ["marks", "mark_cost", "info_cost"], f9),
                       ("e11_note_content", ["mark_cost", "info_cost"], f11),
                       ("e13_long_priced_memory", ["marks", "info_cost"], f9),
                       ("a1_fsc", ["kind", "interrupt", "notes", "k"], fa),
                       ("a2_gru", ["interrupt", "wipe", "notes", "hidden"], fa),
                       ("a3_fsc_gripper", ["kind", "time_cost", "interrupt", "notes", "k"], fa)]:
        ff = fields[0] if fields else f
        if not (d / f"{name}.json").exists():
            continue
        data = load(d / f"{name}.json")
        print(f"### {name}\n\n`{data['meta']['command']}` at commit {data['meta']['commit']}\n")
        rows = sorted(summarize(data["runs"], ff), key=lambda r: tuple(r[0][s] for s in show))
        print(table(rows, show, ff) + "\n")


if __name__ == "__main__":
    main()
