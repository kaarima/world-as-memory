# Figure list for the workshop draft

A plan for which figures and tables go in a 4-page workshop paper, and which go in the appendix. All of them come from existing result files; the script for each is listed so it can be rebuilt. The text of the paper is written separately.

## Main paper

| # | what | shows | file | script |
|---|---|---|---|---|
| Fig. 1 | the three MuJoCo tasks, each with its note (A: object placed rotated, B: drawer left ajar, C: tokens moved) | what a physical note is, before any numbers | not made yet | to do: renders from the envs |
| Table 1 | headline table, one memory-loss setting per task: memory only, best possible memory, note only, note + memory, notes cleared | notes keep success where internal memory fails, and clearing the notes removes the gain | `docs/paper_tables.md` | `experiments/paper_tables.py` |
| Fig. 2 | Task B map at D = 16: which store wins as memory wipes and note decay change, with the learned gain from notes at four GRU cells | the answer to "when is writing on the world better than remembering", and that learned agents follow it | `docs/figures/r2_task_b_paper_panel.png` | `experiments/r2_task_b_paper_panel.py` |
| Fig. 3 | re-mark (two-way repair): hand-built lines and all 17 nudging-GRU agents; success against missed repair chances | using both stores beats either one, and the learned agents' remaining gap is repair they miss | `docs/figures/r2_task_b_remark.png` | `experiments/r2_remark_report.py` |

Stated as a limit next to Table 1 (not a figure): a persistent internal register that survives wipes beats the note in every Task B cell tried (`docs/r2_task_b_crossover.md`, "Persistent-register control").

## Appendix

| what | file | script |
|---|---|---|
| R1 grid task: notes vs internal memory, and the note-cost crossover | `docs/figures/r1_notes_vs_internal_memory.png`, `docs/figures/r1_note_cost_crossover.png` | `experiments/r1_plots.py` |
| R1: priced GRU state (information cost) and the hand-built reference | `docs/figures/r1_info_cost_stable.png`, `docs/figures/r1_reference.png` | `experiments/r1_plot_info_cost.py`, `experiments/r1_plot_reference.py` |
| Task B: full map at D = 4, 16, 64, with what refresh adds | `docs/figures/r2_task_b_crossover.png` | `experiments/r2_task_b_crossover_report.py` |
| Task B: GRU agents at the four map cells against the hand-built lines | `docs/figures/r2_task_b_crossover_gru.png` | `experiments/r2_task_b_crossover_report.py` |
| Task B: delay sweep (tabular) and GRU on Task B | `docs/figures/r2_task_b_delay.png`, `docs/figures/r2_task_b_gru.png` | `experiments/r2_task_b_report.py`, `experiments/r2_gru_task_b_report.py` |
| Task C: scaling in K and read noise against the theory ceilings | `docs/figures/r2_task_c_scaling.png`, `docs/figures/r2_task_c_read.png` | `experiments/r2_task_c_report.py` |

## Left out

R1 bit-cost, GRU-capacity, ablation and unstable info-cost figures: they back findings already covered by the appendix figures above, or show a training failure that was fixed later (`docs/r1_first_result.md`).

## Still missing

- Fig. 1 (task renders).
- A Task C panel in the same style as Fig. 2, if space allows.
