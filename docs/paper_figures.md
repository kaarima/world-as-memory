# Figure list for the workshop draft

A plan for which figures and tables go in a 4-page workshop paper, and which go in the appendix. All of them come from existing result files; the script for each is listed so it can be rebuilt. The text of the paper is written separately.

## Main paper

| # | what | shows | file | script |
|---|---|---|---|---|
| Fig. 1 | the three MuJoCo tasks, each with its note (A: box put back turned 45°, B: drawer left 3 cm ajar, C: tokens slid to a "done" line) | what a physical note is, before any numbers | `docs/figures/paper_fig1_tasks.png` | `experiments/paper_fig1_tasks.py` |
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

## How Fig. 1 is made

Top-down views drawn with matplotlib from the MuJoCo state of one real episode per task (seed 3), run with the scripted expert's actions up to a moment where notes are on the scene: Task A at the headline setting (6 slots, 3 boxes, two processed), Task B with 4 drawers at D = 16 at the start of the delay, Task C with K = 7 after 4 repetitions. Poses and sizes come from the simulator, not hand-placed shapes; `tests/test_paper_fig1.py` checks that each state shows exactly the notes the figure labels. Each panel has its own scale (the tokens in C are 2 cm, the drawers in B 12 cm wide). No OpenGL is needed, so it rebuilds on any machine; a shaded MuJoCo render could replace it where a GL backend is available.

Command: `python experiments/paper_fig1_tasks.py docs/figures` (MuJoCo 3.x, matplotlib).

## No Task C panel in the main paper

Decided 2027-01-02. A Fig. 2-style panel for Task C would have nothing to cross: in the scaling grid (`docs/results/r2/c1_scaling.json`, tabular agents, 3 seeds, best setting per cell) the tally is never worse than the best no-note agent. Success, best no-note / best tally:

| K | wipes 0 | wipes 0.05 |
|---|---|---|
| 2 | 1.00 / 1.00 | 0.91 / 1.00 |
| 3 | 1.00 / 1.00 | 0.86 / 1.00 |
| 5 | 1.00 / 1.00 | 0.76 / 0.94 |
| 7 | 0.83 / 1.00 | 0.00 / 0.92 |

Task C has no note-decay axis (only read noise, which is in the appendix), so there is no region where memory wins. Its strongest row (K = 7, wipes 0.05) is already in Table 1. The scaling and readability figures stay in the appendix.

## Still missing

Nothing for the main paper; all four items above have files and scripts.
