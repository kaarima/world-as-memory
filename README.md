# World as Memory

**Can a robot learn to remember by changing the world instead of storing the past in its head?**

Humans constantly offload memory onto their surroundings: pushing finished items aside, leaving a drawer half open, flipping a cup upside down. Robot manipulation policies, by contrast, carry all history internally (recurrent states, long observation windows, memory banks). This project studies policies that **deliberately write physical "notes" into the scene** and read them back later, so that a near-memoryless controller can solve non-Markovian tasks.

## Research questions
1. When is external (world) memory cheaper or more robust than internal memory?
2. Can a manipulation policy *learn* to create useful physical traces when internal memory is costly or limited?
3. How do such traces behave under distribution shift, interruptions and long horizons, compared with recurrent / transformer / gated-memory policies?

## Approach
- Memory-dependent manipulation tasks (MuJoCo) where the scene can be used as a note
- Baselines: memoryless, recurrent, long-history transformer, gated memory
- Method: policies trained with a cost on internal memory capacity, so that leaving traces in the world pays off; RL and imitation learning, implemented from scratch
- Theory: information-theoretic conditions under which external memory dominates

## Layout
- `src/wam/envs/` – tasks (toy grid tasks first, then MuJoCo manipulation)
- `src/wam/agents/` – policies and training code (tabular finite-state controller)
- `experiments/` – scripts that produce the results in `docs/`
- `docs/` – related work, novelty notes, experiment reports
- `notebooks/` – GPU training notebooks for Kaggle/Colab (planned)

See [ROADMAP.md](ROADMAP.md) and [PROGRESS.md](PROGRESS.md).
