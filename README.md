# world as memory

**can a robot remember stuff by moving things around instead of keeping it in its head?**

people do this all the time. you push the done stuff to the side, leave a drawer open, flip a cup upside down.
that's a note. you wrote it with the world.

robots don't. they keep everything inside (RNNs, long history, memory banks). so here i'm trying to get robots
to leave themselves **physical sticky notes** in the scene and read them later. if it works, a robot with almost
no memory can still do tasks that need memory. if it doesn't, well, it was a cute idea.

## what i want to know

1. when is writing on the world cheaper or more robust than remembering?
2. can a robot *learn* to leave useful notes if remembering costs it something?
3. what happens to those notes when things get messy (interruptions, long tasks, weird scenes), compared to normal memory policies?

## the plan

- tasks that need memory, where the scene can be used as a note (MuJoCo)
- baselines: no memory, RNN, long-history transformer, gated memory
- my thing: make internal memory expensive so leaving notes pays off. RL and imitation learning, written from scratch
- some theory on when outside memory wins

## where stuff is

- `src/wam/envs/`: tasks (tiny grid ones first, MuJoCo later)
- `src/wam/agents/`: policies and training (a tabular finite-state controller for now)
- `experiments/`: scripts that make the results in `docs/`
- `docs/`: related work, notes, experiment reports
- `notebooks/`: GPU notebooks for Kaggle/Colab (one day)

roadmap's in [ROADMAP.md](ROADMAP.md), progress in [PROGRESS.md](PROGRESS.md).
