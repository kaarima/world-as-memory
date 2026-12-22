# Dev rules

- Python 3.10+, NumPy; MuJoCo for manipulation tasks; PyTorch only where needed.
- Algorithms (RL, policies, memory mechanisms) implemented from scratch; libraries only as baselines/validation.
- Everything in `tests/` runs on CPU in under a minute; `pytest` must pass before every commit.
- Long GPU experiments go in `notebooks/` with fixed seeds and logged configs.
- Results that support claims go in `docs/` with the exact command, seed and commit used.
- Small focused commits; tick `ROADMAP.md` each session (progress notes are kept outside the repo).
