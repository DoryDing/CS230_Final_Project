# Comparison implementation worklog

## Implementation-only handoff

- Added isolated `comparison/` package, pilot JSON config and synthetic unit tests.
- Added semantic patch matching with color-sensitive comparison and three heads.
- Added cached feature extraction, safe split handling, train/val-only training,
  validation-calibrated held-out evaluation and saved heatmap review panels.
- Preserved the existing data pipeline, baselines and report.
- Ground-truth locations remain supervision only; normal localization is empty.
- Version control: isolated feature branch; no automatic push to GitHub.
- Static AST/JSON validation performed; no model downloads or experimental jobs.
- Unit tests are authored but intentionally not run, per user's instruction.

Known limits and later experiments are documented in comparison/README.md.

## CPU unit-test validation

- User authorized the six synthetic unit tests; all six passed on CPU.
- Added missing scikit-learn in a temporary virtual environment; global Python unchanged.
- Removed a scalar-conversion warning in a unit-test assertion using detach().item().
- No DINOv2 download, real dataset read, feature extraction, or formal training performed.
- Passing unit tests checks limited code behavior, not model accuracy or MPS/CUDA support.
