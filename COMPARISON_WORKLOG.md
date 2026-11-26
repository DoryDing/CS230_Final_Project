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
