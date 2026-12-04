# Experiment results

Small result files (metrics, predictions, training histories, summaries) copied from the shared Drive folder
`230_final_project/comparison_runs/`. Trained checkpoints (`best.pt`), feature caches and heatmap images are
not in git; they stay on Drive.

| Folder | What it is | Report |
|---|---|---|
| `cv5_v2_20261127/` | **Data v2** (1,736 examples, 158 videos), 5-fold CV by video, seed 42. Variants `main` (checkpoint by val F1), `main_auc` (checkpoint by val AUROC, final config) and `global_match`, plus baselines B3, B3c and B4. | Main results table, per-edit and per-area breakdown, error analysis |
| `cv5_20261127/` | Data v1 (pilot data, recolor edits only), 5-fold CV by video, with baselines and oracle references. | Earlier results / milestone follow-up |
| `sweep_20261127/` | Data v1, fixed split: seeds 42–44 for `main`, and single-seed ablations (`no_color`, `global_match`, `same_position`, `detect_only`, `contrast0.1`). | Development ablations |
| `pilot5_20261126T052846Z/` | First end-to-end pilot run on the fixed v1 split. | Not reported |

Key files in a CV folder:
- `cv_summary.md` / `cv_summary.json`: mean ± std over folds for each method.
- `breakdown*.md` / `breakdown*.json`: test AUROC by edit type and edit area.
- `folds.json`: which videos are in each fold's train / val / test split.
- `fold{k}/cache_baselines/cache_baselines.json`: baseline results for fold k.
- `fold{k}/runs/<variant>/seed42/eval_test/metrics.json` and `predictions.json`: test metrics and per-example scores, predicted types and heatmap file names.
- `fold{k}/runs/<variant>/seed42/train/history.jsonl`: per-epoch training and validation metrics.

Notes:
- In `fold{k}/runs/summary.json` of `cv5_v2_20261127`, `best_epoch` for `main_auc` was re-derived by val F1 and differs from the
  saved checkpoint in 2 of 15 runs (fold 1: 13 vs 10, fold 2: 36 vs 32). Test metrics come from the checkpoint and are correct;
  `experiments/sweep.py` now reads the epoch from `best.pt`.
- The final 3-seed and ablation runs on data v2 (`cv5_final_20261201`) were not saved: the Colab runtime ended before the copy
  to Drive. Only their aggregate numbers remain, as quoted in the report.
- `experiments/report_checks.py` recomputes the swap-label, global-color and per-fold numbers in the report from these files
  and `data_v2/` on Drive.
