# Spot the Goof: Localized Detection of Continuity Errors in AI Short Dramas
CS230 final project, Dory Ding and Haoran Gao.

Given two frames of the same character, the model says whether a continuity error happened
(clothing / hair / accessory changed), what type it is, and where it is (patch heatmap).
Frozen DINOv2-B patch features → cross-attention comparison module → error, type and heatmap heads.

## Layout
| Path | What it does |
|---|---|
| `data_pipeline/download_pixabay.py` | Downloads openly licensed people clips from Pixabay (`$PIXABAY_KEY`), appends `sources.csv`. |
| `data_pipeline/make_pairs.py` | Shots → frame pairs within a shot → Grounding DINO + SAM masks → synthetic errors (`--edits recolor=..,swap=..,inpaint=..`) with matched null-edit negatives → `manifest.csv`. Supports `--shard/--num_shards`. |
| `data_pipeline/merge_shards.py` | Merges shard outputs and assigns 80/10/10 splits by video. |
| `comparison/` | The model: feature extraction/cache (`extract_features.py`), model (`model.py`), losses, training, evaluation, heatmap panels. See `comparison/README.md`. |
| `baselines/run_baselines.py` | B0–B2 and oracle references R1/R2 (needs DINOv2 CLS features). |
| `experiments/cache_baselines.py` | B3, B3c, B4 from the feature cache. |
| `experiments/sweep.py` | Multi-seed runs and ablations (resumable). |
| `experiments/make_folds.py`, `experiments/cv.py` | 5-fold cross-validation by video, reusing the feature cache. |
| `experiments/breakdown.py` | Test AUROC by edit type and region size, model vs baselines. |
| `configs/` | `comparison_pilot.json` (defaults); `comparison_final.json` = same with checkpoint selection by val AUROC. |
| `experiments/report_checks.py` | Error-analysis numbers in the report (swap labels, global color shift, per-fold AUROC, checkpoint epochs). |
| `results/` | Metrics, predictions and summaries of every experiment (no checkpoints). See `results/README.md`. |
| `notebooks/` | The Colab notebooks that ran the experiments. |
| `tests/test_comparison.py` | Unit tests for the model, padding, losses and metrics. |
| `milestone/` | Milestone LaTeX source. |

## Data
Videos and generated data are not in git (shared Google Drive folder `230_final_project/`):
`videos/` (262 clips + `sources.csv`), `data/` (pilot v1, 912 pairs), `data_v2/` (1,736 pairs, 158 videos),
`comparison_runs/` (all experiment outputs).

## Reproduce (Colab, one GPU)
```bash
pip install -r requirements.txt diffusers
# 1. data (≈1 min/video/shard on an L4; run 3 shards in parallel)
python data_pipeline/download_pixabay.py --out videos --n 220
for i in 0 1 2; do python data_pipeline/make_pairs.py --videos videos --out v2/shard$i \
  --pairs_per_video 8 --edits recolor=0.3,swap=0.3,inpaint=0.4 --shard $i --num_shards 3 & done; wait
python data_pipeline/merge_shards.py --shards v2/shard0 v2/shard1 v2/shard2 --out data_v2
# 2. frozen DINOv2 features (once)
python -m comparison.extract_features --data data_v2 --cache cache_v2 --device cuda
# 3. 5-fold CV by video: model variants + baselines, then breakdown
python -m experiments.make_folds --data data_v2 --cache cache_v2 --out folds --k 5 --val-videos 10
python -m experiments.cv --folds folds --variants main,global_match --seeds 42,43,44 --config configs/comparison_final.json
python -m experiments.breakdown --folds folds --variant main
```
Unit tests: `python -m unittest discover -s tests -p test_comparison.py`.
