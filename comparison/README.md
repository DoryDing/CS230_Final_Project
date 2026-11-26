# Comparison model (implementation only; experiments not yet run)

This module consumes the existing `make_pairs.py` manifest. The original baselines
and data pipeline are unchanged. No source images, feature caches, or experiment
outputs belong in Git. Commands below are instructions for a later, explicit run;
writing this implementation does not execute them.

## Model

1. Frozen `facebook/dinov2-base` patch features (768 numbers per patch).
2. Six normalized CIELAB statistics per patch (three means and three standard deviations).
3. Semantic cross-attention: B queries A. The same correspondence transports A's
   color statistics to B. Color change therefore need not prevent semantic matching.
4. A small comparison MLP and error, three-way type, and patch heatmap heads.

Ground-truth masks, class labels, region names, edit strength and filenames are
NEVER model inputs. Labels and mask targets are used only by losses and metrics.
Consistent examples learn an empty heatmap. Positive examples learn fractional
patch coverage; Dice is applied only to positives. The contrastive loss uses
trainable region embeddings with A aligned to B by attention. It never applies
B's coordinate mask directly to the unaligned A image.

Default: one 128-wide attention module, 4 heads, batch size 4, frozen encoder.
The default loss enables detection, localization and type; contrastive weight is
zero initially. These are unvalidated starting settings, not measured optima.

## Requirements and devices

Install the repository requirements first. No additional package is required.
PyTorch, Transformers and OpenCV are used for extraction; scikit-learn is also
needed for metrics. `auto` selects CUDA, then Apple MPS, then CPU. All entry
points accept `--device cpu`, `--device mps`, or `--device cuda`.

On an M3 Mac with 8 GB unified memory, prefer extraction on Colab T4, then copy
the complete cache and dataset to train the small comparison network locally.
Do not assume the full encoder or fine-tuning will fit alongside other apps.
No runtime or memory benchmarks have been run. Inspect the actual cache size
before copying: patch caches are much larger than baseline pooled features.
Batch 1 or 2 is an alternative to the default 4 if memory is constrained.

## Later execution (run from repository root)

Use paths appropriate to your machine or Colab Drive shortcut. They are not
Dory's hard-coded Drive path. The dataset directory must contain `manifest.csv`,
`frames/`, and `masks/`. Choose new directories for each run/evaluation.

```bash
# Feature extraction: downloads encoder weights on the first explicit run.
python -m comparison.extract_features --data /path/to/data --cache /path/to/patch_cache --device cuda

# Training: no encoder downloads; uses the patch cache and train/val splits only.
python -m comparison.train --data /path/to/data --cache /path/to/patch_cache --out /path/to/runs/pilot_seed42 --device mps

# Test: uses detection/map thresholds from the checkpoint's validation split.
python -m comparison.evaluate --data /path/to/data --cache /path/to/patch_cache --checkpoint /path/to/runs/pilot_seed42/best.pt --out /path/to/evaluation/pilot_seed42 --device mps

# Visual review: inference is not run; reads saved predictions and maps.
python -m comparison.visualize --data /path/to/data --results /path/to/evaluation/pilot_seed42 --out /path/to/panels/pilot_seed42

# Synthetic unit tests, not experiment runs; execute only when ready.
python -m unittest discover -s tests -p test_comparison.py
```

## Outputs and reproducibility

- Cache metadata records feature settings, resolved Hugging Face encoder commit,
  manifest hash, and per-image content hashes. Stale caches are rejected.
  For strict reproducibility replace config `features.revision=main` with the
  resolved commit before a fresh extraction; this deliberately needs a new cache.
- Training writes `config.json`, `history.jsonl`, `best.pt`, and `last.pt`.
  Checkpoints contain model weights, validation thresholds and source hashes.
  `last.pt` is saved for inspection; optimizer/RNG resume is not implemented.
- Evaluation writes `metrics.json`, `predictions.json`, `provenance.json`, and
  per-example maps. Existing output directories are rejected to protect results.
- Primary detection metric: validation-selected F1 on held-out test videos.
  Also report precision, recall, AUROC, type macro-F1 on true errors, joint
  detection/type recall, positive-only grid IoU, end-to-end positive grid IoU
  (missed detections score zero), and false heatmap activity on normal samples.
- Grid IoU marks every patch with any positive mask coverage as a target patch.
  It is a coarse grid metric, not full-resolution segmentation accuracy.
- Visualization places wrong detections first rather than displaying successes only.
- Test data is never read by the training loop. The current pilot has only four
  test videos and paired normal/error siblings; scores are exploratory, not proof
  of cross-shot or natural-error generalization.

## Staged experiments

Copy the JSON config per experiment, keeping cache feature settings unchanged.
Pass the copy with `--config`. Do not tune on test results.

1. Detection-only debug: set loss `type=0, mask=0, contrast=0`; use a tiny,
   manually prepared train subset only after establishing a separate cache.
2. Detection + localization, then type: turn the respective weights on.
3. Full contrastive experiment: set `contrast=0.1` and compare against zero.
4. Color ablation: set model `use_color=false`.
5. Matching ablations: `matching=same_position` (identical grids required),
   `matching=global` (A average broadcast to B), versus `cross`.
6. Repeat promising settings with seeds 42, 43 and 44.

Compare against B0/B1/B2 using identical splits. R1/R2 use oracle masks and are
diagnostic references, not fair detection baselines or theoretical upper bounds.
A new whole-frame DINO+color classifier baseline, fine-tuning the encoder,
full-resolution localization, dynamic augmentation, natural-error dataset adapters,
and automatic repair are intentionally not implemented in this first version.

## Status

Static syntax/config checks and all six synthetic CPU unit tests have passed.
Pretrained feature extraction, training, real-data evaluation, and MPS/CUDA
feasibility have NOT been run. No model performance is claimed.

The CPU test used a temporary environment at `/private/tmp/cs230-comparison-unit-venv`
with existing system PyTorch and an isolated scikit-learn installation. This
temporary path is not a portable project dependency or an experiment output.
