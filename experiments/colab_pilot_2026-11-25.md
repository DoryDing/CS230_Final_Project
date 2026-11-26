# First free Colab comparison-model pilot

Run ID: `pilot5_20261126T052846Z` (created November 25, 2026, Pacific time).

Executed notebook: https://colab.research.google.com/drive/1bW1yFmFvmBiFw0fbR_wfNZUqrL1MmSza

Shared Drive folder: https://drive.google.com/drive/folders/1cFeRautpLjdYn18oaM7DIOFqGahTz04M

## Configuration and execution

- Free Colab Tesla T4; runtime released after outputs were saved and verified.
- Code: `7d9ed5c` on `feat/continuity-comparison-model`.
- Original manifest: 694 train, 120 validation, 98 test examples.
- Frozen `facebook/dinov2-base` patch features plus patch color statistics; cross-attention comparison network.
- Pilot overrides: 5 epochs, batch size 2; seed 42, learning rate 0.0001, weight decay 0.01. Contrastive loss weight 0.
- All 6 synthetic unit tests passed in Colab. All 1,368 unique frames were processed.
- Checkpoint and detection/map thresholds chosen using validation only. Best checkpoint: epoch 2.
- Initial extraction stopped because the installed Transformers did not populate the private config commit field. Commit `7d9ed5c` resolves the SHA using the public Hugging Face Hub API and loads that exact revision. Retried successfully; resolved encoder SHA is in archived feature metadata.

## Held-out results

Values below are rounded from the saved evaluation outputs, as observed in the completed notebook.

| Split | Examples | Videos | F1 | AUROC | Precision | Recall | Positive grid IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 120 | 3 | 0.8929 | 0.8686 | 0.9615 | 0.8333 | 0.2129 |
| Test | 98 | 2 | 0.7253 | 0.8388 | 0.7857 | 0.6735 | 0.2962 |

This is one five-epoch run with one seed and only two independent test videos. Frame pairs from the same video are correlated. These results establish that the pipeline runs; they do not establish broad generalization or superiority over all baselines. IoU is measured at patch-grid resolution on true error examples, separately from detection. Localization remains limited.

## Storage

Persistent output directory, relative to the shared Drive folder:

`comparison_runs/pilot5_20261126T052846Z/`

- `config.json`, `paths.json`, `environment.txt`, `manifest.csv`: configuration, exact paths, environment, data split provenance.
- `code_7d9ed5c.tar.gz`: code actually used; the earlier `code_af32cc5.tar.gz` snapshot is also retained.
- `patch_cache.tar`: approximately 887.5 MB; verified to contain all 1,368 per-frame feature files plus metadata.
- `training/best.pt`, `training/last.pt`, `training/config.json`, `training/history.jsonl`: model weights and training history. Checkpoints do not contain optimizer state for exact resume.
- `evaluation_val/`, `evaluation_test/`: metrics, predictions, provenance and per-example heatmaps.
- `panels/`: 24 failure-first comparison panels.
- `training_curves.png`, `summary.json`, `RESULTS.txt`, `status.json`: figures, readable summary and completion status.
- `unit_tests.log`, `feature_extraction.log`, `feature_extraction_retry.log`, `training.log`, `evaluation_val.log`, `evaluation_test.log`, `visualization.log`, `initial_compatibility_failure.txt`: execution and diagnostic records.

The original shared `data/`, `videos/`, and `results/` were not changed. Temporary code was cloned to `/content/CS230_Final_Project`; referenced inputs and features were placed under `/content/spot_the_goof/pilot5_20261126T052846Z/{data,patch_cache}`. Downloaded encoder weights used `/content/hf_cache`. These temporary runtime locations were cleared when the T4 runtime was released; their durable sources or archives remain in Drive.
