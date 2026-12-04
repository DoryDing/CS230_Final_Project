# Colab notebooks

The notebooks used to run the experiments on Colab (L4 GPU), with outputs cleared. They mount the shared Drive folder
`230_final_project/`, clone this repository and call the scripts in `data_pipeline/`, `comparison/` and `experiments/`.

| Notebook | What it ran |
|---|---|
| `Spot_the_Goof_CV_and_Ablations_Claude_1127.ipynb` | Data v1 CV and sweep, data v2 generation (Pixabay download, 3 shards of `make_pairs.py`, merge), feature extraction and the data v2 5-fold CV (`results/cv5_v2_20261127`). |
| `Spot_the_Goof_final_runs_1201.ipynb` | Final 3-seed and ablation runs on data v2 (`final_runs.sh`). The first cells were later reused to mount Drive and export these results. |

The Pixabay API key is read from the Colab secret `PIXABAY_KEY` and is not stored in the notebooks.
