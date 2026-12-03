# joint_moment_pinn

This folder holds the experiment code behind the PINN chapter on joint-moment prediction: an MLP with a physics output
layer (inverse dynamics) compared with data-only models, trained on level walking and tested on ramps and stairs.
The data are Camargo et al. 2021 and Dimitrov et al. 2023, and the training ran on LUMI.

This is a code-only copy of the original working folder (`pinn_feasibility/`). It contains no data, configs, run
outputs, results, reports or pre-registration documents. The folder layout is the original one, so the scripts that
import from neighbouring folders (`exp_common/`, `camargo/scripts/`) still find them.

| folder | content |
|---|---|
| `camargo/scripts/` | Camargo 2021: conversion, the physics layer (`physics_layer.py`, `grf_wrench.py`), models and training (`models.py`, `train.py`, `train_sklearn.py`), splits, the first (in-distribution), A7 (level ground to ramps and stairs) and A10 (force balance at inference) evaluations, LUMI job files in `lumi/` |
| `dimitrov/scripts/` | Dimitrov 2023: download, conversion, physics, configs, evaluation, plots and report |
| `exp_common/` | shared evaluation, plotting and report code for the follow-up experiments, LUMI job files |
| `exp_lowdata/scripts/` | training-size sweep (low data) |
| `exp_physinputs/scripts/` | physics quantities as network inputs |
| `exp_transfer/scripts/` | cross-lab transfer (Camargo to Dimitrov and back) |
| `exp_revision/matched/` | matched comparison after the review (subject-disjoint folds, TCN with and without the physics layer, equal tuning budgets): `scripts/` (configs, training, selection, evaluation, plots, report, tests), `scripts/lumi/` and `ops/` (job submission) |
| `exp_revision/failure/scripts/` | stair failure analysis from the stored predictions |
| `exp_revision/seed_ci/`, `exp_revision/tables/` | seed-and-subject confidence intervals, absolute and per-joint RMSE tables |
| `paper/scripts/` | figures, number macros and the generated chapter files (`pinn_chapter_figures.py`, `build_pinn_chapter.py`, `simple_figures.py`, `line_figures.py`, dataset tables) |

Placeholders replace the account-specific values of the original files. Set them before running:

- `/path/to/pinn_feasibility`: root of the working folder (this folder plus the data folders `camargo_raw/`,
  `camargo_data/`, `dimitrov_raw/`, `dimitrov_data/` and the experiments' `data/`, `runs/` and `results/`)
- `/path/to/ds007554`: the OpenNeuro dataset used only by `paper/scripts/dataset_stats.py`
- `PROJECT_ID` and `USERNAME`: LUMI project account and user name (`#SBATCH -A`, `/scratch/PROJECT_ID/USERNAME/...`)
- `python3`: the interpreter that was a fixed local path before (the Camargo `.mat` decoding needs scipy < 1.17)

The code-freeze sha256 records of the experiments refer to the original, unmodified files. Because of the placeholder
substitution, the files here do not reproduce those hashes; only the lines with paths, account names and the
interpreter differ.

Main Python dependencies: numpy, scipy, torch, scikit-learn, pandas, matplotlib, and opensim for the
inverse-dynamics checks.
