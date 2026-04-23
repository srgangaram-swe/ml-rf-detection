# RF Detection Pipeline: CA-CFAR vs Random Forest (Synthetic RF)

This repository contains my end-to-end experimental pipeline for studying how **classical statistical detection** (CA-CFAR) compares to a **machine-learning detector** (Random Forest) as **SNR decreases** and **interference power increases** in a controlled, synthetic RF environment.

We generate synthetic RF / radar-like range-window data under an **AWGN** noise model, inject controlled **SNR** and **interference** levels, run both detectors, and evaluate detection performance using standard metrics: **Pd**, **Pfa**, **Pd at fixed Pfa**, and **ROC/AUC**. We also generate EDA artifacts to validate dataset integrity (class balance, score separability) and robustness degradation across the full SNR–interference grid.

---

## Research Context

### Refined research question

**How does detection performance, measured by probability of detection at a fixed false-alarm rate (Pfa = 1e-3), degrade for CA-CFAR compared to a Random Forest classifier as SNR decreases and interference power increases under an AWGN noise model?**

This is intentionally framed as an open question focused on *degradation behavior* across environmental stressors, rather than a yes/no “which is better?” claim.

### Hypotheses (testable)

* **H1 (Low-SNR advantage):** At fixed Pfa = 1e-3, Random Forest achieves higher Pd than CA-CFAR in the low-to-moderate SNR regime (e.g., SNR ≤ −8 dB).
* **H2 (Interference robustness):** For a fixed SNR, Pd degrades more rapidly with increasing interference power for CA-CFAR than for Random Forest.
* **H3 (Global separability):** Random Forest yields higher AUC than CA-CFAR across the full ROC operating range.

---

## Repository Layout

```
rf-detection-pipeline/
  configs/
    default.yaml                  # Experiment configuration (SNR grid, interference grid, dataset sizes, etc.)
  src/
    config.py                     # Config loader
    simulate.py                   # Synthetic RF generation (AWGN + interference injection)
    cfar.py                       # CA-CFAR implementation
    features.py                   # Feature extraction for ML
    ml.py                         # Random Forest training + scoring
    metrics.py                    # Pd/Pfa/ROC utilities and aggregation
    pipeline.py                   # Full pipeline: simulate -> train -> evaluate -> baseline EDA
    eda.py                        # Baseline EDA plots
    eda_enhanced.py               # Enhanced EDA (heatmaps, score distributions, ΔPd robustness)
    post_analysis.py              # Analysis-only regeneration for writeup-ready plots/tables
    time_frequency.py             # Spectrogram / FFT / wavelet diagnostics for representative trials
    run_eda_only.py               # EDA-only runner (reads existing outputs)
    run_analysis_only.py          # Analysis-only runner (reads existing outputs)
  requirements.txt                # Python dependencies
  run_pipeline.sh                 # Full pipeline runner (generate data + train + evaluate + EDA)
  run_eda_only.sh                 # EDA-only runner (uses existing outputs; fast)
  run_analysis_only.sh            # Analysis-only runner (uses existing outputs; writeup-oriented)
  slurm/
    run_pipeline_easley.sbatch    # Slurm job script for UNM CARC Easley
  README.md                       # This file
```

---

## Quick Start

### 1) Create and activate a virtual environment

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2) Optional: build the Docker image

The repository includes a `Dockerfile` that installs both the Python stack and a LaTeX toolchain for compiling the final report:

```bash
docker build -t rf-detection-pipeline .
```

Run an interactive container from the repo root with:

```bash
docker run --rm -it -v "$(pwd)/outputs:/app/outputs" rf-detection-pipeline
```

Inside the container, you can run the pipeline, analysis-only workflow, and `pdflatex`.

Alternatively, use Compose:

```bash
docker compose run --rm rf-detection-pipeline
```

---

## Running the Full Pipeline

The full pipeline generates synthetic data, runs CA-CFAR and Random Forest, evaluates metrics, and produces plots.

```bash
./run_pipeline.sh configs/default.yaml
```

## Running on UNM CARC Easley (Slurm)

The repo includes a Slurm batch script at:

```bash
slurm/run_pipeline_easley.sbatch
```

Submit from the repo root:

```bash
sbatch slurm/run_pipeline_easley.sbatch configs/default.yaml
```

The script is set up to run the **entire pipeline** (`src.pipeline`) and parallelize both:

* simulation / trial generation (`--sim-n-jobs`)
* feature extraction (`--n-jobs`)

By default, both are set from `SLURM_CPUS_PER_TASK`, so increasing `#SBATCH --cpus-per-task` increases parallelism.

### Easley-specific knobs to set before running

Edit `slurm/run_pipeline_easley.sbatch` for our CARC allocation:

* set `#SBATCH --account=<carc_account>`
* set `#SBATCH --partition=...` to the partition we use on Easley
* tune `--time`, `--mem`, and `--cpus-per-task` for our experiment size

Optional environment overrides at submit time:

```bash
sbatch --export=ALL,SIM_JOBS=32,FEATURE_JOBS=32,RF_JOBS=32 slurm/run_pipeline_easley.sbatch configs/default.yaml
```

### Outputs (typical)

By default, artifacts are written to:

```
outputs/
```

Common files (exact names depend on config and implementation choices):

* `dataset.(csv|parquet)`

  * Synthetic dataset with labels and condition metadata
* `test_scored.(csv|parquet)`

  * Held-out test samples with `cfar_score` and `ml_score`
* `metrics_by_condition_cfar.csv`

  * Per-(SNR, interference) metrics for CA-CFAR, including `pd_at_fixed_pfa`
* `metrics_by_condition_ml.csv`

  * Per-(SNR, interference) metrics for Random Forest, including `pd_at_fixed_pfa`
* `outputs/eda/`

  * Baseline plots (Pd vs SNR slices; ROC curves)
* `outputs/eda_enhanced/`

  * Enhanced plots (heatmaps; ΔPd degradation; score distributions)
* `outputs/eda_enhanced/time_frequency/`

  * Spectrogram, FFT, and wavelet diagnostics for representative trials, plus cached raw example signals
* `outputs/analysis/`

  * Writeup-oriented comparison plots, detector-advantage tables, and hypothesis summary files

---

## Running EDA Only (Fast)

If data + metrics already exist under `outputs/`, we can regenerate enhanced EDA plots without resimulating or retraining:

```bash
./run_eda_only.sh configs/default.yaml
```

Enhanced EDA is written to:

```
outputs/eda_enhanced/
```

### Key enhanced EDA artifacts

* `class_balance_heatmap.png`

  * Validates target rate stability across the full (SNR, interference) grid
* `pd_heatmap_cfar.png`, `pd_heatmap_ml.png`

  * Pd@fixedPfa surfaces across (SNR, interference)
* `delta_pd_heatmap_cfar.png`, `delta_pd_heatmap_ml.png`

  * Robustness degradation ΔPd relative to a baseline condition
* `score_dist_cfar_score.png`, `score_dist_ml_score.png`

  * Score separability for y=0 vs y=1
* `time_frequency/*.png`

  * Explicit spectrogram plots and companion FFT/wavelet summaries for easy, mid, and hard conditions
* `time_frequency/example_trials.npz`

  * Cached raw example signals and labels so time-frequency plots can be regenerated with exact provenance

## Running Analysis Only (Writeup-Oriented)

If the full pipeline has already been run and `outputs/` exists, regenerate the analysis package with:

```bash
./run_analysis_only.sh configs/default.yaml
```

This rebuilds the plots and tables most useful for the final writeup without resimulating or retraining:

* `outputs/analysis/roc_comparison.png`

  * Direct ROC comparison for H3
* `outputs/analysis/delta_pd_ml_minus_cfar_heatmap.png`

  * Condition-wise detector advantage tied to the research question
* `outputs/analysis/delta_auc_ml_minus_cfar_heatmap.png`

  * Condition-wise separability advantage
* `outputs/analysis/pd_vs_interference_snr_*.png`

  * Interference-robustness slices for H2
* `outputs/analysis/detector_comparison_by_condition.csv`

  * Consolidated per-condition table for the Results section
* `outputs/analysis/hypothesis_checks.csv`

  * Compact quantitative checks for H1-H3
* `outputs/analysis/writeup_summary.md`

  * Discussion/conclusion prompts and figure map for the final document

---

## Experimental Design Notes

### Noise model

* **AWGN** is used as the base noise model for controlled comparisons.

### Condition variables

* **SNR (dB)** is varied over a grid defined in the config.
* **Interference power (dB)** is varied over a grid defined in the config.

### Detectors

* **CA-CFAR:** Classical CFAR detector using local noise estimation.
* **Random Forest:** Supervised ML classifier trained on extracted features.

### Primary metric

* **Pd at fixed Pfa (Pfa = 1e-3)**

This is the most operationally fair comparison point across detectors and aligns with standard radar detection evaluation practice.

### Split hygiene

* Train/validation/test splitting is performed by `trial_id`, stratified within each `(snr_db, interference_db)` condition.
* This prevents cells from the same simulated trial from leaking across splits.

### Writeup alignment

* The post-analysis path is designed to answer the stated research question directly rather than only producing diagnostic plots.
* Detector-comparison heatmaps, Pd-vs-interference slices, and hypothesis summary tables are intended to map cleanly into Results, Discussion, and Conclusion sections.

---

## Configuration

We control experimental knobs in:

```
configs/default.yaml
```

Typical parameters include:

* dataset size / number of trials
* train/test split
* SNR grid
* interference grid
* CFAR parameters (training window, guard cells, etc.)
* Random Forest hyperparameters
* runtime multiprocessing knobs:
  * `runtime.sim_n_jobs`, `runtime.sim_mp_chunksize`
  * `runtime.n_jobs`, `runtime.mp_chunksize`
* output directory

---

## Git / GitLab Notes

This repository intentionally does **not** track generated artifacts.

We ignore:

* `outputs/` (datasets, plots, metrics tables)
* `.venv/`
* `__pycache__/`, `*.pyc`
* large generated files such as `*.parquet`, `*.png`, `*.csv`

If we need to preserve experiment outputs for reporting, we archive them separately (e.g., compressed artifact bundle) rather than committing them.

---

## Troubleshooting

### Parquet write error

If pandas complains about missing parquet support, install a parquet engine:

```bash
python -m pip install pyarrow
```

CSV outputs also work if parquet is unavailable.

### Slow runs

Runtime depends on dataset size, the SNR/interference grid resolution, and whether multiprocessing is enabled. If we need faster iterations, we reduce trial counts and/or grid size in `configs/default.yaml` while keeping the same experimental structure.

---

## Where this file goes

This file is named **`README.md`** and lives at the **repository root** (same level as `src/`, `configs/`, and `requirements.txt`).

---

## How we commit and push this README to GitLab

From the repo root:

```bash
git status

git add README.md

git commit -m "Add project README"

git push
```

If we are working on a non-default branch (e.g., `cleanroot`), `git push` will push to that branch. If GitLab uses merge requests for `main`, we open an MR from our branch into the default branch.
