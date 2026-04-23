from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .simulate import simulate_conditions
from .features import build_dataset_mp
from .cfar import threshold_for_pfa
from .ml import make_model, fit_model, score_model
from .metrics import (
    group_metrics_by_condition,
    roc_and_auc,
    threshold_for_fixed_pfa,
    pd_pfa_at_threshold,
)
from .eda import save_basic_eda
from .time_frequency import save_time_frequency_analysis


def split_by_trial(df: pd.DataFrame, train_frac: float, val_frac: float, test_frac: float, seed: int):
    """
    Leakage-safe split by trial_id, stratified across (snr_db, interference_db) conditions.
    """
    total = train_frac + val_frac + test_frac
    if not np.isclose(total, 1.0):
        raise ValueError(f"train/val/test fractions must sum to 1. Got {total}")
    if "trial_id" not in df.columns:
        raise ValueError("Dataset is missing trial_id; rerun feature generation with trial metadata enabled.")

    rng = np.random.default_rng(seed)
    train_parts = []
    val_parts = []
    test_parts = []

    for (_, _), cond_df in df.groupby(["snr_db", "interference_db"], sort=True):
        trial_ids = cond_df["trial_id"].drop_duplicates().to_numpy()
        perm = rng.permutation(trial_ids)
        n_trials = len(perm)
        if n_trials == 1:
            n_train, n_val, n_test = 1, 0, 0
        elif n_trials == 2:
            n_train, n_val, n_test = 1, 0, 1
        else:
            desired = np.array([train_frac, val_frac, test_frac], dtype=float) * n_trials
            counts = np.floor(desired).astype(int)
            counts = np.maximum(counts, np.array([1, 1, 1], dtype=int))

            while counts.sum() > n_trials:
                idx = int(np.argmax(counts - desired))
                if counts[idx] > 1:
                    counts[idx] -= 1
                else:
                    break

            while counts.sum() < n_trials:
                idx = int(np.argmax(desired - counts))
                counts[idx] += 1

            n_train, n_val, n_test = map(int, counts)

        train_ids = set(map(int, perm[:n_train]))
        val_ids = set(map(int, perm[n_train : n_train + n_val]))
        test_ids = set(map(int, perm[n_train + n_val : n_train + n_val + n_test]))

        train_parts.append(cond_df.loc[cond_df["trial_id"].isin(train_ids)])
        val_parts.append(cond_df.loc[cond_df["trial_id"].isin(val_ids)])
        test_parts.append(cond_df.loc[cond_df["trial_id"].isin(test_ids)])

    train_df = pd.concat(train_parts, ignore_index=True)
    val_df = pd.concat(val_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)

    train_df = train_df.iloc[rng.permutation(len(train_df))].copy()
    val_df = val_df.iloc[rng.permutation(len(val_df))].copy()
    test_df = test_df.iloc[rng.permutation(len(test_df))].copy()

    return train_df, val_df, test_df


def _safe_write_parquet_or_csv(df: pd.DataFrame, parquet_path: Path, csv_path: Path) -> None:
    """
    Prefer Parquet; fall back to CSV if pyarrow/fastparquet isn't installed.
    """
    try:
        df.to_parquet(parquet_path, index=False)
        print(f"[io] Wrote {parquet_path}")
    except Exception as e:
        print("[io] Parquet unavailable (missing pyarrow/fastparquet). Falling back to CSV.")
        print(f"[io] Reason: {e}")
        df.to_csv(csv_path, index=False)
        print(f"[io] Wrote {csv_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n-jobs", type=int, default=None, help="Override runtime.n_jobs for feature generation")
    ap.add_argument("--mp-chunksize", type=int, default=None, help="Override runtime.mp_chunksize")
    ap.add_argument("--sim-n-jobs", type=int, default=None, help="Override runtime.sim_n_jobs for trial simulation")
    ap.add_argument("--sim-mp-chunksize", type=int, default=None, help="Override runtime.sim_mp_chunksize")
    ap.add_argument("--rf-n-jobs", type=int, default=None, help="Override ml.random_forest.n_jobs")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    seed = int(cfg.get("seed", 0))
    runtime_cfg = dict(cfg.get("runtime", {}) or {})

    if args.n_jobs is not None:
        runtime_cfg["n_jobs"] = int(args.n_jobs)
    if args.mp_chunksize is not None:
        runtime_cfg["mp_chunksize"] = int(args.mp_chunksize)
    if args.sim_n_jobs is not None:
        runtime_cfg["sim_n_jobs"] = int(args.sim_n_jobs)
    if args.sim_mp_chunksize is not None:
        runtime_cfg["sim_mp_chunksize"] = int(args.sim_mp_chunksize)

    sim_n_jobs = int(runtime_cfg.get("sim_n_jobs", 1))
    sim_chunksize = int(runtime_cfg.get("sim_mp_chunksize", 100))
    feat_n_jobs = int(runtime_cfg.get("n_jobs", -1))
    feat_chunksize = int(runtime_cfg.get("mp_chunksize", 50))

    out_root = Path(cfg.get("outputs.root", "outputs"))
    out_root.mkdir(parents=True, exist_ok=True)

    # -------------------------
    # Stage: Simulate trials
    # -------------------------
    sim = cfg.get("simulation")
    sweep = cfg.get("sweep")

    print("[stage] Simulating trials...")
    trials = simulate_conditions(
        seed=seed,
        n_trials_per_condition=int(sim["n_trials_per_condition"]),
        n_cells=int(sim["n_cells"]),
        p_target=float(sim["p_target"]),
        noise_sigma=float(sim["noise"]["sigma"]),
        snr_db_values=list(map(float, sweep["snr_db"])),
        interference_db_values=list(map(float, sweep["interference_db"])),
        target_peak_amp=float(sim["target"]["peak_amp"]),
        target_width_sigma_cells=float(sim["target"]["width_sigma_cells"]),
        interference_type=str(sim["interference"]["type"]),
        burst_prob=float(sim["interference"]["burst_prob"]),
        tone_cycles=float(sim["interference"]["tone_cycles"]),
        n_jobs=sim_n_jobs,
        chunksize=sim_chunksize,
    )
    print(f"[stage] Simulated {len(trials):,} trials")

    # Rough row estimate so we aren't flying blind
    n_cells = int(sim["n_cells"])
    n_train = int(cfg.get("cfar.n_train"))
    n_guard = int(cfg.get("cfar.n_guard"))
    valid_per_trial = max(0, n_cells - 2 * (n_train + n_guard))
    est_rows = len(trials) * valid_per_trial
    print(f"[stage] Estimated dataset rows ~ {est_rows:,} (valid CUTs per trial ~ {valid_per_trial})")

    # -------------------------
    # Stage: Build dataset (MP)
    # -------------------------
    print("[stage] Building dataset (features)...")
    cfar_cfg = cfg.get("cfar")
    df = build_dataset_mp(
        trials,
        n_train=int(cfar_cfg["n_train"]),
        n_guard=int(cfar_cfg["n_guard"]),
        n_jobs=feat_n_jobs,
        chunksize=feat_chunksize,
    )
    print(f"[stage] Dataset built: {len(df):,} rows")

    _safe_write_parquet_or_csv(
        df,
        parquet_path=out_root / "dataset.parquet",
        csv_path=out_root / "dataset.csv",
    )

    # -------------------------
    # Stage: EDA
    # -------------------------
    print("[stage] EDA...")
    save_basic_eda(df, out_root / "eda", max_rows=int(cfg.get("eda.max_rows_for_pairplots", 8000)))
    print("[stage] EDA artifacts written")

    # -------------------------
    # Stage: Split
    # -------------------------
    ds_cfg = cfg.get("dataset")
    train_df, val_df, test_df = split_by_trial(
        df,
        train_frac=float(ds_cfg["train_frac"]),
        val_frac=float(ds_cfg["val_frac"]),
        test_frac=float(ds_cfg["test_frac"]),
        seed=seed,
    )
    print(f"[stage] Split sizes: train={len(train_df):,} val={len(val_df):,} test={len(test_df):,}")

    # -------------------------
    # Stage: CFAR baseline
    # -------------------------
    # We use the engineered ratio as a CFAR-like statistic for apples-to-apples comparison
    train_df["cfar_score"] = train_df["ratio_cut_train_mean"]
    val_df["cfar_score"] = val_df["ratio_cut_train_mean"]
    test_df["cfar_score"] = test_df["ratio_cut_train_mean"]

    pfa_target = float(cfar_cfg["pfa_target"])
    print(f"[stage] Calibrating CFAR threshold for Pfa={pfa_target:g} on TRAIN noise-only...")
    thr_cfar = threshold_for_pfa(
        train_df.loc[train_df["y"] == 0, "cfar_score"].to_numpy(),
        pfa_target,
    )
    print(f"[stage] CFAR threshold: {thr_cfar:.6g}")

    # -------------------------
    # Stage: ML model
    # -------------------------
    feature_cols = [
        "cut_power",
        "log_cut_power",
        "train_mean",
        "train_median",
        "train_std",
        "ratio_cut_train_mean",
        "ratio_cut_train_median",
        "guard_mean",
        "snr_db",
        "interference_db",
    ]

    print("[stage] Training RandomForest...")
    X_train = train_df[feature_cols].to_numpy()
    y_train = train_df["y"].to_numpy()

    ml_cfg = dict(cfg.get("ml"))
    if args.rf_n_jobs is not None:
        rf_cfg = dict(ml_cfg.get("random_forest", {}))
        rf_cfg["n_jobs"] = int(args.rf_n_jobs)
        ml_cfg["random_forest"] = rf_cfg

    model = make_model(ml_cfg)
    model = fit_model(model, X_train, y_train)

    print("[stage] Scoring splits...")
    train_df["ml_score"] = score_model(model, train_df[feature_cols].to_numpy())
    val_df["ml_score"] = score_model(model, val_df[feature_cols].to_numpy())
    test_df["ml_score"] = score_model(model, test_df[feature_cols].to_numpy())

    print(f"[stage] Calibrating ML threshold for Pfa={pfa_target:g} on TRAIN noise-only...")
    thr_ml = threshold_for_fixed_pfa(train_df["y"].to_numpy(), train_df["ml_score"].to_numpy(), pfa_target)
    print(f"[stage] ML threshold: {thr_ml:.6g}")

    # -------------------------
    # Stage: Overall ROC/AUC + headline Pd/Pfa
    # -------------------------
    print("[stage] Evaluating overall test metrics + ROC plots...")
    overall = {}
    for name, d in [("cfar", test_df), ("ml", test_df)]:
        if name == "cfar":
            y_score = d["cfar_score"].to_numpy()
            thr = thr_cfar
        else:
            y_score = d["ml_score"].to_numpy()
            thr = thr_ml

        y_true = d["y"].to_numpy()
        pd_val, pfa_val = pd_pfa_at_threshold(y_true, y_score, thr)
        fpr, tpr, _, auc_val = roc_and_auc(y_true, y_score)
        overall[name] = {"pd": pd_val, "pfa": pfa_val, "auc": auc_val}

        import matplotlib.pyplot as plt

        plt.figure()
        plt.plot(fpr, tpr)
        plt.xlabel("False Positive Rate (Pfa)")
        plt.ylabel("True Positive Rate (Pd)")
        plt.title(f"ROC - {name.upper()} (AUC={auc_val:.3f})")
        plt.tight_layout()
        plt.savefig(out_root / f"roc_{name}.png", dpi=170)
        plt.close()

    # -------------------------
    # Stage: Condition-wise metrics
    # -------------------------
    print("[stage] Computing condition-wise metrics (Pd@fixedPfa, AUC)...")
    _safe_write_parquet_or_csv(
        test_df,
        parquet_path=out_root / "test_scored.parquet",
        csv_path=out_root / "test_scored.csv",
    )

    cfar_group = group_metrics_by_condition(test_df, "cfar_score", pfa_target)
    ml_group = group_metrics_by_condition(test_df, "ml_score", pfa_target)

    cfar_gdf = pd.DataFrame(cfar_group).sort_values(["interference_db", "snr_db"])
    ml_gdf = pd.DataFrame(ml_group).sort_values(["interference_db", "snr_db"])

    cfar_gdf.to_csv(out_root / "metrics_by_condition_cfar.csv", index=False)
    ml_gdf.to_csv(out_root / "metrics_by_condition_ml.csv", index=False)
    print("[stage] Wrote metrics_by_condition_*.csv")

    # Plot Pd vs SNR for each interference level
    print("[stage] Plotting Pd vs SNR curves...")
    import matplotlib.pyplot as plt

    for interf_db in sorted(test_df["interference_db"].unique()):
        sub_c = cfar_gdf[cfar_gdf["interference_db"] == interf_db]
        sub_m = ml_gdf[ml_gdf["interference_db"] == interf_db]

        plt.figure()
        plt.plot(sub_c["snr_db"], sub_c["pd_at_fixed_pfa"], marker="o", label="CA-CFAR")
        plt.plot(sub_m["snr_db"], sub_m["pd_at_fixed_pfa"], marker="o", label="RandomForest")
        plt.xlabel("SNR (dB)")
        plt.ylabel(f"Pd at fixed Pfa={pfa_target:g}")
        plt.title(f"Pd vs SNR @ interference={interf_db} dB")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_root / f"pd_vs_snr_interf_{int(interf_db)}.png", dpi=170)
        plt.close()

    # -------------------------
    # Stage: Summary
    # -------------------------
    summary_path = out_root / "summary.txt"
    with summary_path.open("w", encoding="utf-8") as f:
        f.write("=== Overall test metrics (thresholds picked on train at fixed Pfa) ===\n")
        f.write(f"CFAR thr: {thr_cfar:.6g}\n")
        f.write(f"ML thr:   {thr_ml:.6g}\n\n")
        for k, v in overall.items():
            f.write(f"{k.upper()}: Pd={v['pd']:.4f}  Pfa={v['pfa']:.6g}  AUC={v['auc']:.4f}\n")

    print(summary_path.read_text(encoding="utf-8"))

    print("[stage] Time-frequency example analysis...")
    save_time_frequency_analysis(cfg, out_root, trials=trials)
    print(f"[done] Artifacts written to: {out_root.resolve()}")


if __name__ == "__main__":
    main()
