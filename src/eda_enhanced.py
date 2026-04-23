from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _read_table_auto(path_no_ext: Path) -> pd.DataFrame:
    """
    Reads either .parquet or .csv based on what's available.
    Example: _read_table_auto(Path("outputs/dataset")) loads dataset.parquet or dataset.csv
    """
    pq = path_no_ext.with_suffix(".parquet")
    csv = path_no_ext.with_suffix(".csv")

    if pq.exists():
        try:
            return pd.read_parquet(pq)
        except Exception:
            pass
    if csv.exists():
        return pd.read_csv(csv)
    raise FileNotFoundError(f"Could not find {pq} or {csv}")


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _savefig(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=170)
    plt.close()


def plot_class_balance_by_condition(df: pd.DataFrame, out_dir: Path) -> None:
    """
    Heatmap of target rate by (interference_db, snr_db).
    """
    _ensure_dir(out_dir)
    g = df.groupby(["interference_db", "snr_db"])["y"].mean().reset_index(name="target_rate")
    pivot = g.pivot(index="interference_db", columns="snr_db", values="target_rate").sort_index()

    plt.figure(figsize=(10, 4))
    plt.imshow(pivot.values, aspect="auto")
    plt.colorbar(label="Target Rate (P[y=1])")
    plt.xticks(range(pivot.shape[1]), [f"{c:g}" for c in pivot.columns], rotation=0)
    plt.yticks(range(pivot.shape[0]), [f"{r:g}" for r in pivot.index])
    plt.xlabel("SNR (dB)")
    plt.ylabel("Interference Power (dB)")
    plt.title("Class Balance by Condition (Target Rate)")
    _savefig(out_dir / "class_balance_heatmap.png")

    g.to_csv(out_dir / "class_balance_by_condition.csv", index=False)


def plot_score_distributions(test_scored: pd.DataFrame, out_dir: Path) -> None:
    """
    Histogram overlays: y=0 vs y=1 for CFAR and ML scores.
    """
    _ensure_dir(out_dir)
    for col, title in [
        ("cfar_score", "CA-CFAR Score Distribution"),
        ("ml_score", "ML Score Distribution"),
    ]:
        if col not in test_scored.columns:
            continue

        neg = test_scored.loc[test_scored["y"] == 0, col].to_numpy()
        pos = test_scored.loc[test_scored["y"] == 1, col].to_numpy()

        plt.figure(figsize=(8, 4))
        plt.hist(neg, bins=60, density=True, alpha=0.6, label="y=0 (noise-only)")
        plt.hist(pos, bins=60, density=True, alpha=0.6, label="y=1 (target-present)")
        plt.xlabel("Score")
        plt.ylabel("Density")
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.25)
        _savefig(out_dir / f"score_dist_{col}.png")


def _heatmap_from_metrics(metrics_df: pd.DataFrame, value_col: str) -> tuple[pd.DataFrame, str]:
    """
    metrics_df expected to have columns: snr_db, interference_db, value_col.
    Returns pivot table + label.
    """
    req = {"snr_db", "interference_db", value_col}
    missing = req - set(metrics_df.columns)
    if missing:
        raise ValueError(f"Missing columns in metrics df: {missing}")

    pivot = (
        metrics_df.pivot(index="interference_db", columns="snr_db", values=value_col)
        .sort_index()
    )
    return pivot, value_col


def plot_pd_heatmaps(metrics_cfar: pd.DataFrame, metrics_ml: pd.DataFrame, out_dir: Path) -> None:
    """
    Heatmaps of Pd@fixedPfa across (SNR, interference).
    """
    _ensure_dir(out_dir)

    for name, mdf in [("cfar", metrics_cfar), ("ml", metrics_ml)]:
        if "pd_at_fixed_pfa" not in mdf.columns:
            continue

        pivot, _ = _heatmap_from_metrics(mdf, "pd_at_fixed_pfa")

        plt.figure(figsize=(10, 4))
        plt.imshow(pivot.values, aspect="auto", vmin=0.0, vmax=1.0)
        plt.colorbar(label="Pd @ fixed Pfa")
        plt.xticks(range(pivot.shape[1]), [f"{c:g}" for c in pivot.columns], rotation=0)
        plt.yticks(range(pivot.shape[0]), [f"{r:g}" for r in pivot.index])
        plt.xlabel("SNR (dB)")
        plt.ylabel("Interference Power (dB)")
        plt.title(f"Pd Heatmap ({name.upper()})")
        _savefig(out_dir / f"pd_heatmap_{name}.png")


def plot_delta_pd_heatmaps(
    metrics_cfar: pd.DataFrame,
    metrics_ml: pd.DataFrame,
    out_dir: Path,
    baseline_snr_db: float | None = None,
    baseline_interference_db: float | None = None,
) -> None:
    """
    ΔPd = Pd_baseline - Pd_condition heatmaps for robustness degradation.
    Baseline defaults to max SNR and min interference in the provided grid.
    """
    _ensure_dir(out_dir)

    def _delta(name: str, mdf: pd.DataFrame) -> None:
        if "pd_at_fixed_pfa" not in mdf.columns:
            return
        pivot, _ = _heatmap_from_metrics(mdf, "pd_at_fixed_pfa")

        snrs = list(pivot.columns)
        interfs = list(pivot.index)

        b_snr = baseline_snr_db if baseline_snr_db is not None else max(snrs)
        b_int = baseline_interference_db if baseline_interference_db is not None else min(interfs)

        if (b_int not in pivot.index) or (b_snr not in pivot.columns):
            raise ValueError(f"Baseline ({b_snr}, {b_int}) not in grid for {name}")

        baseline_pd = float(pivot.loc[b_int, b_snr])
        delta = baseline_pd - pivot

        plt.figure(figsize=(10, 4))
        plt.imshow(delta.values, aspect="auto")
        plt.colorbar(label="ΔPd = Pd_baseline − Pd_condition")
        plt.xticks(range(delta.shape[1]), [f"{c:g}" for c in delta.columns], rotation=0)
        plt.yticks(range(delta.shape[0]), [f"{r:g}" for r in delta.index])
        plt.xlabel("SNR (dB)")
        plt.ylabel("Interference Power (dB)")
        plt.title(f"ΔPd Robustness Degradation ({name.upper()})\nBaseline: SNR={b_snr:g} dB, Interf={b_int:g} dB")
        _savefig(out_dir / f"delta_pd_heatmap_{name}.png")

        delta.reset_index().to_csv(out_dir / f"delta_pd_table_{name}.csv", index=False)

    _delta("cfar", metrics_cfar)
    _delta("ml", metrics_ml)


def summarize_pfa_stability(metrics_df: pd.DataFrame, out_dir: Path, name: str) -> None:
    """
    If we have a per-condition Pfa column (e.g. 'pfa'), summarize stability.
    """
    _ensure_dir(out_dir)
    pfa_col = "pfa"
    if pfa_col not in metrics_df.columns and "pfa_check" in metrics_df.columns:
        pfa_col = "pfa_check"
    if pfa_col not in metrics_df.columns:
        return

    pfa = metrics_df[pfa_col].to_numpy(dtype=float)
    summary = {
        "detector": name,
        "pfa_mean": float(np.mean(pfa)),
        "pfa_std": float(np.std(pfa)),
        "pfa_min": float(np.min(pfa)),
        "pfa_max": float(np.max(pfa)),
    }
    pd.DataFrame([summary]).to_csv(out_dir / f"pfa_stability_{name}.csv", index=False)

    plt.figure(figsize=(8, 4))
    plt.hist(pfa, bins=30, density=False)
    plt.xlabel("Pfa (per condition)")
    plt.ylabel("Count")
    plt.title(f"Pfa Stability Histogram ({name.upper()})")
    plt.grid(True, alpha=0.25)
    _savefig(out_dir / f"pfa_stability_hist_{name}.png")


def run_eda_enhanced(outputs_root: Path) -> None:
    """
    Entry point. Expects:
      outputs/dataset.(parquet|csv)
      outputs/test_scored.(parquet|csv)   (recommended)
      outputs/metrics_by_condition_cfar.csv
      outputs/metrics_by_condition_ml.csv
    """
    out_dir = outputs_root / "eda_enhanced"
    _ensure_dir(out_dir)

    df = _read_table_auto(outputs_root / "dataset")
    plot_class_balance_by_condition(df, out_dir)

    # If available, show score separability
    try:
        test_scored = _read_table_auto(outputs_root / "test_scored")
        plot_score_distributions(test_scored, out_dir)
    except FileNotFoundError:
        pass

    # Heatmaps + degradation from metrics tables
    cfar_path = outputs_root / "metrics_by_condition_cfar.csv"
    ml_path = outputs_root / "metrics_by_condition_ml.csv"
    if cfar_path.exists() and ml_path.exists():
        metrics_cfar = pd.read_csv(cfar_path)
        metrics_ml = pd.read_csv(ml_path)

        plot_pd_heatmaps(metrics_cfar, metrics_ml, out_dir)
        plot_delta_pd_heatmaps(metrics_cfar, metrics_ml, out_dir)
        summarize_pfa_stability(metrics_cfar, out_dir, "cfar")
        summarize_pfa_stability(metrics_ml, out_dir, "ml")

    # Tiny text breadcrumb
    (out_dir / "README.txt").write_text(
        "Enhanced EDA artifacts generated from existing outputs.\n"
        "Key plots: class_balance_heatmap, score_dist_*, pd_heatmap_*, delta_pd_heatmap_*.\n",
        encoding="utf-8",
    )
