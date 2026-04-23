from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import Config
from .eda import save_basic_eda
from .eda_enhanced import _read_table_auto, run_eda_enhanced
from .metrics import group_metrics_by_condition, pd_pfa_at_threshold, roc_and_auc, threshold_for_fixed_pfa
from .time_frequency import save_time_frequency_analysis


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _savefig(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=170)
    plt.close()


def _parse_summary(summary_path: Path) -> pd.DataFrame | None:
    if not summary_path.exists():
        return None

    rows = []
    pattern = re.compile(r"^(CFAR|ML): Pd=([0-9.eE+-]+)\s+Pfa=([0-9.eE+-]+)\s+AUC=([0-9.eE+-]+)$")
    for line in summary_path.read_text(encoding="utf-8").splitlines():
        m = pattern.match(line.strip())
        if not m:
            continue
        rows.append(
            {
                "detector": m.group(1).lower(),
                "pd": float(m.group(2)),
                "pfa": float(m.group(3)),
                "auc": float(m.group(4)),
                "source": "summary_txt_train_calibrated",
            }
        )
    if not rows:
        return None
    return pd.DataFrame(rows)


def _fallback_overall_metrics(test_scored: pd.DataFrame, pfa_target: float) -> pd.DataFrame:
    rows = []
    for detector, score_col in [("cfar", "cfar_score"), ("ml", "ml_score")]:
        y_true = test_scored["y"].to_numpy()
        y_score = test_scored[score_col].to_numpy()
        thr = threshold_for_fixed_pfa(y_true, y_score, pfa_target)
        pd_val, pfa_val = pd_pfa_at_threshold(y_true, y_score, thr)
        _, _, _, auc_val = roc_and_auc(y_true, y_score)
        rows.append(
            {
                "detector": detector,
                "pd": pd_val,
                "pfa": pfa_val,
                "auc": auc_val,
                "source": "analysis_only_test_calibrated_fallback",
            }
        )
    return pd.DataFrame(rows)


def _load_or_compute_metrics(
    outputs_root: Path,
    test_scored: pd.DataFrame,
    pfa_target: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfar_path = outputs_root / "metrics_by_condition_cfar.csv"
    ml_path = outputs_root / "metrics_by_condition_ml.csv"

    if cfar_path.exists() and ml_path.exists():
        return pd.read_csv(cfar_path), pd.read_csv(ml_path)

    cfar = pd.DataFrame(group_metrics_by_condition(test_scored, "cfar_score", pfa_target))
    ml = pd.DataFrame(group_metrics_by_condition(test_scored, "ml_score", pfa_target))
    cfar.to_csv(cfar_path, index=False)
    ml.to_csv(ml_path, index=False)
    return cfar, ml


def _plot_combined_roc(test_scored: pd.DataFrame, out_dir: Path) -> None:
    _ensure_dir(out_dir)
    plt.figure(figsize=(6, 5))
    for detector, score_col, label in [
        ("cfar", "cfar_score", "CA-CFAR"),
        ("ml", "ml_score", "Random Forest"),
    ]:
        fpr, tpr, _, auc_val = roc_and_auc(test_scored["y"].to_numpy(), test_scored[score_col].to_numpy())
        plt.plot(fpr, tpr, lw=1.8, label=f"{label} (AUC={auc_val:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="0.6", lw=1.0)
    plt.xlabel("False Positive Rate (Pfa)")
    plt.ylabel("True Positive Rate (Pd)")
    plt.title("ROC Comparison")
    plt.legend()
    plt.grid(True, alpha=0.25)
    _savefig(out_dir / "roc_comparison.png")


def _plot_pd_vs_snr(metrics_cfar: pd.DataFrame, metrics_ml: pd.DataFrame, out_dir: Path, pfa_target: float) -> None:
    _ensure_dir(out_dir)
    for interf_db in sorted(metrics_cfar["interference_db"].unique()):
        sub_c = metrics_cfar[metrics_cfar["interference_db"] == interf_db].sort_values("snr_db")
        sub_m = metrics_ml[metrics_ml["interference_db"] == interf_db].sort_values("snr_db")

        plt.figure(figsize=(7, 4))
        plt.plot(sub_c["snr_db"], sub_c["pd_at_fixed_pfa"], marker="o", label="CA-CFAR")
        plt.plot(sub_m["snr_db"], sub_m["pd_at_fixed_pfa"], marker="o", label="Random Forest")
        plt.xlabel("SNR (dB)")
        plt.ylabel(f"Pd @ fixed Pfa={pfa_target:g}")
        plt.title(f"Pd vs SNR at interference={interf_db:g} dB")
        plt.legend()
        plt.grid(True, alpha=0.25)
        _savefig(out_dir / f"pd_vs_snr_interf_{interf_db:g}.png")


def _plot_pd_vs_interference(
    metrics_cfar: pd.DataFrame,
    metrics_ml: pd.DataFrame,
    out_dir: Path,
    pfa_target: float,
) -> None:
    _ensure_dir(out_dir)
    for snr_db in sorted(metrics_cfar["snr_db"].unique()):
        sub_c = metrics_cfar[metrics_cfar["snr_db"] == snr_db].sort_values("interference_db")
        sub_m = metrics_ml[metrics_ml["snr_db"] == snr_db].sort_values("interference_db")

        plt.figure(figsize=(7, 4))
        plt.plot(sub_c["interference_db"], sub_c["pd_at_fixed_pfa"], marker="o", label="CA-CFAR")
        plt.plot(sub_m["interference_db"], sub_m["pd_at_fixed_pfa"], marker="o", label="Random Forest")
        plt.xlabel("Interference Power (dB)")
        plt.ylabel(f"Pd @ fixed Pfa={pfa_target:g}")
        plt.title(f"Pd vs Interference at SNR={snr_db:g} dB")
        plt.legend()
        plt.grid(True, alpha=0.25)
        _savefig(out_dir / f"pd_vs_interference_snr_{snr_db:g}.png")


def _merge_detector_metrics(metrics_cfar: pd.DataFrame, metrics_ml: pd.DataFrame) -> pd.DataFrame:
    cfar = metrics_cfar.rename(
        columns={
            "thr_fixed_pfa": "thr_fixed_pfa_cfar",
            "pd_at_fixed_pfa": "pd_at_fixed_pfa_cfar",
            "auc": "auc_cfar",
            "pfa_check": "pfa_check_cfar",
        }
    )
    ml = metrics_ml.rename(
        columns={
            "thr_fixed_pfa": "thr_fixed_pfa_ml",
            "pd_at_fixed_pfa": "pd_at_fixed_pfa_ml",
            "auc": "auc_ml",
            "pfa_check": "pfa_check_ml",
        }
    )

    merged = cfar.merge(ml, on=["snr_db", "interference_db"], how="inner")
    merged["delta_pd_ml_minus_cfar"] = merged["pd_at_fixed_pfa_ml"] - merged["pd_at_fixed_pfa_cfar"]
    merged["delta_auc_ml_minus_cfar"] = merged["auc_ml"] - merged["auc_cfar"]
    if "pfa_check_cfar" in merged.columns and "pfa_check_ml" in merged.columns:
        merged["delta_pfa_check_ml_minus_cfar"] = merged["pfa_check_ml"] - merged["pfa_check_cfar"]
    return merged.sort_values(["interference_db", "snr_db"]).reset_index(drop=True)


def _plot_comparison_heatmap(
    merged: pd.DataFrame,
    value_col: str,
    out_path: Path,
    title: str,
    colorbar_label: str,
) -> None:
    pivot = merged.pivot(index="interference_db", columns="snr_db", values=value_col).sort_index()
    vals = pivot.to_numpy(dtype=float)
    vmax = float(np.nanmax(np.abs(vals))) if vals.size else 1.0
    vmax = max(vmax, 1e-6)

    plt.figure(figsize=(10, 4))
    plt.imshow(pivot.values, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    plt.colorbar(label=colorbar_label)
    plt.xticks(range(pivot.shape[1]), [f"{c:g}" for c in pivot.columns], rotation=0)
    plt.yticks(range(pivot.shape[0]), [f"{r:g}" for r in pivot.index])
    plt.xlabel("SNR (dB)")
    plt.ylabel("Interference Power (dB)")
    plt.title(title)
    _savefig(out_path)


def _compute_robustness_by_snr(merged: pd.DataFrame) -> pd.DataFrame:
    low_interf = float(merged["interference_db"].min())
    high_interf = float(merged["interference_db"].max())
    rows = []
    for snr_db, sub in merged.groupby("snr_db", sort=True):
        low = sub[sub["interference_db"] == low_interf]
        high = sub[sub["interference_db"] == high_interf]
        if low.empty or high.empty:
            continue
        degradation_cfar = float(high["pd_at_fixed_pfa_cfar"].iloc[0] - low["pd_at_fixed_pfa_cfar"].iloc[0])
        degradation_ml = float(high["pd_at_fixed_pfa_ml"].iloc[0] - low["pd_at_fixed_pfa_ml"].iloc[0])
        rows.append(
            {
                "snr_db": float(snr_db),
                "low_interference_db": low_interf,
                "high_interference_db": high_interf,
                "degradation_cfar": degradation_cfar,
                "degradation_ml": degradation_ml,
                "robustness_advantage_ml_minus_cfar": degradation_ml - degradation_cfar,
            }
        )
    return pd.DataFrame(rows)


def _write_writeup_summary(
    out_dir: Path,
    overall_df: pd.DataFrame,
    merged: pd.DataFrame,
    robustness_df: pd.DataFrame,
) -> None:
    low_snr_threshold = -8.0
    low_snr = merged[merged["snr_db"] <= low_snr_threshold]
    low_snr_mean_adv = float(low_snr["delta_pd_ml_minus_cfar"].mean()) if not low_snr.empty else float("nan")
    low_snr_positive_share = (
        float(np.mean(low_snr["delta_pd_ml_minus_cfar"] > 0.0)) if not low_snr.empty else float("nan")
    )
    mean_condition_auc_adv = float(merged["delta_auc_ml_minus_cfar"].mean())
    mean_robustness_adv = (
        float(robustness_df["robustness_advantage_ml_minus_cfar"].mean()) if not robustness_df.empty else float("nan")
    )

    overall_lookup = {row["detector"]: row for _, row in overall_df.iterrows()}
    cfar_auc = overall_lookup.get("cfar", {}).get("auc", float("nan"))
    ml_auc = overall_lookup.get("ml", {}).get("auc", float("nan"))

    hyp_rows = [
        {
            "hypothesis": "H1_low_snr_advantage",
            "metric": "mean_delta_pd_ml_minus_cfar_for_snr_leq_-8db",
            "value": low_snr_mean_adv,
        },
        {
            "hypothesis": "H1_low_snr_advantage",
            "metric": "fraction_positive_delta_pd_conditions_for_snr_leq_-8db",
            "value": low_snr_positive_share,
        },
        {
            "hypothesis": "H2_interference_robustness",
            "metric": "mean_robustness_advantage_ml_minus_cfar",
            "value": mean_robustness_adv,
        },
        {
            "hypothesis": "H3_global_auc",
            "metric": "overall_auc_ml_minus_cfar",
            "value": float(ml_auc - cfar_auc),
        },
        {
            "hypothesis": "H3_global_auc",
            "metric": "mean_condition_auc_ml_minus_cfar",
            "value": mean_condition_auc_adv,
        },
    ]
    pd.DataFrame(hyp_rows).to_csv(out_dir / "hypothesis_checks.csv", index=False)

    summary = (
        "# Analysis Summary\n\n"
        "## Research Question\n"
        "How does Pd at fixed Pfa change for CA-CFAR versus Random Forest as SNR decreases and interference power increases?\n\n"
        "## Hypothesis-Linked Artifacts\n"
        "- `roc_comparison.png`: overall separability comparison for H3.\n"
        "- `delta_pd_ml_minus_cfar_heatmap.png`: condition-wise detector advantage for the main research question.\n"
        "- `pd_vs_interference_snr_*.png`: interference robustness slices for H2.\n"
        "- `pd_vs_snr_interf_*.png`: low-SNR behavior slices for H1.\n"
        "- `detector_comparison_by_condition.csv`: writeup-ready condition table.\n"
        "- `hypothesis_checks.csv`: compact quantitative checks for H1-H3.\n\n"
        "## Headline Numbers\n"
        f"- Overall CFAR AUC: {cfar_auc:.4f}\n"
        f"- Overall Random Forest AUC: {ml_auc:.4f}\n"
        f"- Mean low-SNR Pd advantage (ML - CFAR, SNR <= -8 dB): {low_snr_mean_adv:.4f}\n"
        f"- Fraction of low-SNR conditions where ML beats CFAR: {low_snr_positive_share:.4f}\n"
        f"- Mean robustness advantage across SNR slices: {mean_robustness_adv:.4f}\n"
        f"- Mean condition-wise AUC advantage: {mean_condition_auc_adv:.4f}\n\n"
        "## Discussion Prompts\n"
        "- Identify where Random Forest gains are largest and tie them to the detector-advantage heatmap.\n"
        "- Discuss whether gains persist mainly at low SNR, high interference, or both.\n"
        "- Comment on any regions where CA-CFAR matches or exceeds Random Forest.\n"
        "- Use the spectrogram and wavelet plots to connect detector behavior back to the signal structure.\n\n"
        "## Conclusion Prompt\n"
        "- State whether the evidence supports H1, H2, and H3, and whether the answer to the research question depends on operating regime.\n"
    )
    (out_dir / "writeup_summary.md").write_text(summary, encoding="utf-8")


def generate_analysis_artifacts(cfg: Config, outputs_root: Path) -> None:
    dataset = _read_table_auto(outputs_root / "dataset")
    test_scored = _read_table_auto(outputs_root / "test_scored")

    save_basic_eda(dataset, outputs_root / "eda", max_rows=int(cfg.get("eda.max_rows_for_pairplots", 8000)))
    run_eda_enhanced(outputs_root)
    save_time_frequency_analysis(cfg, outputs_root)

    pfa_target = float(cfg.get("cfar.pfa_target", 1e-3))
    metrics_cfar, metrics_ml = _load_or_compute_metrics(outputs_root, test_scored, pfa_target)

    analysis_dir = outputs_root / "analysis"
    _ensure_dir(analysis_dir)

    _plot_combined_roc(test_scored, analysis_dir)
    _plot_pd_vs_snr(metrics_cfar, metrics_ml, analysis_dir, pfa_target)
    _plot_pd_vs_interference(metrics_cfar, metrics_ml, analysis_dir, pfa_target)

    merged = _merge_detector_metrics(metrics_cfar, metrics_ml)
    merged.to_csv(analysis_dir / "detector_comparison_by_condition.csv", index=False)

    _plot_comparison_heatmap(
        merged,
        value_col="delta_pd_ml_minus_cfar",
        out_path=analysis_dir / "delta_pd_ml_minus_cfar_heatmap.png",
        title="Detector Advantage Heatmap (ML - CFAR Pd @ fixed Pfa)",
        colorbar_label="Delta Pd (ML - CFAR)",
    )
    _plot_comparison_heatmap(
        merged,
        value_col="delta_auc_ml_minus_cfar",
        out_path=analysis_dir / "delta_auc_ml_minus_cfar_heatmap.png",
        title="Detector Advantage Heatmap (ML - CFAR AUC)",
        colorbar_label="Delta AUC (ML - CFAR)",
    )

    robustness_df = _compute_robustness_by_snr(merged)
    robustness_df.to_csv(analysis_dir / "interference_robustness_by_snr.csv", index=False)

    overall_df = _parse_summary(outputs_root / "summary.txt")
    if overall_df is None:
        overall_df = _fallback_overall_metrics(test_scored, pfa_target)
    overall_df.to_csv(analysis_dir / "overall_detector_metrics.csv", index=False)

    _write_writeup_summary(analysis_dir, overall_df, merged, robustness_df)
