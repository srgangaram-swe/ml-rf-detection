from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_curve, auc


def pd_pfa_at_threshold(y_true: np.ndarray, y_score: np.ndarray, thr: float):
    y_hat = (y_score >= thr).astype(np.int32)
    # Pd = P(detect | target)
    t_mask = y_true == 1
    n_mask = y_true == 0
    pd = float(np.mean(y_hat[t_mask] == 1)) if np.any(t_mask) else float("nan")
    pfa = float(np.mean(y_hat[n_mask] == 1)) if np.any(n_mask) else float("nan")
    return pd, pfa


def threshold_for_fixed_pfa(y_true: np.ndarray, y_score: np.ndarray, pfa_target: float) -> float:
    # Choose threshold based on noise-only distribution
    noise_scores = y_score[y_true == 0]
    if noise_scores.size == 0:
        raise ValueError("No noise-only samples for fixed-Pfa thresholding.")
    thr = float(np.quantile(noise_scores, 1.0 - pfa_target))
    return thr


def roc_and_auc(y_true: np.ndarray, y_score: np.ndarray):
    if np.unique(y_true).size < 2:
        return np.array([0.0, 1.0]), np.array([np.nan, np.nan]), np.array([np.nan, np.nan]), float("nan")
    fpr, tpr, thr = roc_curve(y_true, y_score)
    return fpr, tpr, thr, float(auc(fpr, tpr))


def group_metrics_by_condition(df, score_col: str, pfa_target: float):
    """
    For each (snr_db, interference_db), compute Pd at fixed Pfa, and AUC.
    """
    out = []
    for (snr_db, interf_db), g in df.groupby(["snr_db", "interference_db"]):
        y = g["y"].to_numpy()
        s = g[score_col].to_numpy()
        try:
            thr = threshold_for_fixed_pfa(y, s, pfa_target)
        except ValueError:
            thr = float("nan")
        pd, pfa = pd_pfa_at_threshold(y, s, thr)
        _, _, _, auc_val = roc_and_auc(y, s)
        out.append({
            "snr_db": float(snr_db),
            "interference_db": float(interf_db),
            "thr_fixed_pfa": thr,
            "pd_at_fixed_pfa": pd,
            "pfa_check": pfa,
            "auc": auc_val,
        })
    return out
