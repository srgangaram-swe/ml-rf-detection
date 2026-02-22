from __future__ import annotations
import numpy as np


def ca_cfar_score(power: np.ndarray, n_train: int, n_guard: int) -> np.ndarray:
    """
    CA-CFAR score for each cell: CUT / mean(training window).
    power: shape (n_cells,)
    Returns score shape (n_cells,) with NaN where undefined (edges).
    """
    n = power.size
    score = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        left_start = i - n_guard - n_train
        left_end = i - n_guard
        right_start = i + n_guard + 1
        right_end = i + n_guard + 1 + n_train

        if left_start < 0 or right_end > n:
            continue

        train_cells = np.concatenate([power[left_start:left_end], power[right_start:right_end]])
        mu = np.mean(train_cells) + 1e-12
        score[i] = power[i] / mu

    return score


def threshold_for_pfa(scores_noise_only: np.ndarray, pfa_target: float) -> float:
    """
    Pick threshold such that P(score > thr) ~= pfa_target on noise-only samples.
    """
    s = scores_noise_only[np.isfinite(scores_noise_only)]
    if s.size == 0:
        raise ValueError("No finite CFAR scores for thresholding.")
    # quantile: P(score <= thr) = 1 - pfa
    thr = float(np.quantile(s, 1.0 - pfa_target))
    return thr


def apply_threshold(score: np.ndarray, thr: float) -> np.ndarray:
    return (score > thr).astype(np.int32)
