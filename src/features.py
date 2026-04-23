from __future__ import annotations
import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
import multiprocessing as mp


def build_features_for_trial(
    x: np.ndarray,
    y: np.ndarray,
    trial_id: int,
    trial_seed: int,
    target_present: bool,
    snr_db: float,
    interference_db: float,
    n_train: int,
    n_guard: int,
) -> pd.DataFrame:
    power = np.abs(x) ** 2
    n = power.size

    rows = []
    for i in range(n):
        left_start = i - n_guard - n_train
        left_end = i - n_guard
        right_start = i + n_guard + 1
        right_end = i + n_guard + 1 + n_train
        if left_start < 0 or right_end > n:
            continue

        train_cells = np.concatenate([power[left_start:left_end], power[right_start:right_end]])
        guard_left = power[i - n_guard : i] if n_guard > 0 else np.array([], dtype=float)
        guard_right = power[i + 1 : i + 1 + n_guard] if n_guard > 0 else np.array([], dtype=float)

        train_mean = float(np.mean(train_cells))
        train_med = float(np.median(train_cells))
        train_std = float(np.std(train_cells))
        cut = float(power[i])

        rows.append({
            "trial_id": int(trial_id),
            "trial_seed": int(trial_seed),
            "cut_idx": int(i),
            "target_present": bool(target_present),
            "cut_power": cut,
            "log_cut_power": float(np.log(cut + 1e-12)),
            "train_mean": train_mean,
            "train_median": train_med,
            "train_std": train_std,
            "ratio_cut_train_mean": cut / (train_mean + 1e-12),
            "ratio_cut_train_median": cut / (train_med + 1e-12),
            "guard_mean": float(np.mean(np.concatenate([guard_left, guard_right])) if (guard_left.size + guard_right.size) else 0.0),
            "snr_db": float(snr_db),
            "interference_db": float(interference_db),
            "y": int(y[i]),
        })

    return pd.DataFrame(rows)


# ---- Multiprocessing worker (must be top-level for spawn/pickle) ----
def _trial_to_df(args):
    x, y, meta, n_train, n_guard = args
    return build_features_for_trial(
        x=x, y=y,
        trial_id=meta["trial_id"],
        trial_seed=meta["trial_seed"],
        target_present=meta["target_present"],
        snr_db=meta["snr_db"],
        interference_db=meta["interference_db"],
        n_train=n_train,
        n_guard=n_guard,
    )


def build_dataset_mp(
    trials,
    n_train: int,
    n_guard: int,
    n_jobs: int = -1,
    chunksize: int = 50,
) -> pd.DataFrame:
    """
    Parallel feature extraction across trials.
    """
    t0 = time.time()

    if n_jobs == -1:
        n_jobs = os.cpu_count() or 1
    n_jobs = max(1, int(n_jobs))

    # Prep args so they pickle cleanly
    work = [(x, y, meta, n_train, n_guard) for (x, y, meta) in trials]

    ctx = mp.get_context("spawn")  # macOS-friendly, explicit
    dfs = []

    print(f"[features] Multiprocessing enabled: n_jobs={n_jobs}, chunksize={chunksize}")
    with ctx.Pool(processes=n_jobs) as pool:
        # imap_unordered gives results as they finish (better for progress)
        for df in tqdm(pool.imap_unordered(_trial_to_df, work, chunksize=chunksize),
                       total=len(work),
                       desc="Building features (mp trials)"):
            dfs.append(df)

    out = pd.concat(dfs, ignore_index=True)
    dt = time.time() - t0
    print(f"[features] Built dataset with {len(out):,} rows in {dt:.1f}s")
    return out
