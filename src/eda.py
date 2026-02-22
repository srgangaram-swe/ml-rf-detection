from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def save_basic_eda(df: pd.DataFrame, outdir: Path, max_rows: int = 8000):
    outdir.mkdir(parents=True, exist_ok=True)

    # Class balance
    plt.figure()
    df["y"].value_counts().sort_index().plot(kind="bar")
    plt.title("Class balance (0=no target, 1=target)")
    plt.xlabel("y")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(outdir / "class_balance.png", dpi=160)
    plt.close()

    # Feature histograms (lightweight set)
    feats = ["cut_power", "train_mean", "ratio_cut_train_mean", "interference_db", "snr_db"]
    for f in feats:
        plt.figure()
        plt.hist(df[f].to_numpy(), bins=80)
        plt.title(f"Histogram: {f}")
        plt.tight_layout()
        plt.savefig(outdir / f"hist_{f}.png", dpi=160)
        plt.close()

    # Subsample for speed
    dff = df.sample(n=min(len(df), max_rows), random_state=0)

    # Ratio by class
    plt.figure()
    for cls in [0, 1]:
        vals = dff.loc[dff["y"] == cls, "ratio_cut_train_mean"].to_numpy()
        plt.hist(vals, bins=80, alpha=0.6, density=True, label=f"y={cls}")
    plt.legend()
    plt.title("ratio_cut_train_mean distribution by class")
    plt.tight_layout()
    plt.savefig(outdir / "ratio_by_class.png", dpi=160)
    plt.close()
