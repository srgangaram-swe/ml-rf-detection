from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

from .config import Config
from .simulate import generate_trial


@dataclass(frozen=True)
class ExampleCondition:
    name: str
    snr_db: float
    interference_db: float


@dataclass(frozen=True)
class ExampleTrial:
    condition: ExampleCondition
    x: np.ndarray
    y: np.ndarray
    seed: int
    source: str
    trial_id: int | None = None
    target_center: int | None = None


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _nearest_value(values: list[float], target: float) -> float:
    arr = np.asarray(values, dtype=float)
    return float(arr[np.argmin(np.abs(arr - target))])


def _slugify(text: str) -> str:
    return text.lower().replace(" ", "_")


def _default_conditions(cfg: Config) -> list[ExampleCondition]:
    snrs = sorted(map(float, cfg.get("sweep.snr_db", [])))
    interfs = sorted(map(float, cfg.get("sweep.interference_db", [])))
    if not snrs or not interfs:
        raise ValueError("Time-frequency analysis requires sweep.snr_db and sweep.interference_db")

    mid_snr = _nearest_value(snrs, float(np.median(snrs)))
    mid_interf = _nearest_value(interfs, float(np.median(interfs)))
    return [
        ExampleCondition(name="easy", snr_db=max(snrs), interference_db=min(interfs)),
        ExampleCondition(name="mid", snr_db=mid_snr, interference_db=mid_interf),
        ExampleCondition(name="hard", snr_db=min(snrs), interference_db=max(interfs)),
    ]


def _configured_conditions(cfg: Config) -> list[ExampleCondition]:
    raw = cfg.get("analysis.time_frequency.example_conditions")
    if not raw:
        return _default_conditions(cfg)

    conditions = []
    for i, item in enumerate(raw):
        conditions.append(
            ExampleCondition(
                name=str(item.get("name", f"condition_{i + 1}")),
                snr_db=float(item["snr_db"]),
                interference_db=float(item["interference_db"]),
            )
        )
    return conditions


def _condition_seed(base_seed: int, condition: ExampleCondition, attempt: int) -> int:
    key = f"{condition.name}|{condition.snr_db}|{condition.interference_db}|{attempt}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    offset = int.from_bytes(digest, byteorder="little", signed=False)
    return int((base_seed + offset) % np.iinfo(np.uint64).max)


def _simulate_example_trial(cfg: Config, condition: ExampleCondition, max_attempts: int) -> ExampleTrial:
    sim = cfg.get("simulation")
    if sim is None:
        raise ValueError("Time-frequency analysis requires a simulation section in the config")

    base_seed = int(cfg.get("seed", 0))
    last_example: ExampleTrial | None = None
    for attempt in range(max_attempts):
        seed_i = _condition_seed(base_seed, condition, attempt)
        rng = np.random.default_rng(seed_i)
        x, y, meta = generate_trial(
            rng=rng,
            n_cells=int(sim["n_cells"]),
            p_target=float(sim["p_target"]),
            noise_sigma=float(sim["noise"]["sigma"]),
            snr_db=condition.snr_db,
            interference_db=condition.interference_db,
            target_peak_amp=float(sim["target"]["peak_amp"]),
            target_width_sigma_cells=float(sim["target"]["width_sigma_cells"]),
            interference_type=str(sim["interference"]["type"]),
            burst_prob=float(sim["interference"]["burst_prob"]),
            tone_cycles=float(sim["interference"]["tone_cycles"]),
        )
        last_example = ExampleTrial(
            condition=condition,
            x=x,
            y=y,
            seed=seed_i,
            source="deterministic_resimulation",
            target_center=meta.get("target_center"),
        )
        if np.any(y):
            return last_example

    if last_example is None:
        raise RuntimeError("Failed to simulate any example trial")
    return last_example


def _select_examples_from_trials(
    trials: Iterable[tuple[np.ndarray, np.ndarray, dict]],
    conditions: list[ExampleCondition],
) -> list[ExampleTrial]:
    trials_list = list(trials)
    examples = []

    for condition in conditions:
        matches = [
            (x, y, meta)
            for (x, y, meta) in trials_list
            if float(meta["snr_db"]) == float(condition.snr_db)
            and float(meta["interference_db"]) == float(condition.interference_db)
        ]
        if not matches:
            raise ValueError(
                f"No simulated trials found for condition SNR={condition.snr_db:g}, "
                f"interference={condition.interference_db:g}"
            )

        target_matches = [trial for trial in matches if bool(trial[2].get("target_present", False))]
        chosen_x, chosen_y, chosen_meta = min(
            target_matches or matches,
            key=lambda item: int(item[2].get("trial_id", np.iinfo(np.int64).max)),
        )

        examples.append(
            ExampleTrial(
                condition=condition,
                x=np.asarray(chosen_x),
                y=np.asarray(chosen_y),
                seed=int(chosen_meta.get("trial_seed", 0)),
                source="full_pipeline_trial_cache",
                trial_id=int(chosen_meta.get("trial_id")) if "trial_id" in chosen_meta else None,
                target_center=chosen_meta.get("target_center"),
            )
        )

    return examples


def _cache_paths(out_dir: Path) -> tuple[Path, Path]:
    return out_dir / "example_trials.npz", out_dir / "time_frequency_examples.csv"


def _save_example_cache(out_dir: Path, examples: list[ExampleTrial]) -> None:
    cache_path, _ = _cache_paths(out_dir)
    arrays: dict[str, np.ndarray] = {}
    for example in examples:
        slug = _slugify(example.condition.name)
        arrays[f"{slug}__x_real"] = np.asarray(example.x.real, dtype=np.float64)
        arrays[f"{slug}__x_imag"] = np.asarray(example.x.imag, dtype=np.float64)
        arrays[f"{slug}__y"] = np.asarray(example.y, dtype=np.int8)
    np.savez_compressed(cache_path, **arrays)


def _conditions_match(metadata_df: pd.DataFrame, conditions: list[ExampleCondition]) -> bool:
    expected = sorted((c.name, float(c.snr_db), float(c.interference_db)) for c in conditions)
    actual = sorted(
        (
            str(row["name"]),
            float(row["snr_db"]),
            float(row["interference_db"]),
        )
        for _, row in metadata_df.iterrows()
    )
    return actual == expected


def _load_examples_from_cache(out_dir: Path, conditions: list[ExampleCondition]) -> list[ExampleTrial] | None:
    cache_path, metadata_path = _cache_paths(out_dir)
    if not cache_path.exists() or not metadata_path.exists():
        return None

    metadata_df = pd.read_csv(metadata_path)
    if not _conditions_match(metadata_df, conditions):
        return None

    data = np.load(cache_path)
    metadata_rows = {str(row["name"]): row for _, row in metadata_df.iterrows()}
    examples = []
    for condition in conditions:
        slug = _slugify(condition.name)
        try:
            x = data[f"{slug}__x_real"] + 1j * data[f"{slug}__x_imag"]
            y = data[f"{slug}__y"]
        except KeyError:
            return None

        row = metadata_rows[condition.name]
        trial_id = None if pd.isna(row.get("trial_id")) else int(row["trial_id"])
        target_center = None if pd.isna(row.get("target_center")) else int(row["target_center"])
        examples.append(
            ExampleTrial(
                condition=condition,
                x=x,
                y=y,
                seed=int(row["seed"]),
                source=str(row.get("source", "cached_examples")),
                trial_id=trial_id,
                target_center=target_center,
            )
        )
    return examples


def _fft_db(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    spec = np.fft.fftshift(np.fft.fft(x))
    freq = np.fft.fftshift(np.fft.fftfreq(len(x), d=1.0))
    mag_db = 20.0 * np.log10(np.abs(spec) + 1e-12)
    return freq, mag_db


def _spectrogram_db(x: np.ndarray, nperseg: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f, t, sxx = signal.spectrogram(
        x,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        return_onesided=False,
        scaling="density",
        mode="magnitude",
    )
    f = np.fft.fftshift(f)
    sxx = np.fft.fftshift(sxx, axes=0)
    sxx_db = 20.0 * np.log10(np.abs(sxx) + 1e-12)
    return f, t, sxx_db


def _ricker_wavelet(points: int, scale: float) -> np.ndarray:
    x = np.arange(points, dtype=float) - (points - 1.0) / 2.0
    xs = x / max(scale, 1e-12)
    coeff = 2.0 / (np.sqrt(3.0 * scale) * np.pi ** 0.25)
    return coeff * (1.0 - xs**2) * np.exp(-0.5 * xs**2)


def _cwt_ricker(power: np.ndarray, scales: np.ndarray) -> np.ndarray:
    coeffs = []
    for scale in scales:
        half_width = int(max(8, np.ceil(6.0 * scale)))
        wavelet = _ricker_wavelet(2 * half_width + 1, float(scale))
        coeffs.append(signal.fftconvolve(power, wavelet[::-1], mode="same"))
    return np.asarray(coeffs)


def _target_bounds(y: np.ndarray) -> tuple[int, int] | None:
    idx = np.flatnonzero(y)
    if idx.size == 0:
        return None
    return int(idx[0]), int(idx[-1])


def _add_target_overlay(ax: plt.Axes, bounds: tuple[int, int] | None, label_y: float | None = None) -> None:
    if bounds is None:
        return
    ax.axvspan(bounds[0], bounds[1], color="tab:red", alpha=0.14)
    if label_y is not None:
        ax.text(bounds[0], label_y, "target support", color="tab:red")


def _save_summary_plot(
    example: ExampleTrial,
    summary_path: Path,
    spectrogram_nperseg: int,
    scales: np.ndarray,
) -> tuple[int | None, int | None]:
    power = np.abs(example.x) ** 2
    bounds = _target_bounds(example.y)
    freq, fft_mag_db = _fft_db(example.x)
    f_spec, t_spec, spectrogram_db = _spectrogram_db(example.x, nperseg=min(spectrogram_nperseg, len(example.x)))
    cwt_db = 20.0 * np.log10(np.abs(_cwt_ricker(power, scales)) + 1e-12)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].plot(np.arange(len(power)), power, color="tab:blue", lw=1.2)
    axes[0, 0].set_xlabel("Range Bin")
    axes[0, 0].set_ylabel("Power")
    axes[0, 0].grid(True, alpha=0.25)
    _add_target_overlay(
        axes[0, 0],
        bounds,
        label_y=float(power.max() * 0.92) if power.size else None,
    )
    axes[0, 0].set_title("Power trace")

    axes[0, 1].plot(freq, fft_mag_db, color="tab:orange", lw=1.1)
    axes[0, 1].set_xlabel("Normalized Frequency")
    axes[0, 1].set_ylabel("Magnitude (dB)")
    axes[0, 1].grid(True, alpha=0.25)
    axes[0, 1].set_title("Global FFT magnitude")

    spec_extent = [
        float(t_spec.min()) if t_spec.size else 0.0,
        float(t_spec.max()) if t_spec.size else 0.0,
        float(f_spec.min()),
        float(f_spec.max()),
    ]
    im1 = axes[1, 0].imshow(
        spectrogram_db,
        aspect="auto",
        origin="lower",
        extent=spec_extent,
        cmap="magma",
    )
    axes[1, 0].set_xlabel("Window Index")
    axes[1, 0].set_ylabel("Normalized Frequency")
    axes[1, 0].set_title("Spectrogram")
    plt.colorbar(im1, ax=axes[1, 0], label="Magnitude (dB)")

    im2 = axes[1, 1].imshow(
        cwt_db,
        aspect="auto",
        origin="lower",
        extent=[0.0, float(len(power) - 1), float(scales[0]), float(scales[-1])],
        cmap="viridis",
    )
    axes[1, 1].set_xlabel("Range Bin")
    axes[1, 1].set_ylabel("Wavelet Scale")
    axes[1, 1].set_title("Wavelet scalogram")
    if bounds is not None:
        axes[1, 1].axvspan(bounds[0], bounds[1], color="tab:red", alpha=0.12)
    plt.colorbar(im2, ax=axes[1, 1], label="Magnitude (dB)")

    source_label = example.source.replace("_", " ")
    fig.suptitle(
        f"{example.condition.name}: SNR={example.condition.snr_db:g} dB, "
        f"Interference={example.condition.interference_db:g} dB, "
        f"seed={example.seed}, source={source_label}",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(summary_path, dpi=170, bbox_inches="tight")
    plt.close(fig)

    if bounds is None:
        return None, None
    return bounds


def _save_spectrogram_plot(example: ExampleTrial, spectrogram_path: Path, spectrogram_nperseg: int) -> None:
    f_spec, t_spec, spectrogram_db = _spectrogram_db(example.x, nperseg=min(spectrogram_nperseg, len(example.x)))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    spec_extent = [
        float(t_spec.min()) if t_spec.size else 0.0,
        float(t_spec.max()) if t_spec.size else 0.0,
        float(f_spec.min()),
        float(f_spec.max()),
    ]
    im = ax.imshow(
        spectrogram_db,
        aspect="auto",
        origin="lower",
        extent=spec_extent,
        cmap="magma",
    )
    ax.set_xlabel("Window Index")
    ax.set_ylabel("Normalized Frequency")
    ax.set_title(
        f"Spectrogram: {example.condition.name} "
        f"(SNR={example.condition.snr_db:g} dB, Interference={example.condition.interference_db:g} dB)"
    )
    fig.colorbar(im, ax=ax, label="Magnitude (dB)")
    fig.tight_layout()
    fig.savefig(spectrogram_path, dpi=170)
    plt.close(fig)


def save_time_frequency_analysis(
    cfg: Config,
    outputs_root: Path,
    trials: list[tuple[np.ndarray, np.ndarray, dict]] | None = None,
) -> None:
    if not bool(cfg.get("analysis.time_frequency.enabled", True)):
        return

    out_dir = outputs_root / "eda_enhanced" / "time_frequency"
    _ensure_dir(out_dir)

    conditions = _configured_conditions(cfg)
    max_attempts = int(cfg.get("analysis.time_frequency.max_attempts", 32))
    spectrogram_nperseg = int(cfg.get("analysis.time_frequency.spectrogram_nperseg", 32))
    scales = cfg.get("analysis.time_frequency.wavelet_scales", [2, 4, 8, 16, 32])
    scales_arr = np.asarray(scales, dtype=float)
    if scales_arr.ndim != 1 or scales_arr.size == 0:
        raise ValueError("analysis.time_frequency.wavelet_scales must be a non-empty 1D list")

    if trials is not None:
        examples = _select_examples_from_trials(trials, conditions)
        _save_example_cache(out_dir, examples)
    else:
        examples = _load_examples_from_cache(out_dir, conditions)
        if examples is None:
            examples = [_simulate_example_trial(cfg, condition, max_attempts=max_attempts) for condition in conditions]
            _save_example_cache(out_dir, examples)

    metadata_rows = []
    for example in examples:
        slug = _slugify(example.condition.name)
        summary_path = out_dir / (
            f"{slug}_snr_{example.condition.snr_db:g}_interf_{example.condition.interference_db:g}_time_frequency.png"
        )
        spectrogram_path = out_dir / (
            f"{slug}_snr_{example.condition.snr_db:g}_interf_{example.condition.interference_db:g}_spectrogram.png"
        )
        target_bin_start, target_bin_end = _save_summary_plot(
            example=example,
            summary_path=summary_path,
            spectrogram_nperseg=spectrogram_nperseg,
            scales=scales_arr,
        )
        _save_spectrogram_plot(
            example=example,
            spectrogram_path=spectrogram_path,
            spectrogram_nperseg=spectrogram_nperseg,
        )

        metadata_rows.append(
            {
                "name": example.condition.name,
                "snr_db": example.condition.snr_db,
                "interference_db": example.condition.interference_db,
                "seed": int(example.seed),
                "source": example.source,
                "trial_id": example.trial_id,
                "target_center": example.target_center,
                "target_present": bool(np.any(example.y)),
                "target_bin_start": target_bin_start,
                "target_bin_end": target_bin_end,
                "summary_plot_path": summary_path.name,
                "spectrogram_plot_path": spectrogram_path.name,
            }
        )

    pd.DataFrame(metadata_rows).to_csv(out_dir / "time_frequency_examples.csv", index=False)
    (out_dir / "README.txt").write_text(
        "Time-frequency diagnostics generated for representative conditions.\n"
        "Each condition includes an explicit spectrogram plus a summary panel with power trace, FFT magnitude, and wavelet scalogram.\n"
        "If available, plots are built from cached examples selected from the actual pipeline run; otherwise deterministic re-simulation is used.\n",
        encoding="utf-8",
    )
