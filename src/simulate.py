from __future__ import annotations
import os
import time
import multiprocessing as mp
import numpy as np
from tqdm import tqdm


def db_to_power(db: float) -> float:
    return 10.0 ** (db / 10.0)


def generate_trial(
    rng: np.random.Generator,
    n_cells: int,
    p_target: float,
    noise_sigma: float,
    snr_db: float,
    interference_db: float,
    target_peak_amp: float,
    target_width_sigma_cells: float,
    interference_type: str = "tone",
    burst_prob: float = 0.05,
    tone_cycles: float = 13.0,
):
    """
    Returns:
      x: complex ndarray shape (n_cells,)
      y: binary labels per cell shape (n_cells,) 1 if target occupies that cell
      meta: dict with trial-level info
    """
    # Complex AWGN
    noise = (noise_sigma / np.sqrt(2.0)) * (rng.standard_normal(n_cells) + 1j * rng.standard_normal(n_cells))
    x = noise.copy()

    # Decide target presence
    target_present = rng.random() < p_target
    y = np.zeros(n_cells, dtype=np.int32)
    target_center = None

    if target_present:
        # Pick center cell away from edges so CFAR windows exist
        center = rng.integers(low=max(32, 0), high=min(n_cells - 32, n_cells))
        target_center = int(center)
        idx = np.arange(n_cells)

        # Target "shape": gaussian across bins; complex random phase
        shape = np.exp(-0.5 * ((idx - center) / target_width_sigma_cells) ** 2)
        phase = np.exp(1j * rng.uniform(0, 2 * np.pi))
        target = target_peak_amp * shape * phase

        # Scale target power relative to noise via SNR
        # Approx: define SNR relative to per-sample noise power (sigma^2)
        noise_power = noise_sigma**2
        desired_target_power = noise_power * db_to_power(snr_db)
        current_power = np.mean(np.abs(target) ** 2) + 1e-12
        target *= np.sqrt(desired_target_power / current_power)

        x += target

        # Label cells near center as target (where shape is meaningful)
        y[shape > 0.25] = 1

    # Interference injection: add structured component with controllable power
    noise_power = noise_sigma**2
    interf_power = noise_power * db_to_power(interference_db)

    if interference_type == "tone":
        # A sinusoidal ripple across range bins (complex)
        idx = np.arange(n_cells)
        tone = np.exp(1j * 2 * np.pi * tone_cycles * idx / n_cells)
        tone *= np.sqrt(interf_power)  # set power
        x += tone
    elif interference_type == "burst":
        # Occasional bursty interference localized in bins
        burst = np.zeros(n_cells, dtype=np.complex128)
        mask = rng.random(n_cells) < burst_prob
        burst[mask] = (rng.standard_normal(mask.sum()) + 1j * rng.standard_normal(mask.sum())) / np.sqrt(2.0)
        # scale
        if mask.any():
            burst *= np.sqrt(interf_power / (np.mean(np.abs(burst[mask]) ** 2) + 1e-12))
        x += burst
    else:
        raise ValueError(f"Unknown interference_type: {interference_type}")

    meta = {
        "snr_db": float(snr_db),
        "interference_db": float(interference_db),
        "target_present": bool(target_present),
        "target_center": target_center,
    }
    return x, y, meta


def _generate_trial_from_seed(args):
    (
        trial_id,
        condition_id,
        seed_i,
        n_cells,
        p_target,
        noise_sigma,
        snr_db,
        interference_db,
        target_peak_amp,
        target_width_sigma_cells,
        interference_type,
        burst_prob,
        tone_cycles,
    ) = args
    rng = np.random.default_rng(seed_i)
    x, y, meta = generate_trial(
        rng=rng,
        n_cells=n_cells,
        p_target=p_target,
        noise_sigma=noise_sigma,
        snr_db=snr_db,
        interference_db=interference_db,
        target_peak_amp=target_peak_amp,
        target_width_sigma_cells=target_width_sigma_cells,
        interference_type=interference_type,
        burst_prob=burst_prob,
        tone_cycles=tone_cycles,
    )
    meta = dict(meta)
    meta["trial_id"] = int(trial_id)
    meta["condition_id"] = int(condition_id)
    meta["trial_seed"] = int(seed_i)
    return x, y, meta


def simulate_conditions(
    seed: int,
    n_trials_per_condition: int,
    n_cells: int,
    p_target: float,
    noise_sigma: float,
    snr_db_values: list[float],
    interference_db_values: list[float],
    target_peak_amp: float,
    target_width_sigma_cells: float,
    interference_type: str,
    burst_prob: float,
    tone_cycles: float,
    n_jobs: int = 1,
    chunksize: int = 100,
):
    t0 = time.time()

    if n_jobs == -1:
        n_jobs = os.cpu_count() or 1
    n_jobs = max(1, int(n_jobs))

    trial_specs = []
    condition_id = 0
    for snr_db in snr_db_values:
        for interf_db in interference_db_values:
            for _ in range(n_trials_per_condition):
                trial_specs.append((condition_id, float(snr_db), float(interf_db)))
            condition_id += 1

    n_trials = len(trial_specs)
    seed_rng = np.random.default_rng(seed)
    trial_seeds = seed_rng.integers(low=0, high=np.iinfo(np.uint64).max, size=n_trials, dtype=np.uint64)

    work = []
    for trial_id, (condition_id, snr_db, interf_db) in enumerate(trial_specs):
        work.append((
            trial_id,
            condition_id,
            int(trial_seeds[trial_id]),
            n_cells,
            p_target,
            noise_sigma,
            snr_db,
            interf_db,
            target_peak_amp,
            target_width_sigma_cells,
            interference_type,
            burst_prob,
            tone_cycles,
        ))

    trials = []
    if n_jobs == 1:
        print(f"[simulate] Starting sequential simulation for {n_trials:,} trials")
        for args in tqdm(work, total=n_trials, desc="Simulating trials"):
            trials.append(_generate_trial_from_seed(args))
    else:
        print(f"[simulate] Multiprocessing enabled: n_jobs={n_jobs}, chunksize={chunksize}")
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_jobs) as pool:
            for trial in tqdm(
                pool.imap(_generate_trial_from_seed, work, chunksize=chunksize),
                total=n_trials,
                desc="Simulating trials (mp)",
            ):
                trials.append(trial)

    dt = time.time() - t0
    print(f"[simulate] Finished {n_trials:,} trials in {dt:.1f}s")
    return trials
