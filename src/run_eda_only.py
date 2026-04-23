from __future__ import annotations

import argparse
from pathlib import Path

from .config import Config
from .eda_enhanced import run_eda_enhanced
from .time_frequency import save_time_frequency_analysis


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = Config.load(args.config)
    outputs_root = Path(cfg.get("outputs.root", "outputs"))
    run_eda_enhanced(outputs_root)
    save_time_frequency_analysis(cfg, outputs_root)


if __name__ == "__main__":
    main()
