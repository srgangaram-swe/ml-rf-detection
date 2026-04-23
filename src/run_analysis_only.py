from __future__ import annotations

import argparse
from pathlib import Path

from .config import Config
from .post_analysis import generate_analysis_artifacts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = Config.load(args.config)
    outputs_root = Path(cfg.get("outputs.root", "outputs"))
    generate_analysis_artifacts(cfg, outputs_root)


if __name__ == "__main__":
    main()
