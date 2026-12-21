"""Run the real offline ML/DL training pipeline sequentially (Phases 4 -> 5 -> 6 -> 7).

Requires real open-access PhysioNet datasets already downloaded into `ml/data/raw/`:
  python ml/src/data/download.py --dataset all
"""

from __future__ import annotations

import subprocess
import sys

STEPS = [
    [
        sys.executable,
        "-m",
        "ml.src.data.run_pipeline",
        "--config",
        "ml/configs/data_pipeline.yaml",
        "--check-eicu",
    ],
    [
        sys.executable,
        "-m",
        "ml.src.classical.train_outcome",
        "--config",
        "ml/configs/outcome_model.yaml",
    ],
    [
        sys.executable,
        "-m",
        "ml.src.anomaly.train_isolation_forest",
        "--config",
        "ml/configs/anomaly_model.yaml",
    ],
    [
        sys.executable,
        "-m",
        "dl.src.training.train_lstm",
        "--config",
        "dl/configs/lstm_temporal.yaml",
    ],
]


def main() -> None:
    for cmd in STEPS:
        print(f"\n=== Running: {' '.join(cmd)} ===")
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            print(f"Step failed with exit code {result.returncode}. Stopping.", file=sys.stderr)
            raise SystemExit(result.returncode)
    print("\nAll offline ML/DL training steps completed cleanly.")


if __name__ == "__main__":
    main()
