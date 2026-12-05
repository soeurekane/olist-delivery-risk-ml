"""Train and evaluate the Olist delivery-risk model."""
from __future__ import annotations

import argparse
from pathlib import Path

try:
    from .pipeline import run_experiment
except ImportError:  # Running as `python src/train.py`
    from pipeline import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    result = run_experiment(args.data_dir, args.output_dir)
    print("\nChronological split summary")
    print(result.split_summary.to_string(index=False))
    print("\nValidation model selection (ranked by average precision)")
    print(result.validation_comparison.to_string(index=False))
    print(f"\nSelected on validation: {result.selected_model_name}")
    print(f"Validation F1 threshold: {result.selected_threshold:.4f}")
    print("\nUntouched test metrics")
    print(result.test_metrics.to_string(index=False))
    print("\nTest risk deciles (highest risk first)")
    print(result.risk_deciles.to_string(index=False))


if __name__ == "__main__":
    main()
