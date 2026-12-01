"""Single entry point for Part A (Untuned Model Comparison & Shortlisting).

Automates the controlled Part A experiments:
  1. Single-order 5-model controlled comparison (Q-Learning, DQN, Double DQN,
     Dueling DQN, D3QN) on identical defaults, 60k-step budget, and 5 seeds
     -> compare/part_a_summary.json
  2. Multi-order 4-model architecture ladder (DQN, Double DQN, Dueling DQN,
     D3QN) on identical defaults, validation trips, and 5 seeds
     -> d3qn/result_multi/ladder_default_summary.csv & ladder_default_paired.csv

Usage:
    python run_part_a.py --report-only   # Print saved Part A tables without retraining
    python run_part_a.py --quick         # Fast smoke check of Part A scripts
    python run_part_a.py                 # Run full Part A suite (takes hours)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent


def _require_file(path: Path, hint: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing required Part A artifact: {path}\n  Hint: {hint}")
    return path


def _run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(BASE_DIR), check=True)


def print_report() -> None:
    """Print saved Part A evidence tables with clear status checks."""
    print("=" * 76)
    print("PART A REPORT — UNTUNED CONTROLLED COMPARISONS (NO HYPERPARAMETER TUNING)")
    print("=" * 76)

    single_json = _require_file(
        BASE_DIR / "compare" / "part_a_summary.json",
        "Run `python -B -m compare.part_a_comparison` to generate single-order Part A results.",
    )
    data = json.loads(single_json.read_text(encoding="utf-8"))
    print(f"\n[1] Single-Order 5-Model Part A (seeds={data.get('seeds')}, steps={data.get('train_steps')})")
    print(f"    Validation winner: {data.get('validation_winner')}")
    print(pd.DataFrame(data["comparison"]).round(3).to_string(index=False))

    ladder_summary = _require_file(
        BASE_DIR / "d3qn" / "result_multi" / "ladder_default_summary.csv",
        "Run `python d3qn/ladder_multi.py --seeds 5` to generate multi-order ladder results.",
    )
    ladder_paired = _require_file(
        BASE_DIR / "d3qn" / "result_multi" / "ladder_default_paired.csv",
        "Run `python d3qn/ladder_multi.py --seeds 5` to generate paired bootstrap intervals.",
    )
    print("\n[2] Multi-Order 4-Variant Architecture Ladder (Validation, Default Settings)")
    print(pd.read_csv(ladder_summary).round(3).to_string(index=False))
    print("\n[3] Multi-Order Paired Bootstrap Intervals (5,000 resamples)")
    print(pd.read_csv(ladder_paired).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report-only", action="store_true", help="Print saved Part A tables without retraining")
    mode.add_argument("--quick", action="store_true", help="Run quick smoke-test versions of Part A scripts")
    args = parser.parse_args()

    try:
        if args.report_only:
            print_report()
            return

        _require_file(BASE_DIR / "data" / "dataset_clean.csv", "Run `python clean_data.py` first.")
        if args.quick:
            _run([sys.executable, "-B", "-m", "compare.part_a_comparison", "--smoke"])
            _run([sys.executable, "d3qn/ladder_multi.py", "--quick", "--seeds", "1"])
        else:
            _run([sys.executable, "-B", "-m", "compare.part_a_comparison"])
            _run([sys.executable, "d3qn/ladder_multi.py", "--seeds", "5"])
            print_report()
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        print(f"[ERROR] Part A failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
