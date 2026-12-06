"""Single entry point for Part B (Shortlisted Tuning, Ensembles, Robustness & Error Analysis).

Automates the Part B workflow:
  0. Single-order DQN refinement (random search + successive halving incl. L2 weight decay,
     3-seed final round, validation-chosen ensemble weights, stress tests)
     -> dqn/part_b_refine.py
  1. Single-order equal Part B tuning of the shortlisted models (Dueling DQN vs D3QN,
     8-config random search, 5 seeds)
     -> d3qn/tune_single_shortlist.py --arch both
  2. Multi-order equal Part B tuning:
     - D3QN (d3qn/d3qn_multi.py --stage B --n-configs 8, --stage C --seeds 5)
     - Dueling DQN (d3qn/tune_dueling_multi.py)
     - 5-model voting teams comparison (d3qn/compare_voting_teams_multi.py --episodes 500)
  3. Robustness, Ablation, Scalability & Error Analysis:
     - d3qn/ensemble_multi.py --episodes 2000
     - d3qn/ablation_multi.py, d3qn/robustness_multi.py, d3qn/error_analysis_multi.py

Usage:
    python run_part_b.py --report-only   # Print saved Part B tables without retraining
    python run_part_b.py --quick         # Fast smoke check of Part B scripts
    python run_part_b.py                 # Run full Part B suite (takes hours)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent


def _require_file(path: Path, hint: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing required Part B artifact: {path}\n  Hint: {hint}")
    return path


def _run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(BASE_DIR), check=True)


def print_report() -> None:
    """Print saved Part B results (reporting clearly if any optional/pending files are not yet generated)."""
    print("=" * 76)
    print("PART B REPORT — SHORTLISTED TUNING, ENSEMBLES & ROBUSTNESS")
    print("=" * 76)

    checks = [
        ("Single-Order DQN Tuning: random search + successive halving, final round over seeds (validation)",
         BASE_DIR / "dqn" / "result" / "part_b_tuning_results.csv", "Run `python dqn/part_b_refine.py`"),
        ("Single-Order DQN Ensemble Weights (validation)", BASE_DIR / "dqn" / "result" / "part_b_ensemble_weights.csv",
         "Run `python dqn/part_b_refine.py`"),
        ("Single-Order DQN Models & Ensemble (test)", BASE_DIR / "dqn" / "result" / "part_b_ensemble_results.csv",
         "Run `python dqn/part_b_refine.py`"),
        ("Single-Order Part B Final Test (Dueling DQN vs D3QN)", BASE_DIR / "d3qn" / "result_single" / "final_test_summary.csv",
         "Run `python d3qn/tune_single_shortlist.py --arch both`"),
        ("Single-Order Part B Paired Bootstrap", BASE_DIR / "d3qn" / "result_single" / "paired.csv",
         "Run `python d3qn/tune_single_shortlist.py --arch both`"),
        ("Multi-Order D3QN Stage C Summary (5 seeds)", BASE_DIR / "d3qn" / "result_multi" / "stageC_summary_mean_std.csv",
         "Run `python d3qn/d3qn_multi.py --stage C --seeds 5`"),
        ("Multi-Order Dueling DQN Summary (5 seeds)", BASE_DIR / "d3qn" / "result_multi" / "dueling_part_b" / "test_summary.csv",
         "Commit or run `python d3qn/tune_dueling_multi.py --summary`"),
        ("Multi-Order 5-Seed Voting Teams (500 trips)", BASE_DIR / "d3qn" / "result_multi" / "voting_teams_500_summary.csv",
         "Run `python d3qn/compare_voting_teams_multi.py --episodes 500`"),
        ("Multi-Order D3QN 2000-Trip Ensemble", BASE_DIR / "d3qn" / "result_multi" / "2000trips_ensemble_summary.csv",
         "Run `python d3qn/ensemble_multi.py --episodes 2000`"),
        ("Supplementary: Hotspot-Avoiding Greedy", BASE_DIR / "d3qn" / "result_multi" / "hotspot_greedy_comparison.csv",
         "Run `python d3qn/supplementary_checks_multi.py`"),
        ("Supplementary: Mixed vs 3-Seed D3QN Team", BASE_DIR / "d3qn" / "result_multi" / "mixed_ensemble_summary.csv",
         "Run `python d3qn/supplementary_checks_multi.py`"),
        ("Supplementary: Failed-Trip Diagnosis", BASE_DIR / "d3qn" / "result_multi" / "failed_trips_diagnosis.csv",
         "Run `python d3qn/supplementary_checks_multi.py`"),
        ("Supplementary: Part A Welch t-Test", BASE_DIR / "d3qn" / "result_multi" / "part_a_welch_test.csv",
         "Run `python d3qn/supplementary_checks_multi.py`"),
    ]
    for title, path, hint in checks:
        print(f"\n[{title}]")
        if path.exists():
            print(pd.read_csv(path).round(3).to_string(index=False))
        else:
            print(f"  [PENDING] Not found at {path.relative_to(BASE_DIR)} -> {hint}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report-only", action="store_true", help="Print saved Part B tables without retraining")
    mode.add_argument("--quick", action="store_true", help="Run quick smoke-test versions of Part B scripts")
    args = parser.parse_args()

    try:
        if args.report_only:
            print_report()
            return

        _require_file(BASE_DIR / "data" / "dataset_clean.csv", "Run `python clean_data.py` first.")
        if args.quick:
            _run([sys.executable, "dqn/part_b_refine.py", "--quick"])
            _run([sys.executable, "d3qn/tune_single_shortlist.py", "--arch", "both", "--quick"])
            _run([sys.executable, "d3qn/d3qn_multi.py", "--quick", "--stage", "B", "--n-configs", "2"])
            _run([sys.executable, "d3qn/d3qn_multi.py", "--quick", "--stage", "C", "--seeds", "2"])
        else:
            _run([sys.executable, "dqn/part_b_refine.py"])
            _run([sys.executable, "d3qn/tune_single_shortlist.py", "--arch", "both"])
            _run([sys.executable, "d3qn/d3qn_multi.py", "--stage", "B", "--n-configs", "8", "--resume"])
            _run([sys.executable, "d3qn/d3qn_multi.py", "--stage", "C", "--seeds", "5", "--resume"])
            for cfg_id in range(1, 9):
                _run([sys.executable, "d3qn/tune_dueling_multi.py", "--config", str(cfg_id)])
            _run([sys.executable, "d3qn/tune_dueling_multi.py", "--select"])
            for seed in range(5):
                _run([sys.executable, "d3qn/tune_dueling_multi.py", "--seed", str(seed)])
            _run([sys.executable, "d3qn/tune_dueling_multi.py", "--summary"])
            _run([sys.executable, "d3qn/compare_voting_teams_multi.py", "--episodes", "500"])
            _run([sys.executable, "d3qn/ensemble_multi.py", "--episodes", "2000"])
            _run([sys.executable, "d3qn/ablation_multi.py"])
            _run([sys.executable, "d3qn/robustness_multi.py"])
            _run([sys.executable, "d3qn/error_analysis_multi.py"])
            _run([sys.executable, "d3qn/supplementary_checks_multi.py"])
            print_report()
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        print(f"[ERROR] Part B failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
