
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate rejection thresholds.")
    parser.add_argument(
        "--results-path",
        type=Path,
        default=PROJECT_ROOT / "evaluation_results.csv",
        help="Path to the detailed evaluation results CSV from evaluate_dataset.py.",
    )
    parser.add_argument(
        "--target-recall",
        type=float,
        default=0.95,
        help="The minimum recall for known commands.",
    )
    return parser.parse_args()

def analyze_metrics(df: pd.DataFrame, min_score: float, min_margin: float) -> dict:
    """
    Analyzes performance metrics for a given set of thresholds without re-running inference.
    """
    # Apply new thresholds to determine match status
    df["predicted_status"] = "MATCH"
    df.loc[df["top1_score"] < min_score, "predicted_status"] = "NO_MATCH"
    df.loc[
        (df["top1_score"] >= min_score) & (df["margin"] < min_margin),
        "predicted_status",
    ] = "AMBIGUOUS"

    df["is_accepted"] = df["predicted_status"] == "MATCH"
    df["final_prediction"] = None
    df.loc[df["is_accepted"], "final_prediction"] = df["top1_text"]

    # --- Subsets for metric calculation ---
    known = df[df["is_known"]]
    unknown = df[~df["is_known"]]

    total_samples = len(df)
    total_known = len(known)
    total_unknown = len(unknown)

    # --- Metric Calculations ---
    # Correctly identified known commands
    correctly_identified_known = known[
        known["final_prediction"] == known["expected_text"]
    ]
    
    # Known commands that were accepted (correctly or incorrectly)
    accepted_known = known[known["is_accepted"]]

    # Unknown commands that were rejected
    rejected_unknown = unknown[~unknown["is_accepted"]]

    # Unknown commands that were accepted (False Acceptances)
    false_acceptances = unknown[unknown["is_accepted"]]

    # Known commands that were accepted but with the wrong label
    false_executions_from_known = accepted_known[
        accepted_known["final_prediction"] != accepted_known["expected_text"]
    ]

    # --- Final Metrics ---
    known_command_recall = (
        len(correctly_identified_known) / total_known if total_known > 0 else 0
    )
    
    # False Execution Rate (FER): (wrongly accepted known + any accepted unknown) / total
    false_executions = len(false_executions_from_known) + len(false_acceptances)
    false_execution_rate = false_executions / total_samples if total_samples > 0 else 0

    return {
        "min_score": min_score,
        "min_margin": min_margin,
        "known_recall": known_command_recall,
        "false_execution_rate": false_execution_rate,
    }

def calibrate(args: argparse.Namespace) -> None:
    if not args.results_path.is_file():
        raise FileNotFoundError(
            f"Results file not found: {args.results_path}. "
            "Please run evaluate_dataset.py first."
        )
    
    df = pd.read_csv(args.results_path)

    # Define the search space for thresholds
    score_thresholds = np.arange(0.0, 1.01, 0.01)
    margin_thresholds = np.arange(0.0, 0.51, 0.01)

    best_params = None
    best_fer = float("inf")

    print(
        f"Scanning for best thresholds with target known-command recall >= {args.target_recall:.0%}"
    )

    all_metrics = []
    for min_score in score_thresholds:
        for min_margin in margin_thresholds:
            metrics = analyze_metrics(df.copy(), min_score, min_margin)
            all_metrics.append(metrics)

    # Find the best parameters based on the criteria
    candidates = [
        m for m in all_metrics if m["known_recall"] >= args.target_recall
    ]

    if not candidates:
        print("Warning: No threshold combination met the target recall.")
        # Fallback: find the one with the highest recall, then lowest FER
        max_recall = max(m["known_recall"] for m in all_metrics)
        candidates = [m for m in all_metrics if m["known_recall"] == max_recall]

    # From the candidates, find the one with the minimum False Execution Rate
    best_metric = min(candidates, key=lambda x: x["false_execution_rate"])

    print("\n--- Optimal Thresholds Found ---")
    print(f"Min Score:    {best_metric['min_score']:.2f}")
    print(f"Min Margin:   {best_metric['min_margin']:.2f}")
    print("--- Corresponding Metrics ---")
    print(f"Known Recall: {best_metric['known_recall']:.2%}")
    print(f"False Exec Rate: {best_metric['false_execution_rate']:.2%}")

def main() -> None:
    args = parse_args()
    calibrate(args)

if __name__ == "__main__":
    main()
