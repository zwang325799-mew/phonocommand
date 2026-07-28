
from __future__ import annotations

import numpy as np
from typing import List, Dict, Any, Sequence, Mapping, Optional

from .definitions import MatchStatus


def decide_status(
    top1_score: float,
    margin: float,
    min_score: float,
    min_margin: float,
) -> MatchStatus:
    """
    Decides the match status based on the top-1 score and the margin to the second-best candidate.

    Args:
        top1_score: The score of the best matching candidate.
        margin: The difference between the best and second-best scores.
        min_score: The minimum score threshold for a match to be considered.
        min_margin: The minimum margin threshold for a match to be considered unambiguous.

    Returns:
        The determined MatchStatus.
    """
    if top1_score < min_score:
        return MatchStatus.NO_MATCH
    elif margin < min_margin:
        return MatchStatus.AMBIGUOUS
    else:
        return MatchStatus.MATCH


def evaluate_threshold(
    rows: Sequence[Mapping[str, Any]],
    min_score: float,
    min_margin: float,
) -> Dict[str, Any]:
    """
    Evaluates a set of threshold values against a dataset of scored samples.

    Args:
        rows: A sequence of mappings, where each mapping represents a scored sample.
              Required keys: "sample_type", "top1_score", "margin", "top1_correct".
        min_score: The score threshold to evaluate.
        min_margin: The margin threshold to evaluate.

    Returns:
        A dictionary containing detailed performance metrics for the given thresholds.
    """
    known_count = 0
    unknown_count = 0
    correct_accept_count = 0
    known_false_execution_count = 0
    known_rejection_count = 0
    unknown_false_acceptance_count = 0
    unknown_rejection_count = 0

    for row in rows:
        sample_type = row["sample_type"]
        top1_score = row["top1_score"]
        margin = row["margin"]
        top1_correct = row["top1_correct"]

        if sample_type not in ("known", "unknown_speech", "noise"):
            raise ValueError(f"Invalid sample_type: {sample_type}")

        if sample_type == "known" and not isinstance(top1_correct, bool):
            raise ValueError("For 'known' samples, 'top1_correct' must be a boolean.")

        status = decide_status(top1_score, margin, min_score, min_margin)

        if sample_type == "known":
            known_count += 1
            if status == MatchStatus.MATCH:
                if top1_correct:
                    correct_accept_count += 1
                else:
                    known_false_execution_count += 1
            else:  # NO_MATCH or AMBIGUOUS
                known_rejection_count += 1
        else:  # unknown_speech or noise
            unknown_count += 1
            if status == MatchStatus.MATCH:
                unknown_false_acceptance_count += 1
            else:  # NO_MATCH or AMBIGUOUS
                unknown_rejection_count += 1

    total_samples = known_count + unknown_count
    accepted_count = (
        correct_accept_count
        + known_false_execution_count
        + unknown_false_acceptance_count
    )

    return {
        "min_score": min_score,
        "min_margin": min_margin,
        "known_count": known_count,
        "unknown_count": unknown_count,
        "correct_accept_count": correct_accept_count,
        "known_false_execution_count": known_false_execution_count,
        "known_rejection_count": known_rejection_count,
        "unknown_false_acceptance_count": unknown_false_acceptance_count,
        "unknown_rejection_count": unknown_rejection_count,
        "correct_accept_rate": correct_accept_count / known_count if known_count > 0 else 0.0,
        "known_false_execution_rate": known_false_execution_count / known_count if known_count > 0 else 0.0,
        "known_rejection_rate": known_rejection_count / known_count if known_count > 0 else 0.0,
        "unknown_false_acceptance_rate": unknown_false_acceptance_count / unknown_count if unknown_count > 0 else 0.0,
        "unknown_rejection_rate": unknown_rejection_count / unknown_count if unknown_count > 0 else 0.0,
        "coverage": accepted_count / total_samples if total_samples > 0 else 0.0,
        "overall_correct_rate": (correct_accept_count + unknown_rejection_count) / total_samples if total_samples > 0 else 0.0,
    }


def calibrate_thresholds(
    rows: Sequence[Mapping[str, Any]],
    *,
    score_grid: Optional[List[float]] = None,
    margin_grid: Optional[List[float]] = None,
    max_unknown_far: float = 0.01,
    max_known_false_execution: float = 0.01,
) -> Dict[str, Any]:
    """
    Finds the optimal threshold pair (min_score, min_margin) by searching over a grid.

    Args:
        rows: A sequence of scored sample data.
        score_grid: A list of score thresholds to try. Defaults to 0.0-1.0 with step 0.01.
        margin_grid: A list of margin thresholds to try. Defaults to 0.0-0.5 with step 0.01.
        max_unknown_far: The maximum acceptable Unknown False Acceptance Rate.
        max_known_false_execution: The maximum acceptable Known False Execution Rate.

    Returns:
        A dictionary of metrics for the best-performing threshold pair, including whether
        the constraints were satisfied.
    """
    if score_grid is None:
        score_grid = np.arange(0.0, 1.01, 0.01).tolist()
    if margin_grid is None:
        margin_grid = np.arange(0.0, 0.51, 0.01).tolist()

    all_metrics = []
    for min_score in score_grid:
        for min_margin in margin_grid:
            metrics = evaluate_threshold(rows, min_score, min_margin)
            all_metrics.append(metrics)

    feasible_metrics = [
        m for m in all_metrics
        if m["unknown_false_acceptance_rate"] <= max_unknown_far
        and m["known_false_execution_rate"] <= max_known_false_execution
    ]

    if feasible_metrics:
        # Sort by:
        # 1. correct_accept_rate (higher is better)
        # 2. unknown_false_acceptance_rate (lower is better)
        # 3. known_false_execution_rate (lower is better)
        # 4. min_score + min_margin (lower is better)
        # 5. min_score (lower is better)
        # 6. min_margin (lower is better)
        best_metrics = sorted(
            feasible_metrics,
            key=lambda m: (
                -m["correct_accept_rate"],
                m["unknown_false_acceptance_rate"],
                m["known_false_execution_rate"],
                m["min_score"] + m["min_margin"],
                m["min_score"],
                m["min_margin"],
            ),
        )[0]
        best_metrics["constraints_satisfied"] = True
    else:
        # Fallback sorting if no combination meets the constraints
        # 1. unknown_false_acceptance_rate (lower is better)
        # 2. known_false_execution_rate (lower is better)
        # 3. correct_accept_rate (higher is better)
        # 4. min_score + min_margin (lower is better)
        best_metrics = sorted(
            all_metrics,
            key=lambda m: (
                m["unknown_false_acceptance_rate"],
                m["known_false_execution_rate"],
                -m["correct_accept_rate"],
                m["min_score"] + m["min_margin"],
            ),
        )[0]
        best_metrics["constraints_satisfied"] = False

    best_metrics["max_unknown_far"] = max_unknown_far
    best_metrics["max_known_false_execution"] = max_known_false_execution
    
    return best_metrics
