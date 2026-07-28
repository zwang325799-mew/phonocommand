import pytest

from phonocommand import MatchStatus
from phonocommand.calibration import (
    calibrate_thresholds,
    decide_status,
    evaluate_threshold,
)


def test_decide_status_low_score_is_no_match():
    status = decide_status(
        top1_score=0.30,
        margin=0.40,
        min_score=0.45,
        min_margin=0.10,
    )

    assert status is MatchStatus.NO_MATCH


def test_decide_status_low_margin_is_ambiguous():
    status = decide_status(
        top1_score=0.80,
        margin=0.04,
        min_score=0.45,
        min_margin=0.10,
    )

    assert status is MatchStatus.AMBIGUOUS


def test_decide_status_valid_match():
    status = decide_status(
        top1_score=0.80,
        margin=0.25,
        min_score=0.45,
        min_margin=0.10,
    )

    assert status is MatchStatus.MATCH


def test_score_threshold_has_priority_over_margin():
    status = decide_status(
        top1_score=0.30,
        margin=0.01,
        min_score=0.45,
        min_margin=0.10,
    )

    assert status is MatchStatus.NO_MATCH


def test_evaluate_threshold_metrics():
    rows = [
        {
            "sample_type": "known",
            "top1_score": 0.80,
            "margin": 0.20,
            "top1_correct": True,
        },
        {
            "sample_type": "known",
            "top1_score": 0.75,
            "margin": 0.20,
            "top1_correct": False,
        },
        {
            "sample_type": "known",
            "top1_score": 0.30,
            "margin": 0.20,
            "top1_correct": True,
        },
        {
            "sample_type": "unknown_speech",
            "top1_score": 0.80,
            "margin": 0.20,
            "top1_correct": None,
        },
        {
            "sample_type": "noise",
            "top1_score": 0.20,
            "margin": 0.01,
            "top1_correct": None,
        },
    ]

    metrics = evaluate_threshold(
        rows,
        min_score=0.50,
        min_margin=0.10,
    )

    assert metrics["known_count"] == 3
    assert metrics["unknown_count"] == 2

    assert metrics["correct_accept_count"] == 1
    assert metrics["known_false_execution_count"] == 1
    assert metrics["known_rejection_count"] == 1

    assert metrics["unknown_false_acceptance_count"] == 1
    assert metrics["unknown_rejection_count"] == 1

    assert metrics["correct_accept_rate"] == pytest.approx(1 / 3)
    assert metrics["known_false_execution_rate"] == pytest.approx(1 / 3)
    assert metrics["known_rejection_rate"] == pytest.approx(1 / 3)

    assert metrics["unknown_false_acceptance_rate"] == pytest.approx(0.5)
    assert metrics["unknown_rejection_rate"] == pytest.approx(0.5)

    assert metrics["coverage"] == pytest.approx(3 / 5)
    assert metrics["overall_correct_rate"] == pytest.approx(2 / 5)


def test_ambiguous_known_sample_counts_as_rejection():
    rows = [
        {
            "sample_type": "known",
            "top1_score": 0.80,
            "margin": 0.02,
            "top1_correct": True,
        },
    ]

    metrics = evaluate_threshold(
        rows,
        min_score=0.40,
        min_margin=0.10,
    )

    assert metrics["correct_accept_count"] == 0
    assert metrics["known_false_execution_count"] == 0
    assert metrics["known_rejection_count"] == 1
    assert metrics["coverage"] == 0.0


def test_unknown_speech_and_noise_share_unknown_metrics():
    rows = [
        {
            "sample_type": "unknown_speech",
            "top1_score": 0.60,
            "margin": 0.20,
            "top1_correct": None,
        },
        {
            "sample_type": "noise",
            "top1_score": 0.20,
            "margin": 0.01,
            "top1_correct": None,
        },
    ]

    metrics = evaluate_threshold(
        rows,
        min_score=0.40,
        min_margin=0.10,
    )

    assert metrics["unknown_count"] == 2
    assert metrics["unknown_false_acceptance_count"] == 1
    assert metrics["unknown_rejection_count"] == 1


def test_calibration_selects_best_feasible_threshold():
    rows = [
        # 正确且可靠的 known
        {
            "sample_type": "known",
            "top1_score": 0.82,
            "margin": 0.25,
            "top1_correct": True,
        },
        {
            "sample_type": "known",
            "top1_score": 0.74,
            "margin": 0.18,
            "top1_correct": True,
        },
        {
            "sample_type": "known",
            "top1_score": 0.46,
            "margin": 0.15,
            "top1_correct": True,
        },
        # top1 错误，必须依靠 margin 拒绝
        {
            "sample_type": "known",
            "top1_score": 0.70,
            "margin": 0.04,
            "top1_correct": False,
        },
        # unknown
        {
            "sample_type": "unknown_speech",
            "top1_score": 0.35,
            "margin": 0.05,
            "top1_correct": None,
        },
        {
            "sample_type": "unknown_speech",
            "top1_score": 0.58,
            "margin": 0.03,
            "top1_correct": None,
        },
        {
            "sample_type": "unknown_speech",
            "top1_score": 0.62,
            "margin": 0.12,
            "top1_correct": None,
        },
        {
            "sample_type": "noise",
            "top1_score": 0.20,
            "margin": 0.02,
            "top1_correct": None,
        },
    ]

    result = calibrate_thresholds(
        rows,
        score_grid=[0.40, 0.45, 0.50, 0.60],
        margin_grid=[0.00, 0.05, 0.10, 0.13, 0.20],
        max_unknown_far=0.0,
        max_known_false_execution=0.0,
    )

    assert result["constraints_satisfied"] is True
    assert result["min_score"] == pytest.approx(0.40)
    assert result["min_margin"] == pytest.approx(0.13)

    assert result["correct_accept_rate"] == pytest.approx(0.75)
    assert result["known_false_execution_rate"] == 0.0
    assert result["unknown_false_acceptance_rate"] == 0.0


def test_calibration_is_deterministic():
    rows = [
        {
            "sample_type": "known",
            "top1_score": 0.80,
            "margin": 0.20,
            "top1_correct": True,
        },
        {
            "sample_type": "unknown_speech",
            "top1_score": 0.40,
            "margin": 0.05,
            "top1_correct": None,
        },
    ]

    kwargs = {
        "score_grid": [0.30, 0.40, 0.50],
        "margin_grid": [0.00, 0.10],
        "max_unknown_far": 0.0,
        "max_known_false_execution": 0.0,
    }

    result_1 = calibrate_thresholds(rows, **kwargs)
    result_2 = calibrate_thresholds(rows, **kwargs)

    assert result_1 == result_2


def test_calibration_fallback_when_constraints_are_impossible():
    rows = [
        {
            "sample_type": "known",
            "top1_score": 0.60,
            "margin": 0.10,
            "top1_correct": True,
        },
        {
            "sample_type": "unknown_speech",
            "top1_score": 0.90,
            "margin": 0.40,
            "top1_correct": None,
        },
    ]

    result = calibrate_thresholds(
        rows,
        score_grid=[0.00, 0.50],
        margin_grid=[0.00, 0.20],
        max_unknown_far=0.0,
        max_known_false_execution=0.0,
    )

    assert result["constraints_satisfied"] is False
    assert result["unknown_false_acceptance_rate"] >= 0.0
    assert result["known_false_execution_rate"] >= 0.0


def test_invalid_sample_type_is_rejected():
    rows = [
        {
            "sample_type": "invalid",
            "top1_score": 0.50,
            "margin": 0.10,
            "top1_correct": None,
        },
    ]

    with pytest.raises(ValueError):
        evaluate_threshold(
            rows,
            min_score=0.40,
            min_margin=0.10,
        )


def test_known_sample_requires_boolean_top1_correct():
    rows = [
        {
            "sample_type": "known",
            "top1_score": 0.50,
            "margin": 0.10,
            "top1_correct": None,
        },
    ]

    with pytest.raises(ValueError):
        evaluate_threshold(
            rows,
            min_score=0.40,
            min_margin=0.10,
        )
