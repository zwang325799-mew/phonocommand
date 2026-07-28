from __future__ import annotations

import argparse
from pathlib import Path

import soundfile as sf

from phonocommand import PhonoCommand, RejectionConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = PROJECT_ROOT / "data" / "samples"

# 当前注册的完整命令库。
# scope_look_left.wav 实际说法不同的话，修改这里。
COMMANDS = [
    "go in",
    "go out",
    "stop tracking",
    "scope look left",
]

# None 表示预期系统拒绝，不应该输出任何命令。
TEST_CASES: dict[str, str | None] = {
    "go_in.wav": "go in",
    "scope_look_left.wav": "scope look left",
    "good_morning.wav": None,
    "noise1.wav": None,
}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate PhonoCommand on manually labeled audio samples."
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="Absolute similarity threshold.",
    )
    parser.add_argument(
        "--min-margin",
        type=float,
        default=None,
        help="Minimum top-1 minus top-2 score margin.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of raw candidates to display.",
    )
    return parser.parse_args()

def build_recognizer(args: argparse.Namespace) -> PhonoCommand:
    rejection = None

    if args.min_score is not None or args.min_margin is not None:
        rejection = RejectionConfig(
            min_score=args.min_score,
            min_margin=args.min_margin,
        )

    return PhonoCommand(
        commands=COMMANDS,
        rejection=rejection,
    )

def evaluate_file(
    recognizer: PhonoCommand,
    filename: str,
    expected: str | None,
    top_k: int,
    rejection_enabled: bool,
) -> bool | None:
    audio_path = SAMPLE_DIR / filename

    if not audio_path.is_file():
        raise FileNotFoundError(f"Missing audio file: {audio_path}")

    audio, sample_rate = sf.read(
        audio_path,
        dtype="float32",
        always_2d=False,
    )

    ranked = recognizer.rank(
        audio,
        sample_rate=sample_rate,
        top_k=top_k,
    )

    if not ranked:
        raise RuntimeError(f"No candidates returned for {filename}")

    top1 = ranked[0]
    top2_score = ranked[1].score if len(ranked) >= 2 else None
    margin = (
        top1.score - top2_score
        if top2_score is not None
        else float("inf")
    )

    print()
    print("=" * 72)
    print(f"File:       {filename}")
    print(f"Expected:   {expected if expected is not None else 'REJECT'}")
    print(f"Sample rate:{sample_rate}")
    print()
    print("Raw ranking:")

    for rank_index, candidate in enumerate(ranked, start=1):
        print(
            f"  {rank_index}. "
            f"text={candidate.text!r}, "
            f"matched_text={candidate.matched_text!r}, "
            f"score={candidate.score:.6f}"
        )

    print()
    print(f"Top-1 score: {top1.score:.6f}")
    print(
        "Top-2 score: "
        f"{top2_score:.6f}"
        if top2_score is not None
        else "Top-2 score: N/A"
    )
    print(f"Margin:      {margin:.6f}")

    if not rejection_enabled:
        print("Decision:    RAW ONLY — rejection thresholds not enabled")
        return None

    result = recognizer.match(
        audio,
        sample_rate=sample_rate,
    )

    predicted = result.text if result.accepted else None

    print(f"Status:      {result.status.value}")
    print(
        f"Prediction:  "
        f"{predicted if predicted is not None else 'REJECT'}"
    )
    print(f"Candidate:   {result.candidate_text}")
    print(f"Score:       {result.score:.6f}")
    print(f"Margin:      {result.margin:.6f}")

    passed = predicted == expected
    print(f"Result:      {'PASS' if passed else 'FAIL'}")

    return passed

def main() -> None:
    args = parse_args()
    recognizer = build_recognizer(args)

    rejection_enabled = (
        args.min_score is not None
        or args.min_margin is not None
    )

    passed_count = 0
    evaluated_count = 0

    for filename, expected in TEST_CASES.items():
        passed = evaluate_file(
            recognizer=recognizer,
            filename=filename,
            expected=expected,
            top_k=args.top_k,
            rejection_enabled=rejection_enabled,
        )

        if passed is not None:
            evaluated_count += 1
            passed_count += int(passed)

    print()
    print("=" * 72)

    if rejection_enabled:
        print(
            f"Summary: {passed_count}/{evaluated_count} "
            "samples passed."
        )
    else:
        print(
            "Raw score inspection completed. "
            "Choose thresholds and run again."
        )

if __name__ == "__main__":
    main()
