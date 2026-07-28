
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import pandas as pd
import soundfile as sf
from phonocommand import PhonoCommand, RejectionConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate PhonoCommand on a dataset defined by a metadata CSV file."
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "metadata.csv",
        help="Path to the metadata CSV file.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=PROJECT_ROOT / "evaluation_results.csv",
        help="Path to save the detailed evaluation results CSV.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.42,
        help="Absolute similarity threshold for rejection.",
    )
    parser.add_argument(
        "--min-margin",
        type=float,
        default=0.12,
        help="Minimum top-1 minus top-2 score margin for rejection.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of raw candidates to rank.",
    )
    return parser.parse_args()

def build_recognizer(commands: list[str], args: argparse.Namespace) -> PhonoCommand:
    rejection = RejectionConfig(
        min_score=args.min_score,
        min_margin=args.min_margin,
    )
    return PhonoCommand(
        commands=commands,
        rejection=rejection,
    )

def evaluate_dataset(args: argparse.Namespace) -> None:
    metadata = pd.read_csv(args.metadata_path)
    
    # From metadata, get all known commands
    commands = sorted(list(metadata[metadata["is_known"]]["label"].unique()))
    
    recognizer = build_recognizer(commands, args)
    
    output_records = []

    for _, row in metadata.iterrows():
        audio_path = PROJECT_ROOT / row["audio_path"]
        expected_text = row["label"] if pd.notna(row["label"]) else None
        is_known = row["is_known"]

        if not audio_path.is_file():
            print(f"Warning: Missing audio file, skipping: {audio_path}")
            continue

        audio, sample_rate = sf.read(audio_path, dtype="float32", always_2d=False)
        
        # Get raw ranking without rejection
        ranked = recognizer.rank(audio, sample_rate=sample_rate, top_k=args.top_k)
        
        if not ranked:
            print(f"Warning: No candidates returned for {audio_path}")
            continue

        top1 = ranked[0]
        top2 = ranked[1] if len(ranked) > 1 else None
        
        margin = top1.score - top2.score if top2 else float("inf")

        # Perform matching with rejection rules
        result = recognizer.match(audio, sample_rate=sample_rate)
        
        status = result.status.value
        predicted_text = result.text if result.accepted else None
        
        # Determine correctness
        if is_known:
            # For known commands, it's correct if the prediction matches the expected label
            correct = (predicted_text == expected_text)
        else:
            # For unknown commands, it's correct if the system rejects it (no prediction)
            correct = (predicted_text is None)

        record = {
            "audio_path": row["audio_path"],
            "expected_text": expected_text,
            "is_known": is_known,
            "top1_text": top1.text,
            "top1_score": top1.score,
            "top2_text": top2.text if top2 else None,
            "top2_score": top2.score if top2 else None,
            "margin": margin,
            "status": status,
            "predicted_text": predicted_text,
            "correct": correct,
        }
        output_records.append(record)

    # Save results to CSV
    output_df = pd.DataFrame(output_records)
    output_df.to_csv(args.output_path, index=False, quoting=csv.QUOTE_NONNUMERIC)
    print(f"Evaluation results saved to: {args.output_path}")

def main() -> None:
    args = parse_args()
    evaluate_dataset(args)

if __name__ == "__main__":
    main()
