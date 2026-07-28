
import argparse
import json
import logging
import os
from collections import Counter
from pathlib import Path

import pandas as pd
from scipy.io import wavfile
from tqdm import tqdm

from phonocommand import PhonoCommand
from phonocommand.calibration import calibrate_thresholds, evaluate_threshold

# --- Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Suppress verbose logging from underlying libraries
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
logging.getLogger("transformers").setLevel(logging.WARNING)

# --- Path Constants ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FSC_DATA_ROOT = PROJECT_ROOT / "data" / "datasets" / "fsc" / "dataset" / "fluent_speech_commands_dataset"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "fsc"
COMMANDS_FILE = OUTPUT_ROOT / "commands.json"
VALID_SCORES_FILE = OUTPUT_ROOT / "valid_scores.csv"
TEST_SCORES_FILE = OUTPUT_ROOT / "test_scores.csv"
THRESHOLDS_FILE = OUTPUT_ROOT / "thresholds.json"
VALID_METRICS_FILE = OUTPUT_ROOT / "valid_metrics.json"
TEST_METRICS_FILE = OUTPUT_ROOT / "test_metrics.json"

DEFAULT_K = 8
COMMAND_BANK_ROOT = OUTPUT_ROOT / "command_banks"
PHONOCOMMAND_OUTPUT_ROOT = OUTPUT_ROOT / "phonocommand"


# --- K Helpers ---

def validate_k(k: int) -> int:
    """Validates that k is a valid integer >= 2."""
    if not isinstance(k, int) or isinstance(k, bool):
        raise ValueError(f"k must be an integer, but got {type(k).__name__}.")
    if k < 2:
        raise ValueError(f"k must be >= 2, but got {k}.")
    return k


def k_slug(k: int) -> str:
    """Generates a slug for a given k."""
    k = validate_k(k)
    return f"k_{k}"


def command_bank_path(k: int) -> Path:
    """Returns the path to the command bank for a given k."""
    return COMMAND_BANK_ROOT / k_slug(k) / "commands.json"


def phonocommand_output_dir(k: int) -> Path:
    """Returns the output directory for PhonoCommand experiments for a given k."""
    return PHONOCOMMAND_OUTPUT_ROOT / k_slug(k)


# --- Main Functions ---

def select_commands(
    train_csv_path: Path,
    commands_file: Path,
    num_commands: int = DEFAULT_K,
    force: bool = False,
) -> list[str]:
    """Selects the most frequent commands from the training data."""
    num_commands = validate_k(num_commands)

    if not force and commands_file.exists():
        logging.info(f"Attempting to reuse existing command file: {commands_file}")
        with open(commands_file, 'r', encoding="utf-8") as f:
            data = json.load(f)
        
        # Validation
        if not isinstance(data, dict):
            raise ValueError(f"Invalid format in {commands_file}: root should be a dictionary.")
        
        stored_num_commands = data.get("num_commands")
        if stored_num_commands != num_commands:
            raise ValueError(
                f"Command file {commands_file} exists but has mismatched command count. "
                f"Requested k={num_commands}, but file contains {stored_num_commands} commands. "
                "Use --force-select-commands to overwrite."
            )
            
        commands = data.get("commands")
        if not isinstance(commands, list):
            raise ValueError(f"Invalid format in {commands_file}: 'commands' should be a list.")
            
        if len(commands) != num_commands:
            raise ValueError(
                f"Command file {commands_file} has inconsistent data. "
                f"Declared num_commands is {num_commands}, but list length is {len(commands)}."
            )

        if not all(isinstance(c, str) and c for c in commands):
            raise ValueError(f"Invalid format in {commands_file}: all commands must be non-empty strings.")
            
        if len(set(commands)) != len(commands):
            raise ValueError(f"Invalid format in {commands_file}: duplicate commands found.")

        logging.info(f"Command file is valid and contains {num_commands} commands. Skipping selection.")
        return commands

    logging.info(f"Selecting top {num_commands} commands from {train_csv_path}...")
    if not train_csv_path.exists():
        raise FileNotFoundError(f"Training data file not found: {train_csv_path}")
        
    df = pd.read_csv(train_csv_path)
    if "transcription" not in df.columns:
        raise ValueError("Column 'transcription' not found in the training CSV.")

    command_counts = Counter(df["transcription"])
    
    if len(command_counts) < num_commands:
        raise ValueError(
            f"Cannot select {num_commands} commands, only {len(command_counts)} unique transcriptions exist in the training data."
        )

    top_commands = sorted(command_counts.items(), key=lambda item: (-item[1], item[0]))[:num_commands]
    command_list = [cmd for cmd, count in top_commands]

    commands_file.parent.mkdir(parents=True, exist_ok=True)
    with open(commands_file, 'w', encoding="utf-8") as f:
        json.dump({"num_commands": num_commands, "commands": command_list}, f, indent=2)
    
    logging.info(f"Saved {num_commands} commands to {commands_file}")
    return command_list

def score_split(
    split_csv_path: Path,
    commands: list[str],
    output_csv_path: Path,
    known_limit: int | None,
    unknown_limit: int | None,
    seed: int,
):
    """Scores a data split (validation or test) and saves the results."""
    logging.info(f"Scoring split from {split_csv_path}...")
    df = pd.read_csv(split_csv_path)
    
    df["sample_type"] = df["transcription"].apply(lambda x: "known" if x in commands else "unknown_speech")

    known_samples = df[df["sample_type"] == "known"]
    unknown_samples = df[df["sample_type"] == "unknown_speech"]

    if known_limit is not None:
        known_samples = known_samples.sample(n=min(known_limit, len(known_samples)), random_state=seed)
    if unknown_limit is not None:
        unknown_samples = unknown_samples.sample(n=min(unknown_limit, len(unknown_samples)), random_state=seed)

    sampled_df = pd.concat([known_samples, unknown_samples])
    logging.info(f"Processing {len(sampled_df)} samples ({len(known_samples)} known, {len(unknown_samples)} unknown).")

    cmd_bank = PhonoCommand(commands, rejection=None)
    
    results = []
    failed_count = 0
    for _, row in tqdm(sampled_df.iterrows(), total=len(sampled_df), desc="Scoring samples"):
        audio_path = FSC_DATA_ROOT / row["path"]
        try:
            sample_rate, audio_data = wavfile.read(audio_path)
            ranking = cmd_bank.rank(audio_data, sample_rate=sample_rate, top_k=2)
        except Exception as e:
            logging.warning(f"Failed to process {audio_path}: {e}. Skipping sample.")
            failed_count += 1
            continue

        top1 = ranking[0] if len(ranking) > 0 else None
        top2 = ranking[1] if len(ranking) > 1 else None

        margin = (top1.score - top2.score) if top1 and top2 else top1.score if top1 else 0.0

        results.append({
            "audio_path": row["path"],
            "sample_type": row["sample_type"],
            "expected_text": row["transcription"],
            "top1_text": top1.text if top1 else None,
            "top1_score": top1.score if top1 else 0.0,
            "top2_text": top2.text if top2 else None,
            "top2_score": top2.score if top2 else 0.0,
            "margin": margin,
            "top1_correct": top1.text == row["transcription"] if top1 and row["sample_type"] == "known" else None,
        })

    if failed_count > 0:
        logging.warning(f"Total failed samples: {failed_count}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_csv_path, index=False)
    logging.info(f"Saved {len(results_df)} scores to {output_csv_path}")


def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(description="FSC Threshold Calibration and Evaluation Experiment")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- score-valid command ---
    parser_score_valid = subparsers.add_parser("score-valid", help="Score the validation set.")
    parser_score_valid.add_argument("--known-limit", type=int, default=None, help="Max known samples (default: all).")
    parser_score_valid.add_argument("--unknown-limit", type=int, default=None, help="Max unknown samples (default: all).")
    parser_score_valid.add_argument("--force-select-commands", action="store_true", help="Force re-selection of commands.")

    # --- calibrate command ---
    parser_calibrate = subparsers.add_parser("calibrate", help="Calibrate thresholds using validation scores.")
    parser_calibrate.add_argument("--max-unknown-far", type=float, default=0.01)
    parser_calibrate.add_argument("--max-known-false-execution", type=float, default=0.01)

    # --- evaluate-test command ---
    parser_evaluate_test = subparsers.add_parser("evaluate-test", help="Evaluate on the test set.")
    parser_evaluate_test.add_argument("--known-limit", type=int, default=None, help="Max known samples (default: all).")
    parser_evaluate_test.add_argument("--unknown-limit", type=int, default=None, help="Max unknown samples (default: all).")

    args = parser.parse_args()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    if args.command == "score-valid":
        train_csv = FSC_DATA_ROOT / "data" / "train_data.csv"
        valid_csv = FSC_DATA_ROOT / "data" / "valid_data.csv"
        
        commands = select_commands(
            train_csv,
            commands_file=COMMANDS_FILE,
            num_commands=DEFAULT_K,
            force=args.force_select_commands,
        )
        score_split(
            split_csv_path=valid_csv,
            commands=commands,
            output_csv_path=VALID_SCORES_FILE,
            known_limit=args.known_limit,
            unknown_limit=args.unknown_limit,
            seed=42,
        )

    elif args.command == "calibrate":
        if not VALID_SCORES_FILE.exists():
            logging.error(f"{VALID_SCORES_FILE} not found. Please run 'score-valid' first.")
            raise SystemExit(1)
        if not COMMANDS_FILE.exists():
            logging.error(f"{COMMANDS_FILE} not found. Please run 'score-valid' first.")
            raise SystemExit(1)

        logging.info(f"Calibrating thresholds using {VALID_SCORES_FILE}...")
        df = pd.read_csv(VALID_SCORES_FILE)
        rows = df.to_dict('records')
        
        with open(COMMANDS_FILE, 'r') as f:
            command_data = json.load(f)

        metrics = calibrate_thresholds(
            rows,
            max_unknown_far=args.max_unknown_far,
            max_known_false_execution=args.max_known_false_execution,
        )
        
        # Create a comprehensive thresholds file
        threshold_data = {
            "metadata": {
                "description": "Thresholds calibrated on the FSC validation set.",
                "source_commands": str(COMMANDS_FILE),
                "source_scores": str(VALID_SCORES_FILE),
                "num_commands": command_data["num_commands"],
                "commands": command_data["commands"],
                "calibration_parameters": {
                    "max_unknown_far": args.max_unknown_far,
                    "max_known_false_execution": args.max_known_false_execution,
                },
                "validation_set_summary": {
                    "known_samples": metrics["known_count"],
                    "unknown_samples": metrics["unknown_count"],
                    "seed": 42,
                },
                "model_info": {
                    # In a real scenario, this would be dynamically fetched
                    "speech_model": "anyspeech/clap-ipa-tiny-speech",
                    "phone_model": "anyspeech/clap-ipa-tiny-phone",
                }
            },
            "thresholds": {
                "min_score": metrics["min_score"],
                "min_margin": metrics["min_margin"],
            }
        }
        
        with open(THRESHOLDS_FILE, 'w') as f:
            json.dump(threshold_data, f, indent=2)
        logging.info(f"Saved comprehensive thresholds to {THRESHOLDS_FILE}")

        with open(VALID_METRICS_FILE, 'w') as f:
            json.dump(metrics, f, indent=2)
        logging.info(f"Saved validation metrics to {VALID_METRICS_FILE}")

    elif args.command == "evaluate-test":
        if not COMMANDS_FILE.exists() or not THRESHOLDS_FILE.exists():
            logging.error(f"{COMMANDS_FILE} or {THRESHOLDS_FILE} not found. Run 'score-valid' and 'calibrate' first.")
            raise SystemExit(1)

        with open(COMMANDS_FILE, 'r') as f:
            commands = json.load(f)["commands"]
        with open(THRESHOLDS_FILE, 'r') as f:
            threshold_data = json.load(f)
            thresholds = threshold_data["thresholds"]
            
        logging.info(f"Evaluating test set with thresholds: {thresholds}")

        test_csv = FSC_DATA_ROOT / "data" / "test_data.csv"
        
        score_split(
            split_csv_path=test_csv,
            commands=commands,
            output_csv_path=TEST_SCORES_FILE,
            known_limit=args.known_limit,
            unknown_limit=args.unknown_limit,
            seed=43,
        )
        
        df = pd.read_csv(TEST_SCORES_FILE)
        rows = df.to_dict('records')
        
        test_metrics = evaluate_threshold(
            rows,
            min_score=thresholds["min_score"],
            min_margin=thresholds["min_margin"],
        )

        with open(TEST_METRICS_FILE, 'w') as f:
            json.dump(test_metrics, f, indent=2)
        logging.info(f"Saved test metrics to {TEST_METRICS_FILE}")


if __name__ == "__main__":
    main()
