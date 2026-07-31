
import argparse
import json
import logging
import os
import resource
import subprocess
import threading
import time
from collections import Counter
from pathlib import Path

import pandas as pd
from scipy.io import wavfile
from tqdm import tqdm

import hashlib
from typing import Any

from phonocommand import PhonoCommand
from phonocommand.calibration import calibrate_thresholds, evaluate_threshold

# --- Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Suppress verbose logging from underlying libraries
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
logging.getLogger("transformers").setLevel(logging.WARNING)

# --- Efficiency Monitoring ---

class PeakGpuMemoryMonitor:
    """Monitors peak GPU memory usage for the current process in a background thread."""
    def __init__(self, interval: float = 0.1):
        self.pid = os.getpid()
        self.interval = interval
        self.peak_mb = 0.0
        self.has_measurement = False
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._monitor, daemon=True)

    def _monitor(self):
        while not self._stop_event.is_set():
            try:
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-compute-apps=pid,used_memory",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                for line in result.stdout.strip().split("\n"):
                    if not line:
                        continue
                    parts = line.split(", ")
                    if len(parts) == 2 and int(parts[0]) == self.pid:
                        used_memory_mb = float(parts[1])
                        self.peak_mb = max(self.peak_mb, used_memory_mb)
                        self.has_measurement = True
            except (FileNotFoundError, subprocess.CalledProcessError, ValueError):
                # nvidia-smi not found, or other error. Stop monitoring.
                break
            time.sleep(self.interval)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        self._thread.join()

    def result(self) -> float | None:
        return self.peak_mb if self.has_measurement else None


# --- Path Constants ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FSC_DATA_ROOT = PROJECT_ROOT / "data" / "datasets" / "fsc" / "dataset" / "fluent_speech_commands_dataset"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "fsc"

# Legacy K=8 paths retained temporarily for migration only.
COMMANDS_FILE = OUTPUT_ROOT / "commands.json"
VALID_SCORES_FILE = OUTPUT_ROOT / "valid_scores.csv"
TEST_SCORES_FILE = OUTPUT_ROOT / "test_scores.csv"
THRESHOLDS_FILE = OUTPUT_ROOT / "thresholds.json"
VALID_METRICS_FILE = OUTPUT_ROOT / "valid_metrics.json"
TEST_METRICS_FILE = OUTPUT_ROOT / "test_metrics.json"

DEFAULT_K = 8
KNOWN_POOL_SIZE = 200
COMMAND_BANK_ROOT = OUTPUT_ROOT / "command_banks"
PHONOCOMMAND_OUTPUT_ROOT = OUTPUT_ROOT / "phonocommand"
FIXED_SPLIT_MANIFEST = COMMAND_BANK_ROOT / "fixed_phrase_split.json"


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


def validate_device(device: str) -> str:
    """Validates the device string."""
    device = device.lower()
    if device not in ["cpu", "cuda"]:
        raise ValueError(f"Invalid device '{device}'. Must be 'cpu' or 'cuda'.")
    return device


def command_bank_path(k: int) -> Path:
    """Returns the path to the command bank for a given k."""
    return COMMAND_BANK_ROOT / k_slug(k) / "commands.json"


def phonocommand_output_dir(device: str, k: int) -> Path:
    """Returns the output directory for PhonoCommand experiments for a given device and k."""
    device = validate_device(device)
    return PHONOCOMMAND_OUTPUT_ROOT / device / k_slug(k)


def load_command_bank(commands_file: Path, expected_k: int) -> list[str]:
    """Loads and validates a command bank from a JSON file."""
    expected_k = validate_k(expected_k)

    if not commands_file.exists():
        raise FileNotFoundError(f"Command bank file not found at: {commands_file}")

    with open(commands_file, 'r', encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid format in {commands_file}: root should be a dictionary.")

    stored_num_commands = data.get("num_commands")
    if stored_num_commands != expected_k:
        raise ValueError(
            f"Command file {commands_file} has mismatched command count. "
            f"Expected k={expected_k}, but file contains {stored_num_commands} commands."
        )

    commands = data.get("commands")
    if not isinstance(commands, list):
        raise ValueError(f"Invalid format in {commands_file}: 'commands' should be a list.")

    if len(commands) != expected_k:
        raise ValueError(
            f"Command file {commands_file} has inconsistent data. "
            f"Declared num_commands is {expected_k}, but list length is {len(commands)}."
        )

    if not all(isinstance(c, str) and c for c in commands):
        raise ValueError(f"Invalid format in {commands_file}: all commands must be non-empty strings.")

    if len(set(commands)) != len(commands):
        raise ValueError(f"Invalid format in {commands_file}: duplicate commands found.")

    return commands


def _rank_phrases(train_df: pd.DataFrame) -> list[str]:
    """
    Ranks phrases from the training data based on frequency and alphabetical order.
    """
    if "transcription" not in train_df.columns:
        raise ValueError("Column 'transcription' not found in training data.")

    command_counts = train_df["transcription"].value_counts().to_dict()

    # Sort by count (desc), then by name (asc) for deterministic ranking
    ranked_phrases = sorted(
        command_counts.items(),
        key=lambda item: (-item[1], item[0]),
    )
    return [phrase for phrase, _ in ranked_phrases]


def get_or_create_fixed_phrase_split(train_csv_path: Path) -> dict[str, Any]:
    """
    Loads or creates a fixed split of phrases into a known candidate pool and
    a fixed unknown pool. This ensures consistency across all experiments.
    """
    if FIXED_SPLIT_MANIFEST.exists():
        with FIXED_SPLIT_MANIFEST.open("r", encoding="utf-8") as f:
            split_data = json.load(f)
        # Basic validation
        if "known_candidate_phrases" in split_data and "fixed_unknown_phrases" in split_data:
            return split_data

    logging.info(f"Creating new fixed phrase split at {FIXED_SPLIT_MANIFEST}...")
    if not train_csv_path.exists():
        raise FileNotFoundError(
            f"Training data not found at {train_csv_path}. "
            f"Cannot create fixed phrase split."
        )
    train_df = pd.read_csv(train_csv_path)
    ranked_phrases = _rank_phrases(train_df)

    if len(ranked_phrases) <= KNOWN_POOL_SIZE:
        raise ValueError(
            f"Total unique phrases ({len(ranked_phrases)}) is not greater than "
            f"KNOWN_POOL_SIZE ({KNOWN_POOL_SIZE}). Cannot create a fixed unknown set."
        )

    known_candidates = ranked_phrases[:KNOWN_POOL_SIZE]
    fixed_unknowns = ranked_phrases[KNOWN_POOL_SIZE:]

    split_data = {
        "known_pool_size": KNOWN_POOL_SIZE,
        "known_candidate_phrases": known_candidates,
        "fixed_unknown_phrases": fixed_unknowns,
    }

    FIXED_SPLIT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with FIXED_SPLIT_MANIFEST.open("w", encoding="utf-8") as f:
        json.dump(split_data, f, indent=2)
    logging.info("Fixed phrase split created successfully.")

    return split_data


def partition_dataframe(
    df: pd.DataFrame,
    commands: list[str],
    fixed_split: dict[str, Any],
) -> pd.DataFrame:
    """
    Partitions a DataFrame into 'known', 'unknown_speech', and 'excluded' samples.
    """
    known_candidate_phrases = set(fixed_split["known_candidate_phrases"])
    fixed_unknown_phrases = set(fixed_split["fixed_unknown_phrases"])
    command_set = set(commands)

    def get_sample_type(transcription: str) -> str:
        if transcription in command_set:
            return "known"
        if transcription in fixed_unknown_phrases:
            return "unknown_speech"
        if transcription in known_candidate_phrases:
            return "excluded"
        # This case should ideally not be hit if the test/valid data is clean
        # and fully covered by the training phrases. We'll treat them as unknowns.
        return "unknown_speech"

    df["sample_type"] = df["transcription"].apply(get_sample_type)
    return df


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
        try:
            commands = load_command_bank(commands_file, num_commands)
            logging.info(f"Command file is valid and contains {num_commands} commands. Skipping selection.")
            return commands
        except (ValueError, FileNotFoundError) as e:
            raise ValueError(
                f"Error loading command file: {e}. Use --force-select-commands to overwrite."
            ) from e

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
    device: str,
    fixed_split: dict[str, Any],
):
    """Scores a data split (validation or test) and saves the results."""
    logging.info(f"Scoring split from {split_csv_path}...")
    df = pd.read_csv(split_csv_path)
    
    df = partition_dataframe(df, commands, fixed_split)

    excluded_count = len(df[df["sample_type"] == "excluded"])
    if excluded_count > 0:
        logging.info(f"Excluding {excluded_count} samples that are part of the known candidate pool but not in the current K.")

    # Filter out excluded samples before processing
    df_to_process = df[df["sample_type"] != "excluded"].copy()

    known_samples = df_to_process[df_to_process["sample_type"] == "known"]
    unknown_samples = df_to_process[df_to_process["sample_type"] == "unknown_speech"]

    if known_limit is not None:
        known_samples = known_samples.sample(n=min(known_limit, len(known_samples)), random_state=seed)
    if unknown_limit is not None:
        unknown_samples = unknown_samples.sample(n=min(unknown_limit, len(unknown_samples)), random_state=seed)

    sampled_df = pd.concat([known_samples, unknown_samples])
    logging.info(f"Processing {len(sampled_df)} samples ({len(known_samples)} known, {len(unknown_samples)} unknown).")

    cmd_bank = PhonoCommand(commands, rejection=None, device=device)
    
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
    parser_score_valid.add_argument("--k", type=int, default=DEFAULT_K, help="Number of commands in the shared command bank.")
    parser_score_valid.add_argument("--device", type=str, default="cuda", help="Device to run on (cuda or cpu).")

    # --- calibrate command ---
    parser_calibrate = subparsers.add_parser("calibrate", help="Calibrate thresholds using validation scores.")
    parser_calibrate.add_argument("--max-unknown-far", type=float, default=0.01)
    parser_calibrate.add_argument("--max-known-false-execution", type=float, default=0.01)
    parser_calibrate.add_argument("--k", type=int, default=DEFAULT_K, help="Number of commands in the shared command bank.")
    parser_calibrate.add_argument("--device", type=str, default="cuda", help="Device to run on (cuda or cpu).")

    # --- evaluate-test command ---
    parser_evaluate_test = subparsers.add_parser("evaluate-test", help="Evaluate on the test set.")
    parser_evaluate_test.add_argument("--known-limit", type=int, default=None, help="Max known samples (default: all).")
    parser_evaluate_test.add_argument("--unknown-limit", type=int, default=None, help="Max unknown samples (default: all).")
    parser_evaluate_test.add_argument("--k", type=int, default=DEFAULT_K, help="Number of commands in the shared command bank.")
    parser_evaluate_test.add_argument("--device", type=str, default="cuda", help="Device to run on (cuda or cpu).")

    args = parser.parse_args()
    k = validate_k(args.k)
    device = validate_device(args.device)

    if args.command == "score-valid":
        commands_file = command_bank_path(k)
        output_dir = phonocommand_output_dir(device, k)
        valid_scores_file = output_dir / "valid_scores.csv"
        
        output_dir.mkdir(parents=True, exist_ok=True)

        train_csv = FSC_DATA_ROOT / "data" / "train_data.csv"
        valid_csv = FSC_DATA_ROOT / "data" / "valid_data.csv"
        
        fixed_split = get_or_create_fixed_phrase_split(train_csv)

        commands = select_commands(
            train_csv_path=train_csv,
            commands_file=commands_file,
            num_commands=k,
            force=args.force_select_commands,
        )
        score_split(
            split_csv_path=valid_csv,
            commands=commands,
            output_csv_path=valid_scores_file,
            known_limit=args.known_limit,
            unknown_limit=args.unknown_limit,
            seed=42,
            device=device,
            fixed_split=fixed_split,
        )

    elif args.command == "calibrate":
        commands_file = command_bank_path(k)
        output_dir = phonocommand_output_dir(device, k)
        valid_scores_file = output_dir / "valid_scores.csv"
        thresholds_file = output_dir / "thresholds.json"
        valid_metrics_file = output_dir / "valid_metrics.json"

        if not valid_scores_file.exists():
            logging.error(f"{valid_scores_file} not found. Please run 'score-valid --k {k} --device {device}' first.")
            raise SystemExit(1)

        commands = load_command_bank(commands_file, k)

        logging.info(f"Calibrating thresholds for k={k} on device={device} using {valid_scores_file}...")
        df = pd.read_csv(valid_scores_file)
        rows = df.to_dict('records')

        metrics = calibrate_thresholds(
            rows,
            max_unknown_far=args.max_unknown_far,
            max_known_false_execution=args.max_known_false_execution,
        )
        
        threshold_data = {
            "metadata": {
                "description": "Thresholds calibrated on the FSC validation set.",
                "k": k,
                "device": device,
                "num_commands": k,
                "source_commands": str(commands_file),
                "source_scores": str(valid_scores_file),
                "commands": commands,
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
                    "speech_model": "anyspeech/clap-ipa-tiny-speech",
                    "phone_model": "anyspeech/clap-ipa-tiny-phone",
                }
            },
            "thresholds": {
                "min_score": metrics["min_score"],
                "min_margin": metrics["min_margin"],
            }
        }
        
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(thresholds_file, 'w') as f:
            json.dump(threshold_data, f, indent=2)
        logging.info(f"Saved comprehensive thresholds to {thresholds_file}")

        with open(valid_metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2)
        logging.info(f"Saved validation metrics to {valid_metrics_file}")

    elif args.command == "evaluate-test":
        commands_file = command_bank_path(k)
        output_dir = phonocommand_output_dir(device, k)
        thresholds_file = output_dir / "thresholds.json"
        test_scores_file = output_dir / "test_scores.csv"
        test_metrics_file = output_dir / "test_metrics.json"

        if not thresholds_file.exists():
            logging.error(f"{thresholds_file} not found. Run 'calibrate --k {k} --device {device}' first.")
            raise SystemExit(1)

        commands = load_command_bank(commands_file, k)
        
        with open(thresholds_file, 'r') as f:
            threshold_data = json.load(f)
        
        metadata = threshold_data["metadata"]
        if metadata["k"] != k:
            raise ValueError(
                f"K mismatch: requested k={k}, but thresholds file is for k={metadata['k']}."
            )
        if metadata["device"] != device:
            raise ValueError(
                f"Device mismatch: requested device={device}, but thresholds file is for device={metadata['device']}."
            )
        if metadata["commands"] != commands:
            raise ValueError("Command bank mismatch between shared command bank and thresholds file.")

        thresholds = threshold_data["thresholds"]
        logging.info(f"Evaluating test set for k={k} on device={device} with thresholds: {thresholds}")

        # --- Start of inlined score_split logic for evaluate-test ---
        test_csv = FSC_DATA_ROOT / "data" / "test_data.csv"
        train_csv = FSC_DATA_ROOT / "data" / "train_data.csv"
        output_dir.mkdir(parents=True, exist_ok=True)

        fixed_split = get_or_create_fixed_phrase_split(train_csv)

        logging.info(f"Scoring split from {test_csv}...")
        df = pd.read_csv(test_csv)
        df = partition_dataframe(df, commands, fixed_split)

        excluded_count = len(df[df["sample_type"] == "excluded"])
        if excluded_count > 0:
            logging.info(f"Excluding {excluded_count} samples from test set.")
        
        df_to_process = df[df["sample_type"] != "excluded"].copy()

        known_samples = df_to_process[df_to_process["sample_type"] == "known"]
        unknown_samples = df_to_process[df_to_process["sample_type"] == "unknown_speech"]

        if args.known_limit is not None:
            known_samples = known_samples.sample(n=min(args.known_limit, len(known_samples)), random_state=43)
        if args.unknown_limit is not None:
            unknown_samples = unknown_samples.sample(n=min(args.unknown_limit, len(unknown_samples)), random_state=43)

        sampled_df = pd.concat([known_samples, unknown_samples])
        logging.info(f"Processing {len(sampled_df)} samples ({len(known_samples)} known, {len(unknown_samples)} unknown).")

        cmd_bank = PhonoCommand(commands, rejection=None, device=device)
        
        results = []
        failed_count = 0
        
        gpu_monitor = PeakGpuMemoryMonitor()
        gpu_monitor.start()
        recognition_start_time = time.perf_counter()

        try:
            for _, row in tqdm(sampled_df.iterrows(), total=len(sampled_df), desc="Scoring test samples"):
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
        finally:
            total_recognition_time_sec = time.perf_counter() - recognition_start_time
            gpu_monitor.stop()

        if failed_count > 0:
            logging.warning(f"Total failed samples: {failed_count}")

        results_df = pd.DataFrame(results)
        results_df.to_csv(test_scores_file, index=False)
        logging.info(f"Saved {len(results_df)} scores to {test_scores_file}")
        # --- End of inlined score_split logic ---

        # --- Metrics calculation ---
        rows = results_df.to_dict('records')
        test_metrics = evaluate_threshold(
            rows,
            min_score=thresholds["min_score"],
            min_margin=thresholds["min_margin"],
        )

        # Add efficiency metrics
        successful_sample_count = len(results)
        if successful_sample_count > 0:
            average_recognition_time_sec = total_recognition_time_sec / successful_sample_count
        else:
            average_recognition_time_sec = None
        
        peak_ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        
        test_metrics["device"] = device
        test_metrics["average_recognition_time_sec"] = average_recognition_time_sec
        test_metrics["peak_ram_mb"] = peak_ram_mb
        test_metrics["peak_vram_mb"] = gpu_monitor.result()

        with open(test_metrics_file, 'w') as f:
            json.dump(test_metrics, f, indent=2)
        logging.info(f"Saved test metrics with efficiency stats to {test_metrics_file}")


if __name__ == "__main__":
    main()
