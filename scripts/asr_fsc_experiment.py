from __future__ import annotations

import json
import os
import re
import resource
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import typer
from tqdm import tqdm
import librosa
from faster_whisper import WhisperModel

from phonocommand.calibration import (
    calibrate_thresholds,
    evaluate_threshold,
)

APP = typer.Typer(
    pretty_exceptions_show_locals=False,
    help="ASR baseline experiment for PhonoCommand on FSC.",
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "fsc" / "asr"
FSC_COMMANDS_PATH = PROJECT_ROOT / "outputs" / "fsc" / "commands.json"
FSC_DATASET_PATH = DATA_ROOT / "datasets" / "fsc" / "dataset" / "fluent_speech_commands_dataset"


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


DEFAULT_K = 8
KNOWN_POOL_SIZE = 200
FSC_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "fsc"
COMMAND_BANK_ROOT = FSC_OUTPUT_ROOT / "command_banks"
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


def command_bank_path(k: int) -> Path:
    """Returns the path to the command bank for a given k."""
    return COMMAND_BANK_ROOT / k_slug(k) / "commands.json"


def runtime_slug(device: str, compute_type: str) -> str:
    """Creates a slug for the runtime configuration."""
    return f"{device.lower()}_{compute_type.lower()}"


def asr_output_dir(
    model_name: str,
    device: str,
    compute_type: str,
    k: int,
) -> Path:
    """Returns the output directory for ASR experiments for a given model, runtime, and k."""
    slug = runtime_slug(device, compute_type)
    return OUTPUT_ROOT / model_slug(model_name) / slug / k_slug(k)


def load_command_bank(commands_file: Path, expected_k: int) -> list[str]:
    """Loads and validates a command bank from a JSON file."""
    expected_k = validate_k(expected_k)

    if not commands_file.exists():
        raise FileNotFoundError(
            f"Command bank file not found at: {commands_file}. "
            f"Please run 'python scripts/fsc_experiment.py score-valid --k {expected_k}' to generate it."
        )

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

    print(f"Creating new fixed phrase split at {FIXED_SPLIT_MANIFEST}...")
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
    print("Fixed phrase split created successfully.")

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


def normalize_text(text: str) -> str:
    """
    Normalizes text by lowercasing, removing punctuation, and collapsing whitespace.
    """
    if not text:
        return ""
    # Lowercase
    text = text.lower()
    # Replace punctuation with spaces
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    # Collapse multiple spaces into one
    text = re.sub(r"\s+", " ", text)
    # Remove leading/trailing whitespace
    return text.strip()


def levenshtein_distance(a: str, b: str) -> int:
    """
    Calculates the Levenshtein distance between two strings.
    """
    if len(a) < len(b):
        return levenshtein_distance(b, a)

    if len(b) == 0:
        return len(a)

    previous_row = range(len(b) + 1)
    for i, c1 in enumerate(a):
        current_row = [i + 1]
        for j, c2 in enumerate(b):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def text_similarity(a: str, b: str) -> float:
    """
    Calculates normalized text similarity based on Levenshtein distance.
    The normalization is done on the raw, un-normalized text length.
    """
    norm_a = normalize_text(a)
    norm_b = normalize_text(b)

    max_len = max(len(norm_a), len(norm_b))
    if max_len == 0:
        return 1.0

    distance = levenshtein_distance(norm_a, norm_b)
    return 1.0 - (distance / max_len)


def rank_commands(
    transcript: str, commands: list[str], top_k: int = 2
) -> list[dict[str, Any]]:
    """
    Ranks commands by their similarity to the transcript.
    """
    if not commands:
        raise ValueError("Input 'commands' list cannot be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    scores = [
        {"text": cmd, "score": text_similarity(transcript, cmd)} for cmd in commands
    ]

    # Sort by score descending
    scores.sort(key=lambda x: x["score"], reverse=True)

    return scores[:top_k]

def model_slug(model_name: str) -> str:
    """
    Converts a model name to a safe directory name.
    e.g., 'small.en' -> 'small_en', 'Systran/faster-whisper-small.en' -> 'systran_faster_whisper_small_en'
    """
    slug = model_name.lower()
    slug = re.sub(r"[^a-z0-9]+", "_", slug)
    slug = slug.strip("_")
    return slug


def dataframe_to_calibration_rows(
    df: pd.DataFrame,
) -> list[dict[str, Any]]:
    rows = df.to_dict(orient="records")

    for row in rows:
        sample_type = row.get("sample_type")
        value = row.get("top1_correct")

        if sample_type == "known":
            if pd.isna(value):
                raise ValueError("Known sample has missing top1_correct.")

            if isinstance(value, str):
                normalized = value.strip().lower()
                if normalized not in {"true", "false"}:
                    raise ValueError(f"Invalid top1_correct value: {value}")
                row["top1_correct"] = normalized == "true"
            else:
                row["top1_correct"] = bool(value)
        else:
            row["top1_correct"] = None

        row["top1_score"] = float(row["top1_score"])
        row["margin"] = float(row["margin"])

    return rows


@APP.command()
def score_valid(
    model: str = typer.Option("small.en", help="Name of the faster-whisper model."),
    device: str = typer.Option("cpu", help="Device to run the model on ('cpu', 'cuda')."),
    compute_type: str = typer.Option("int8", help="Compute type for the model."),
    known_limit: int = typer.Option(None, help="Limit the number of known samples."),
    unknown_limit: int = typer.Option(None, help="Limit the number of unknown samples."),
    k: int = typer.Option(DEFAULT_K, "--k", help="Number of commands in the shared command bank."),
):
    """Scores the FSC validation set using an ASR model."""
    k = validate_k(k)
    commands_file = command_bank_path(k)
    output_dir = asr_output_dir(model, device, compute_type, k)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model '{model}' on {device} with compute type {compute_type}...")
    asr_model = WhisperModel(model, device=device, compute_type=compute_type)

    print(f"Loading commands for k={k} from {commands_file}")
    commands = load_command_bank(commands_file, k)
    print(f"Loaded {len(commands)} commands.")

    print("Loading validation data...")
    train_csv_path = FSC_DATASET_PATH / "data" / "train_data.csv"
    valid_df = pd.read_csv(FSC_DATASET_PATH / "data" / "valid_data.csv")

    fixed_split = get_or_create_fixed_phrase_split(train_csv_path)
    partitioned_df = partition_dataframe(valid_df, commands, fixed_split)

    excluded_count = len(partitioned_df[partitioned_df["sample_type"] == "excluded"])
    if excluded_count > 0:
        print(f"Excluding {excluded_count} samples from validation set.")

    df_to_process = partitioned_df[partitioned_df["sample_type"] != "excluded"].copy()

    known_samples = df_to_process[df_to_process["sample_type"] == "known"]
    unknown_samples = df_to_process[df_to_process["sample_type"] == "unknown_speech"]

    if known_limit:
        known_samples = known_samples.sample(n=min(known_limit, len(known_samples)), random_state=42)
    if unknown_limit:
        unknown_samples = unknown_samples.sample(n=min(unknown_limit, len(unknown_samples)), random_state=42)

    samples_to_process = pd.concat([known_samples, unknown_samples])
    print(f"Processing {len(known_samples)} known and {len(unknown_samples)} unknown samples.")

    results = []
    for _, row in tqdm(samples_to_process.iterrows(), total=len(samples_to_process)):
        try:
            audio_path = FSC_DATASET_PATH / row["path"]
            audio, sr = librosa.load(audio_path, sr=16000, mono=True)
            audio_duration_sec = len(audio) / sr

            # Transcription
            start_time = time.monotonic()
            segments, _ = asr_model.transcribe(
                audio,
                language="en",
                beam_size=5,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            transcript = "".join(s.text for s in segments).strip()
            transcription_time_sec = time.monotonic() - start_time

            # Matching
            start_matching_time = time.monotonic()
            normalized_transcript = normalize_text(transcript)
            ranking = rank_commands(normalized_transcript, commands, top_k=2)
            matching_time_sec = time.monotonic() - start_matching_time

            top1 = ranking[0]
            top2 = ranking[1] if len(ranking) > 1 else {"text": None, "score": 0.0}

            total_time_sec = transcription_time_sec + matching_time_sec
            rtf = transcription_time_sec / audio_duration_sec if audio_duration_sec > 0 else 0

            results.append({
                "audio_path": row["path"],
                "sample_type": row["sample_type"],
                "expected_text": row["transcription"],
                "transcript": transcript,
                "normalized_transcript": normalized_transcript,
                "top1_text": top1["text"],
                "top1_score": top1["score"],
                "top2_text": top2["text"],
                "top2_score": top2["score"],
                "margin": top1["score"] - top2["score"],
                "top1_correct": top1["text"] == row["transcription"],
                "exact_match": normalized_transcript == normalize_text(row["transcription"]),
                "audio_duration_sec": audio_duration_sec,
                "transcription_time_sec": transcription_time_sec,
                "matching_time_sec": matching_time_sec,
                "total_time_sec": total_time_sec,
                "rtf": rtf,
            })
        except Exception as e:
            print(f"Warning: Failed to process {row['path']}. Error: {e}")

    scores_path = output_dir / "valid_scores.csv"
    results_df = pd.DataFrame(results)
    results_df.to_csv(scores_path, index=False)
    print(f"Validation scores saved to {scores_path}")


@APP.command()
def calibrate(
    model: str = typer.Option(..., help="Model slug (e.g., 'small_en') to calibrate thresholds for."),
    device: str = typer.Option("cpu", help="Device used during scoring."),
    compute_type: str = typer.Option("int8", help="Compute type used during scoring."),
    max_unknown_far: float = typer.Option(0.01, help="Maximum acceptable False Acceptance Rate for unknown samples."),
    max_known_false_execution: float = typer.Option(0.01, help="Maximum acceptable False Execution Rate for known samples."),
    k: int = typer.Option(DEFAULT_K, "--k", help="Number of commands in the shared command bank."),
):
    """Calibrates rejection thresholds from validation scores."""
    k = validate_k(k)
    commands_file = command_bank_path(k)
    model_output_dir = asr_output_dir(model, device, compute_type, k)
    scores_path = model_output_dir / "valid_scores.csv"

    if not scores_path.is_file():
        raise FileNotFoundError(f"Validation scores not found at {scores_path}. Please run `score-valid --k {k}` first.")

    print(f"Loading validation scores from {scores_path}")
    df = pd.read_csv(scores_path)
    rows = dataframe_to_calibration_rows(df)

    print("Calibrating thresholds...")
    calibration_result = calibrate_thresholds(
        rows,
        max_unknown_far=max_unknown_far,
        max_known_false_execution=max_known_false_execution,
    )

    commands = load_command_bank(commands_file, k)

    output_data = {
        "model": model,
        "device": device,
        "compute_type": compute_type,
        "k": k,
        "num_commands": k,
        "commands": commands,
        "transcription_params": {
            "language": "en",
            "beam_size": 5,
            "vad_filter": False,
            "condition_on_previous_text": False,
        },
        "calibration_params": {
            "max_unknown_far": max_unknown_far,
            "max_known_false_execution": max_known_false_execution,
        },
        "validation_samples": {
            "total": len(df),
            "known": int(df["sample_type"].eq("known").sum()),
            "unknown": int(df["sample_type"].ne("known").sum()),
        },
        "min_score": calibration_result["min_score"],
        "min_margin": calibration_result["min_margin"],
    }

    thresholds_path = model_output_dir / "thresholds.json"
    with thresholds_path.open("w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)
    
    print(f"Thresholds saved to {thresholds_path}")

    # Also save validation metrics
    metrics = evaluate_threshold(
        rows,
        min_score=calibration_result["min_score"],
        min_margin=calibration_result["min_margin"],
    )
    metrics_path = model_output_dir / "valid_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Validation metrics saved to {metrics_path}")


@APP.command()
def evaluate_test(
    model: str = typer.Option("small.en", help="Name of the faster-whisper model."),
    device: str = typer.Option("cpu", help="Device to run the model on ('cpu', 'cuda')."),
    compute_type: str = typer.Option("int8", help="Compute type for the model."),
    known_limit: int = typer.Option(None, help="Limit the number of known samples."),
    unknown_limit: int = typer.Option(None, help="Limit the number of unknown samples."),
    k: int = typer.Option(DEFAULT_K, "--k", help="Number of commands in the shared command bank."),
):
    """Evaluates the ASR model on the FSC test set using calibrated thresholds."""
    k = validate_k(k)
    commands_file = command_bank_path(k)
    model_output_dir = asr_output_dir(model, device, compute_type, k)
    thresholds_path = model_output_dir / "thresholds.json"

    if not thresholds_path.is_file():
        raise FileNotFoundError(f"Thresholds not found at {thresholds_path}. Please run `calibrate --k {k}` first.")

    print(f"Loading shared command bank from {commands_file}")
    commands = load_command_bank(commands_file, k)

    with thresholds_path.open("r", encoding="utf-8") as f:
        thresholds_data = json.load(f)

    # Comprehensive check of threshold metadata
    if thresholds_data.get("model") != model:
        raise ValueError(f"Model mismatch: requested '{model}', but thresholds are for '{thresholds_data.get('model')}'.")
    if thresholds_data.get("device") != device:
        raise ValueError(f"Device mismatch: requested '{device}', but thresholds are for '{thresholds_data.get('device')}'.")
    if thresholds_data.get("compute_type") != compute_type:
        raise ValueError(f"Compute type mismatch: requested '{compute_type}', but thresholds are for '{thresholds_data.get('compute_type')}'.")
    if thresholds_data.get("k") != k:
        raise ValueError(f"K mismatch: requested k={k}, but thresholds file is for k={thresholds_data.get('k')}.")
    if thresholds_data.get("commands") != commands:
        raise ValueError("Command bank mismatch between shared command bank and thresholds file.")
    
    min_score = thresholds_data["min_score"]
    min_margin = thresholds_data["min_margin"]
    
    print(f"Loaded thresholds for k={k}: min_score={min_score}, min_margin={min_margin}")

    print(f"Loading model '{model}' on {device} with compute type {compute_type}...")
    asr_model = WhisperModel(model, device=device, compute_type=compute_type)

    print("Loading test data...")
    train_csv_path = FSC_DATASET_PATH / "data" / "train_data.csv"
    test_df = pd.read_csv(FSC_DATASET_PATH / "data" / "test_data.csv")

    fixed_split = get_or_create_fixed_phrase_split(train_csv_path)
    partitioned_df = partition_dataframe(test_df, commands, fixed_split)

    excluded_count = len(partitioned_df[partitioned_df["sample_type"] == "excluded"])
    if excluded_count > 0:
        print(f"Excluding {excluded_count} samples from test set.")

    df_to_process = partitioned_df[partitioned_df["sample_type"] != "excluded"].copy()
    
    known_samples = df_to_process[df_to_process["sample_type"] == "known"]
    unknown_samples = df_to_process[df_to_process["sample_type"] == "unknown_speech"]

    if known_limit:
        known_samples = known_samples.sample(n=min(known_limit, len(known_samples)), random_state=43) # Test seed
    if unknown_limit:
        unknown_samples = unknown_samples.sample(n=min(unknown_limit, len(unknown_samples)), random_state=43) # Test seed

    samples_to_process = pd.concat([known_samples, unknown_samples])
    print(f"Processing {len(known_samples)} known and {len(unknown_samples)} unknown samples.")

    results = []
    gpu_monitor = PeakGpuMemoryMonitor()
    gpu_monitor.start()
    recognition_start_time = time.perf_counter()
    
    try:
        for _, row in tqdm(samples_to_process.iterrows(), total=len(samples_to_process), desc="Scoring test samples"):
            try:
                audio_path = FSC_DATASET_PATH / row["path"]
                audio, sr = librosa.load(audio_path, sr=16000, mono=True)
                audio_duration_sec = len(audio) / sr

                # This inner timing is kept for detailed per-sample analysis in the CSV
                start_transcription_time = time.monotonic()
                segments, _ = asr_model.transcribe(
                    audio,
                    language="en",
                    beam_size=5,
                    vad_filter=False,
                    condition_on_previous_text=False,
                )
                transcript = "".join(s.text for s in segments).strip()
                transcription_time_sec = time.monotonic() - start_transcription_time

                start_matching_time = time.monotonic()
                normalized_transcript = normalize_text(transcript)
                ranking = rank_commands(normalized_transcript, commands, top_k=2)
                matching_time_sec = time.monotonic() - start_matching_time

                top1 = ranking[0]
                top2 = ranking[1] if len(ranking) > 1 else {"text": None, "score": 0.0}

                total_time_sec = transcription_time_sec + matching_time_sec
                rtf = transcription_time_sec / audio_duration_sec if audio_duration_sec > 0 else 0

                results.append({
                    "audio_path": row["path"],
                    "sample_type": row["sample_type"],
                    "expected_text": row["transcription"],
                    "transcript": transcript,
                    "normalized_transcript": normalized_transcript,
                    "top1_text": top1["text"],
                    "top1_score": top1["score"],
                    "top2_text": top2["text"],
                    "top2_score": top2["score"],
                    "margin": top1["score"] - top2["score"],
                    "top1_correct": top1["text"] == row["transcription"],
                    "exact_match": normalized_transcript == normalize_text(row["transcription"]),
                    "audio_duration_sec": audio_duration_sec,
                    "transcription_time_sec": transcription_time_sec,
                    "matching_time_sec": matching_time_sec,
                    "total_time_sec": total_time_sec,
                    "rtf": rtf,
                })
            except Exception as e:
                print(f"Warning: Failed to process {row['path']}. Error: {e}")
    finally:
        total_recognition_time_sec = time.perf_counter() - recognition_start_time
        gpu_monitor.stop()

    scores_path = model_output_dir / "test_scores.csv"
    results_df = pd.DataFrame(results)
    results_df.to_csv(scores_path, index=False)
    print(f"Test scores saved to {scores_path}")

    # Evaluate and save metrics
    test_rows = dataframe_to_calibration_rows(results_df)
    metrics = evaluate_threshold(
        test_rows, min_score=min_score, min_margin=min_margin
    )

    # Add efficiency metrics
    successful_sample_count = len(results)
    if successful_sample_count > 0:
        average_recognition_time_sec = total_recognition_time_sec / successful_sample_count
    else:
        average_recognition_time_sec = None
    
    peak_ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    
    metrics["device"] = device
    metrics["compute_type"] = compute_type
    metrics["average_recognition_time_sec"] = average_recognition_time_sec
    metrics["peak_ram_mb"] = peak_ram_mb
    metrics["peak_vram_mb"] = gpu_monitor.result()

    metrics_path = model_output_dir / "test_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Test metrics with efficiency stats saved to {metrics_path}")


if __name__ == "__main__":
    APP()
