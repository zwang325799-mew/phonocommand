from __future__ import annotations

import json
import re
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

DEFAULT_K = 8
FSC_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "fsc"
COMMAND_BANK_ROOT = FSC_OUTPUT_ROOT / "command_banks"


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


def asr_output_dir(model_name: str, k: int) -> Path:
    """Returns the output directory for ASR experiments for a given model and k."""
    return OUTPUT_ROOT / model_slug(model_name) / k_slug(k)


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
):
    """Scores the FSC validation set using an ASR model."""
    print(f"Loading model '{model}' on {device} with compute type {compute_type}...")
    asr_model = WhisperModel(model, device=device, compute_type=compute_type)

    print(f"Loading commands from {FSC_COMMANDS_PATH}")
    with FSC_COMMANDS_PATH.open("r", encoding="utf-8") as f:
        commands_data = json.load(f)
    commands = commands_data["commands"]
    print(f"Loaded {len(commands)} commands.")

    print("Loading validation data...")
    valid_df = pd.read_csv(FSC_DATASET_PATH / "data" / "valid_data.csv")
    
    known_samples = valid_df[valid_df["transcription"].isin(commands)].copy()
    unknown_samples = valid_df[~valid_df["transcription"].isin(commands)].copy()

    known_samples["sample_type"] = "known"
    unknown_samples["sample_type"] = "unknown_speech"

    if known_limit:
        known_samples = known_samples.sample(n=known_limit, random_state=42)
    if unknown_limit:
        unknown_samples = unknown_samples.sample(n=unknown_limit, random_state=42)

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

    output_dir = OUTPUT_ROOT / model_slug(model)
    output_dir.mkdir(parents=True, exist_ok=True)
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
):
    """Calibrates rejection thresholds from validation scores."""
    slug = model_slug(model)
    model_output_dir = OUTPUT_ROOT / slug
    scores_path = model_output_dir / "valid_scores.csv"

    if not scores_path.is_file():
        raise FileNotFoundError(f"Validation scores not found at {scores_path}. Please run `score-valid` first.")

    print(f"Loading validation scores from {scores_path}")
    df = pd.read_csv(scores_path)
    rows = dataframe_to_calibration_rows(df)

    print("Calibrating thresholds...")
    calibration_result = calibrate_thresholds(
        rows,
        max_unknown_far=max_unknown_far,
        max_known_false_execution=max_known_false_execution,
    )

    with FSC_COMMANDS_PATH.open("r", encoding="utf-8") as f:
        commands_data = json.load(f)

    output_data = {
        "model": model,
        "device": device,
        "compute_type": compute_type,
        "commands": commands_data["commands"],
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
):
    """Evaluates the ASR model on the FSC test set using calibrated thresholds."""
    slug = model_slug(model)
    model_output_dir = OUTPUT_ROOT / slug
    thresholds_path = model_output_dir / "thresholds.json"

    if not thresholds_path.is_file():
        raise FileNotFoundError(f"Thresholds not found at {thresholds_path}. Please run `calibrate` first.")

    with thresholds_path.open("r", encoding="utf-8") as f:
        thresholds_data = json.load(f)
    
    min_score = thresholds_data["min_score"]
    min_margin = thresholds_data["min_margin"]
    commands = thresholds_data["commands"]
    
    print(f"Loaded thresholds: min_score={min_score}, min_margin={min_margin}")

    print(f"Loading model '{model}' on {device} with compute type {compute_type}...")
    asr_model = WhisperModel(model, device=device, compute_type=compute_type)

    print("Loading test data...")
    test_df = pd.read_csv(FSC_DATASET_PATH / "data" / "test_data.csv")
    
    known_samples = test_df[test_df["transcription"].isin(commands)].copy()
    unknown_samples = test_df[~test_df["transcription"].isin(commands)].copy()

    known_samples["sample_type"] = "known"
    unknown_samples["sample_type"] = "unknown_speech"

    if known_limit:
        known_samples = known_samples.sample(n=known_limit, random_state=43) # Test seed
    if unknown_limit:
        unknown_samples = unknown_samples.sample(n=unknown_limit, random_state=43) # Test seed

    samples_to_process = pd.concat([known_samples, unknown_samples])
    print(f"Processing {len(known_samples)} known and {len(unknown_samples)} unknown samples.")

    results = []
    for _, row in tqdm(samples_to_process.iterrows(), total=len(samples_to_process)):
        try:
            audio_path = FSC_DATASET_PATH / row["path"]
            audio, sr = librosa.load(audio_path, sr=16000, mono=True)
            audio_duration_sec = len(audio) / sr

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

    scores_path = model_output_dir / "test_scores.csv"
    results_df = pd.DataFrame(results)
    results_df.to_csv(scores_path, index=False)
    print(f"Test scores saved to {scores_path}")

    # Evaluate and save metrics
    test_rows = dataframe_to_calibration_rows(results_df)
    metrics = evaluate_threshold(
        test_rows, min_score=min_score, min_margin=min_margin
    )
    metrics_path = model_output_dir / "test_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Test metrics saved to {metrics_path}")


if __name__ == "__main__":
    APP()
