from __future__ import annotations

import json
import os
import re
import resource
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd
import typer
from tqdm import tqdm
import librosa
from faster_whisper import WhisperModel
from scipy.io import wavfile

from phonocommand import PhonoCommand

APP = typer.Typer(
    pretty_exceptions_show_locals=False,
    help="Hybrid PhonoCommand/ASR experiment for PhonoCommand on FSC.",
)

# --- Path Constants ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"
FSC_DATASET_PATH = DATA_ROOT / "datasets" / "fsc" / "dataset" / "fluent_speech_commands_dataset"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "fsc"

# Input directories from previous experiments
PHONOCOMMAND_INPUT_ROOT = OUTPUT_ROOT / "phonocommand"
ASR_INPUT_ROOT = OUTPUT_ROOT / "asr"
COMMAND_BANK_ROOT = OUTPUT_ROOT / "command_banks"

# Our independent output directory
HYBRID_OUTPUT_ROOT = OUTPUT_ROOT / "hybrid"

DEFAULT_K = 8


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
                break
            time.sleep(self.interval)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        self._thread.join()

    def result(self) -> float | None:
        return self.peak_mb if self.has_measurement else None


# --- Helper Functions (copied from asr_fsc_experiment.py) ---

def validate_k(k: int) -> int:
    if not isinstance(k, int) or isinstance(k, bool):
        raise ValueError(f"k must be an integer, but got {type(k).__name__}.")
    if k < 2:
        raise ValueError(f"k must be >= 2, but got {k}.")
    return k

def k_slug(k: int) -> str:
    k = validate_k(k)
    return f"k_{k}"

def model_slug(model_name: str) -> str:
    slug = model_name.lower()
    slug = re.sub(r"[^a-z0-9]+", "_", slug)
    slug = slug.strip("_")
    return slug

def command_bank_path(k: int) -> Path:
    return COMMAND_BANK_ROOT / k_slug(k) / "commands.json"

def load_command_bank(commands_file: Path, expected_k: int) -> list[str]:
    """Loads and validates a command bank from a JSON file."""
    expected_k = validate_k(expected_k)
    if not commands_file.exists():
        raise FileNotFoundError(f"Command bank file not found at: {commands_file}")
    with open(commands_file, 'r', encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "num_commands" not in data or "commands" not in data:
        raise ValueError(f"Invalid format in {commands_file}")
    if data["num_commands"] != expected_k:
        raise ValueError(f"Mismatched k in {commands_file}: expected {expected_k}, found {data['num_commands']}")
    if len(data["commands"]) != expected_k:
        raise ValueError(f"Mismatched command count in {commands_file}")
    return data["commands"]

def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def levenshtein_distance(a: str, b: str) -> int:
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
    norm_a = normalize_text(a)
    norm_b = normalize_text(b)
    max_len = max(len(norm_a), len(norm_b))
    if max_len == 0:
        return 1.0
    distance = levenshtein_distance(norm_a, norm_b)
    return 1.0 - (distance / max_len)

def rank_asr_commands(transcript: str, commands: list[str], top_k: int = 2) -> list[dict[str, Any]]:
    if not commands:
        raise ValueError("Input 'commands' list cannot be empty.")
    scores = [{"text": cmd, "score": text_similarity(transcript, cmd)} for cmd in commands]
    scores.sort(key=lambda x: x["score"], reverse=True)
    return scores[:top_k]

# --- Data Partitioning Logic ---
FIXED_SPLIT_MANIFEST = COMMAND_BANK_ROOT / "fixed_phrase_split.json"

def get_fixed_phrase_split() -> dict[str, Any]:
    """Loads the existing fixed phrase split manifest."""
    if not FIXED_SPLIT_MANIFEST.exists():
        raise FileNotFoundError(
            f"Fixed phrase split manifest not found at {FIXED_SPLIT_MANIFEST}. "
            "Please run a non-hybrid experiment first to generate it."
        )
    with FIXED_SPLIT_MANIFEST.open("r", encoding="utf-8") as f:
        return json.load(f)

def partition_dataframe(df: pd.DataFrame, commands: list[str], fixed_split: dict[str, Any]) -> pd.DataFrame:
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
        raise ValueError(f"Unclassified transcription found: '{transcription}'")

    df["sample_type"] = df["transcription"].apply(get_sample_type)
    return df

# --- Hybrid-specific Pathing ---

def hybrid_output_dir(
    phono_device: str,
    asr_model: str,
    asr_device: str,
    asr_compute_type: str,
    k: int,
) -> Path:
    """Generates the unique output directory for a hybrid experiment configuration."""
    asr_runtime_slug = f"{model_slug(asr_model)}__{asr_device.lower()}_{asr_compute_type.lower()}"
    config_slug = f"{phono_device.lower()}__{asr_runtime_slug}"
    return HYBRID_OUTPUT_ROOT / config_slug / k_slug(k)


@APP.command()
def evaluate_test(
    k: int = typer.Option(..., "--k", help="Number of commands in the shared command bank."),
    phono_device: str = typer.Option("cuda", help="Device for PhonoCommand ('cpu', 'cuda')."),
    asr_model: str = typer.Option("small.en", help="Name of the faster-whisper model."),
    asr_device: str = typer.Option("cuda", help="Device for ASR model ('cpu', 'cuda')."),
    asr_compute_type: str = typer.Option("int8", help="Compute type for the ASR model."),
    known_limit: int = typer.Option(None, help="Limit the number of known samples."),
    unknown_limit: int = typer.Option(None, help="Limit the number of unknown samples."),
):
    """Evaluates the hybrid system on the FSC test set."""
    k = validate_k(k)
    output_dir = hybrid_output_dir(phono_device, asr_model, asr_device, asr_compute_type, k)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("--- Hybrid Experiment Configuration ---")
    print(f"K: {k}")
    print(f"PhonoCommand Device: {phono_device}")
    print(f"ASR Model: {asr_model}")
    print(f"ASR Device: {asr_device}")
    print(f"ASR Compute Type: {asr_compute_type}")
    print(f"Output Directory: {output_dir}")
    print("------------------------------------")

    # 1. Load and validate command bank
    commands_file = command_bank_path(k)
    print(f"Loading command bank from {commands_file}...")
    commands = load_command_bank(commands_file, k)

    # 2. Load and validate PhonoCommand thresholds
    phono_threshold_path = PHONOCOMMAND_INPUT_ROOT / phono_device / k_slug(k) / "thresholds.json"
    print(f"Loading PhonoCommand thresholds from {phono_threshold_path}...")
    if not phono_threshold_path.exists():
        raise FileNotFoundError(f"PhonoCommand thresholds not found. Run fsc_experiment.py calibrate first.")
    with phono_threshold_path.open("r") as f:
        phono_threshold_data = json.load(f)
    if phono_threshold_data["metadata"]["k"] != k:
        raise ValueError("PhonoCommand threshold K mismatch.")
    if phono_threshold_data["metadata"]["device"] != phono_device:
        raise ValueError("PhonoCommand threshold device mismatch.")
    if phono_threshold_data["metadata"]["commands"] != commands:
        raise ValueError("PhonoCommand threshold command bank mismatch.")

    phono_min_score = phono_threshold_data["thresholds"]["min_score"]
    phono_min_margin = phono_threshold_data["thresholds"]["min_margin"]
    print(f"PhonoCommand thresholds: min_score={phono_min_score}, min_margin={phono_min_margin}")

    # 3. Load and validate ASR thresholds
    asr_threshold_path = ASR_INPUT_ROOT / model_slug(asr_model) / f"{asr_device}_{asr_compute_type}" / k_slug(k) / "thresholds.json"
    print(f"Loading ASR thresholds from {asr_threshold_path}...")
    if not asr_threshold_path.exists():
        raise FileNotFoundError(f"ASR thresholds not found. Run asr_fsc_experiment.py calibrate first.")
    with asr_threshold_path.open("r") as f:
        asr_threshold_data = json.load(f)
    if asr_threshold_data.get("k") != k:
        raise ValueError("ASR threshold K mismatch.")
    if asr_threshold_data.get("model") != asr_model:
        raise ValueError("ASR threshold model mismatch.")
    if asr_threshold_data.get("device") != asr_device:
        raise ValueError("ASR threshold device mismatch.")
    if asr_threshold_data.get("compute_type") != asr_compute_type:
        raise ValueError("ASR threshold compute_type mismatch.")
    if asr_threshold_data.get("commands") != commands:
        raise ValueError("ASR threshold command bank mismatch.")

    asr_min_score = asr_threshold_data["min_score"]
    asr_min_margin = asr_threshold_data["min_margin"]
    print(f"ASR thresholds: min_score={asr_min_score}, min_margin={asr_min_margin}")

    # 4. Load models
    print(f"Loading PhonoCommand on {phono_device}...")
    phono_cmd = PhonoCommand(commands, rejection=None, device=phono_device)

    print(f"Loading ASR model '{asr_model}' on {asr_device}...")
    asr_model_instance = WhisperModel(asr_model, device=asr_device, compute_type=asr_compute_type)

    # 5. Load and partition data
    print("Loading and partitioning test data...")
    test_df = pd.read_csv(FSC_DATASET_PATH / "data" / "test_data.csv")
    fixed_split = get_fixed_phrase_split()
    partitioned_df = partition_dataframe(test_df, commands, fixed_split)
    
    df_to_process = partitioned_df[partitioned_df["sample_type"] != "excluded"].copy()
    
    known_samples = df_to_process[df_to_process["sample_type"] == "known"]
    unknown_samples = df_to_process[df_to_process["sample_type"] == "unknown_speech"]

    if known_limit:
        known_samples = known_samples.sample(n=min(known_limit, len(known_samples)), random_state=43)
    if unknown_limit:
        unknown_samples = unknown_samples.sample(n=min(unknown_limit, len(unknown_samples)), random_state=43)

    samples_to_process = pd.concat([known_samples, unknown_samples])
    print(f"Processing {len(samples_to_process)} samples ({len(known_samples)} known, {len(unknown_samples)} unknown).")

    # 6. Main processing loop
    results = []
    asr_call_count = 0
    
    gpu_monitor = PeakGpuMemoryMonitor()
    gpu_monitor.start()
    total_recognition_time_sec = 0

    try:
        for _, row in tqdm(samples_to_process.iterrows(), total=len(samples_to_process), desc="Evaluating"):
            audio_path = FSC_DATASET_PATH / row["path"]
            sample_rate, audio_data = wavfile.read(audio_path)
            
            # Stage 1: PhonoCommand
            start_time = time.perf_counter()
            phono_ranking = phono_cmd.rank(audio_data, sample_rate=sample_rate, top_k=2)
            phono_time = time.perf_counter() - start_time
            phono_top1 = phono_ranking[0] if phono_ranking else None
            phono_top2 = phono_ranking[1] if len(phono_ranking) > 1 else None
            phono_margin = (phono_top1.score - phono_top2.score) if phono_top1 and phono_top2 else (phono_top1.score if phono_top1 else 0.0)
            
            phono_accepted = phono_top1 and phono_top1.score >= phono_min_score and phono_margin >= phono_min_margin

            if phono_accepted:
                route = "phonocommand"
                final_prediction = phono_top1.text
                final_accepted = True
                asr_called = False
                asr_transcript, asr_top1, asr_score, asr_margin, asr_accepted = None, None, None, None, False
                recognition_time_sec = phono_time
            else:
                # Stage 2: ASR
                asr_called = True
                asr_call_count += 1
                
                audio_float = librosa.load(audio_path, sr=16000, mono=True)[0]
                
                start_asr_time = time.perf_counter()
                segments, _ = asr_model_instance.transcribe(
                    audio_float,
                    language="en",
                    beam_size=5,
                    vad_filter=False,
                    condition_on_previous_text=False,
                )
                asr_transcript = "".join(s.text for s in segments).strip()
                asr_ranking = rank_asr_commands(asr_transcript, commands, top_k=2)
                asr_time = time.perf_counter() - start_asr_time
                recognition_time_sec = phono_time + asr_time
                asr_top1_result = asr_ranking[0] if asr_ranking else None
                asr_top2_result = asr_ranking[1] if len(asr_ranking) > 1 else None

                asr_top1 = asr_top1_result['text'] if asr_top1_result else None
                asr_score = asr_top1_result['score'] if asr_top1_result else 0.0
                asr_margin = (asr_score - asr_top2_result['score']) if asr_top1_result and asr_top2_result else asr_score

                asr_accepted = asr_top1 and asr_score >= asr_min_score and asr_margin >= asr_min_margin

                if asr_accepted:
                    route = "asr"
                    final_prediction = asr_top1
                    final_accepted = True
                else:
                    route = "rejected"
                    final_prediction = "NO_MATCH"
                    final_accepted = False

            total_recognition_time_sec += recognition_time_sec

            final_correct = final_accepted and final_prediction == row["transcription"] if row["sample_type"] == "known" else None

            results.append({
                "audio_path": row["path"], "sample_type": row["sample_type"], "expected_text": row["transcription"],
                "phono_top1": phono_top1.text if phono_top1 else None, "phono_score": phono_top1.score if phono_top1 else 0.0,
                "phono_margin": phono_margin, "phono_accepted": phono_accepted,
                "asr_called": asr_called, "asr_transcript": asr_transcript, "asr_top1": asr_top1,
                "asr_score": asr_score, "asr_margin": asr_margin, "asr_accepted": asr_accepted,
                "route": route, "final_prediction": final_prediction, "final_accepted": final_accepted,
                "final_correct": final_correct, "recognition_time_sec": recognition_time_sec,
            })
    finally:
        gpu_monitor.stop()

    # 7. Save results
    scores_df = pd.DataFrame(results)
    scores_path = output_dir / "test_scores.csv"
    scores_df.to_csv(scores_path, index=False)
    print(f"\nTest scores saved to {scores_path}")

    # 8. Calculate and save metrics
    known_count = len(scores_df[scores_df["sample_type"] == "known"])
    unknown_count = len(scores_df[scores_df["sample_type"] == "unknown_speech"])

    correct_accept_count = scores_df[scores_df["final_correct"] == True].shape[0]
    known_false_execution_count = scores_df[(scores_df["sample_type"] == "known") & (scores_df["final_accepted"] == True) & (scores_df["final_correct"] == False)].shape[0]
    known_rejection_count = scores_df[(scores_df["sample_type"] == "known") & (scores_df["final_accepted"] == False)].shape[0]
    unknown_false_acceptance_count = scores_df[(scores_df["sample_type"] == "unknown_speech") & (scores_df["final_accepted"] == True)].shape[0]
    unknown_rejection_count = scores_df[(scores_df["sample_type"] == "unknown_speech") & (scores_df["final_accepted"] == False)].shape[0]
    
    accepted_count = int(scores_df["final_accepted"].sum())
    coverage = accepted_count / len(scores_df) if len(scores_df) > 0 else 0
    known_coverage = (correct_accept_count + known_false_execution_count) / known_count if known_count > 0 else 0

    phono_direct_accept_count = scores_df[scores_df["route"] == "phonocommand"].shape[0]
    asr_recovered_known_count = scores_df[(scores_df["route"] == "asr") & (scores_df["final_correct"] == True)].shape[0]
    
    correct_accept_rate = correct_accept_count / known_count if known_count > 0 else 0
    total_samples = known_count + unknown_count

    metrics = {
        "overall_accuracy": correct_accept_rate,
        "known_count": known_count, "unknown_count": unknown_count,
        "correct_accept_count": correct_accept_count,
        "known_false_execution_count": known_false_execution_count,
        "known_rejection_count": known_rejection_count,
        "unknown_false_acceptance_count": unknown_false_acceptance_count,
        "unknown_rejection_count": unknown_rejection_count,
        "correct_accept_rate": correct_accept_rate,
        "known_false_execution_rate": known_false_execution_count / known_count if known_count > 0 else 0,
        "known_rejection_rate": known_rejection_count / known_count if known_count > 0 else 0,
        "unknown_false_acceptance_rate": unknown_false_acceptance_count / unknown_count if unknown_count > 0 else 0,
        "unknown_rejection_rate": unknown_rejection_count / unknown_count if unknown_count > 0 else 0,
        "coverage": coverage,
        "known_coverage": known_coverage,
        "overall_correct_rate": (correct_accept_count + unknown_rejection_count) / total_samples if total_samples > 0 else 0.0,
        
        "phono_direct_accept_count": phono_direct_accept_count,
        "phono_direct_accept_rate": phono_direct_accept_count / len(scores_df) if len(scores_df) > 0 else 0,
        "asr_call_count": asr_call_count,
        "asr_invocation_rate": asr_call_count / len(scores_df) if len(scores_df) > 0 else 0,
        "asr_recovered_known_count": asr_recovered_known_count,
        "final_rejection_count": known_rejection_count + unknown_rejection_count,

        "average_recognition_time_sec": total_recognition_time_sec / len(scores_df) if len(scores_df) > 0 else 0,
        "peak_ram_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "peak_vram_mb": gpu_monitor.result(),
    }

    metrics_path = output_dir / "test_metrics.json"
    with metrics_path.open("w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Test metrics saved to {metrics_path}")


if __name__ == "__main__":
    APP()
