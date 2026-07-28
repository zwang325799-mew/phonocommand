
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from scipy.io import wavfile

from phonocommand import PhonoCommand, MatchStatus, RejectionConfig

# --- Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Suppress verbose logging from underlying libraries
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
logging.getLogger("transformers").setLevel(logging.WARNING)

# --- Path Constants ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
THRESHOLDS_FILE = PROJECT_ROOT / "outputs" / "fsc" / "thresholds.json"
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"

# --- Test Case Definitions ---
COMMAND_BANK = [
    "go in",
    "go out",
    "stop tracking",
    "scope look left",
]

@dataclass
class TestCase:
    filename: str
    expected_text: Optional[str]  # None means we expect rejection
    
    @property
    def path(self) -> Path:
        return SAMPLES_DIR / self.filename

TEST_CASES: List[TestCase] = [
    TestCase(filename="go_in.wav", expected_text="go in"),
    TestCase(filename="scope_look_left.wav", expected_text="scope look left"),
    TestCase(filename="good_morning.wav", expected_text=None),
    TestCase(filename="noise1.wav", expected_text=None),
]

def main():
    """Main entry point for the verification script."""
    # --- 1. Load Thresholds ---
    if not THRESHOLDS_FILE.exists():
        logging.error(f"Threshold file not found at: {THRESHOLDS_FILE}")
        logging.error("Please run the FSC experiment scripts first (`score-valid` and `calibrate`).")
        raise SystemExit(1)

    with open(THRESHOLDS_FILE, 'r') as f:
        threshold_data = json.load(f)
        thresholds = threshold_data["thresholds"]
        min_score = thresholds["min_score"]
        min_margin = thresholds["min_margin"]
    
    logging.info(f"Loaded thresholds from FSC benchmark: min_score={min_score:.4f}, min_margin={min_margin:.4f}")

    # --- 2. Create PhonoCommand Recognizer ---
    rejection_config = RejectionConfig(min_score=min_score, min_margin=min_margin)
    recognizer = PhonoCommand(commands=COMMAND_BANK, rejection=rejection_config)
    logging.info("PhonoCommand recognizer initialized with 4 demo commands.")

    overall_success = True
    
    # --- 3. Run Test Cases ---
    for i, case in enumerate(TEST_CASES):
        print("\n" + "="*60)
        logging.info(f"Running test case {i+1}/{len(TEST_CASES)}: {case.filename}")
        print("="*60)

        if not case.path.exists():
            logging.error(f"Audio file not found: {case.path}")
            overall_success = False
            continue

        # --- 4. Process Audio ---
        sample_rate, audio_data = wavfile.read(case.path)
        
        # Get both match and rank results
        match_result = recognizer.match(audio_data, sample_rate=sample_rate)
        rank_results = recognizer.rank(audio_data, sample_rate=sample_rate, top_k=3)

        # --- 5. Verify and Report ---
        is_pass = False
        if case.expected_text:  # Expecting a match
            if match_result.status == MatchStatus.MATCH and match_result.text == case.expected_text:
                is_pass = True
        else:  # Expecting rejection
            if not match_result.accepted: # status is NO_MATCH or AMBIGUOUS
                is_pass = True
        
        if not is_pass:
            overall_success = False

        print(f"      File: {case.filename}")
        print(f"  Expected: {'REJECT' if case.expected_text is None else case.expected_text}")
        print("-" * 60)
        print(f"    Status: {match_result.status.value}")
        print(f"      Text: {match_result.text}")
        print(f" Candidate: {match_result.candidate_text}")
        print(f"     Score: {match_result.score:.4f}")
        print(f" 2nd Score: {match_result.second_score:.4f}" if match_result.second_score is not None else " 2nd Score: N/A")
        print(f"    Margin: {match_result.margin:.4f}" if match_result.margin is not None else "    Margin: N/A")
        print("-" * 60)
        print("   Top 3 Ranking:")
        for rank, res in enumerate(rank_results):
            print(f"    {rank+1}. {res.text:<18} (Score: {res.score:.4f})")
        print("-" * 60)
        print(f"    Result: {'PASS' if is_pass else 'FAIL'}")
        print("="*60)

    # --- 6. Final Exit Code ---
    if not overall_success:
        logging.error("One or more verification tests failed.")
        raise SystemExit(1)
    else:
        logging.info("All verification tests passed successfully.")

if __name__ == "__main__":
    main()
