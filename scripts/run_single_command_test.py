
import sys
from pathlib import Path
import librosa
import numpy as np
import torch

# --- Add project root to Python path ---
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.phonocommand.clap_ipa import ClapIpaEncoder
from src.phonocommand.command_bank import get_command_intents
from src.phonocommand.matcher import CommandBank, NearestMatcher

def main():
    """
    Runs a test equivalent to the original test_kws_single_command.py,
    but using the new refactored modules.
    """
    print("--- Running PhonoCommand Single Command Test ---")

    # 1. Initialize and load the encoder
    print("\n[Step 1] Initializing encoder...")
    encoder = ClapIpaEncoder()
    encoder.load()

    # 2. Load command intents from the catalog
    print("\n[Step 2] Loading command intents...")
    intents = get_command_intents()
    print(f"Loaded {len(intents)} intents.")
    
    # Find the 'go in' intent and its aliases for the final assertion
    go_in_intent = next((i for i in intents if i.name == "go in"), None)
    if not go_in_intent:
        print("ERROR: Could not find the 'go in' intent in the command catalog.")
        return
    go_in_aliases = {t.text for t in go_in_intent.templates}

    # 3. Build the command bank
    print("\n[Step 3] Building command bank...")
    command_bank = CommandBank(intents=intents, encoder=encoder)

    # 4. Initialize the matcher
    print("\n[Step 4] Initializing matcher...")
    matcher = NearestMatcher(command_bank=command_bank)
    print("Matcher ready.")

    # 5. Load and process the test audio file
    audio_path = project_root / "data" / "samples" / "go_in.wav"
    if not audio_path.exists():
        print(f"ERROR: Test audio file not found at {audio_path}")
        print("Please create a 'recordings/go_in.wav' file to run this test.")
        return
        
    print(f"\n[Step 5] Loading test audio: {audio_path.name}")
    audio_samples, sr = librosa.load(audio_path, sr=encoder.sample_rate, mono=True)
    print(f"Audio loaded: {len(audio_samples)/sr:.2f} seconds")

    # 6. Generate audio embedding
    print("\n[Step 6] Generating audio embedding...")
    audio_embedding = encoder.encode_audio([audio_samples])
    print("Audio embedding generated.")

    # 7. Perform matching
    print("\n[Step 7] Performing match...")
    result = matcher.match(audio_embedding)
    print("Match complete.")

    # 8. Print and verify the result
    print("\n--- Inference Result ---")
    if result:
        print(f"  Best Match Intent: '{result.intent.name}' (ID: {result.intent.id})")
        print(f"  Matched Template:  '{result.template.text}'")
        print(f"  Confidence Score:  {result.score:.4f}")

        # 9. Assertion
        detected_alias = result.template.text
        assert detected_alias in go_in_aliases, (
            f"Assertion Failed: Expected top hit to be one of {go_in_aliases}, but got '{detected_alias}'"
        )
        assert result.intent.name == "go in", (
             f"Assertion Failed: Expected intent to be 'go in', but got '{result.intent.name}'"
        )
        
        print(f"\nTest assertion passed: Top command '{detected_alias}' is a valid alias for 'go in'.")
        print("--- PhonoCommand Single Command Test Finished Successfully ---")

    else:
        print("No match found.")
        assert False, "Detection failed, no results returned."

if __name__ == "__main__":
    main()
