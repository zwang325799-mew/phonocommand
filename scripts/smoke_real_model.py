from pathlib import Path
import math

import soundfile as sf

from phonocommand import PhonoCommand


PROJECT_ROOT = Path(__file__).resolve().parents[1]
AUDIO_PATH = PROJECT_ROOT / "data" / "samples" / "go_in.wav"


def main():
    if not AUDIO_PATH.is_file():
        raise FileNotFoundError(f"Missing test audio: {AUDIO_PATH}")

    audio, sample_rate = sf.read(
        AUDIO_PATH,
        dtype="float32",
        always_2d=False,
    )

    recognizer = PhonoCommand(
        commands=[
            "go in",
            "go out",
            "stop tracking",
        ]
    )

    result = recognizer.match(
        audio,
        sample_rate=sample_rate,
    )

    print(f"text:         {result.text}")
    print(f"matched_text: {result.matched_text}")
    print(f"score:        {result.score:.6f}")
    print(f"index:        {result.index}")

    assert result.text in {
        "go in",
        "go out",
        "stop tracking",
    }
    assert math.isfinite(result.score)

    # 现有样本本来就是 go_in.wav，因此正式验收应匹配 go in。
    assert result.text == "go in", (
        f"Expected 'go in', but received {result.text!r}"
    )

    print("Real-model smoke test passed.")


if __name__ == "__main__":
    main()
