import soundfile as sf

from phonocommand import (
    MatchStatus,
    PhonoCommand,
    RejectionConfig,
)


# These are demonstration thresholds.
# Replace them with thresholds calibrated for the target command inventory.
# 实际上我个人调了一下，一般0.45的分数和拒绝逻辑比较合适和实用
rejection = RejectionConfig(
    min_score=0.45,
    min_margin=0.05,
)

recognizer = PhonoCommand(
    commands=[
        "go in",
        "go out",
        "stop tracking",
    ],
    rejection=rejection,
)


def recognize_file(audio_path: str) -> None:
    audio, sample_rate = sf.read(
        audio_path,
        dtype="float32",
    )

    result = recognizer.match(
        audio,
        sample_rate=sample_rate,
    )

    print(f"\nAudio: {audio_path}")
    print(f"Status: {result.status}")
    print(f"Top candidate: {result.candidate_text}")
    print(f"Top score: {result.score:.4f}")

    if result.second_score is not None:
        print(f"Second score: {result.second_score:.4f}")

    if result.margin is not None:
        print(f"Margin: {result.margin:.4f}")

    if result.status == MatchStatus.MATCH:
        print(f"Accepted command: {result.text}")
    elif result.status == MatchStatus.NO_MATCH:
        print("Result: rejected because the top score was too low.")
    elif result.status == MatchStatus.AMBIGUOUS:
        print("Result: rejected because the top candidates were too similar.")


recognize_file("data/samples/go_in.wav")
recognize_file("data/samples/noise1.wav")