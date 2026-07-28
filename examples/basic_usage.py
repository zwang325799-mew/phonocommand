import soundfile as sf

from phonocommand import PhonoCommand


audio, sample_rate = sf.read(
    "data/samples/go_in.wav",
    dtype="float32",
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

print(result.text)
print(result.score)
