import numpy as np
import torch
import torch.nn.functional as F

from phonocommand import CommandSpec, PhonoCommand


class FakeEncoder:
    sample_rate = 16000

    def __init__(self):
        self.load_count = 0
        self.encode_audio_count = 0

    def load(self):
        self.load_count += 1

    def text_to_ipa(self, text: str, language: str) -> str:
        return text.lower()

    def encode_text(self, ipa_texts):
        vectors = {
            "go in": [1.0, 0.0],
            "enter": [0.95, 0.05],
            "go out": [0.0, 1.0],
            "stop tracking": [-1.0, 0.0],
        }

        tensor = torch.tensor(
            [vectors[text] for text in ipa_texts],
            dtype=torch.float32,
        )
        return F.normalize(tensor, dim=-1)

    def encode_audio(self, audio_clips):
        self.encode_audio_count += 1
        audio = np.asarray(audio_clips[0])

        mean = float(audio.mean())

        if mean > 0.5:
            vector = [1.0, 0.0]
        elif mean < -0.5:
            vector = [-1.0, 0.0]
        else:
            vector = [0.0, 1.0]

        return F.normalize(
            torch.tensor([vector], dtype=torch.float32),
            dim=-1,
        )


def build_recognizer():
    encoder = FakeEncoder()

    recognizer = PhonoCommand(
        commands=[
            CommandSpec(text="go in", aliases=("enter",)),
            "go out",
            "stop tracking",
        ],
        encoder=encoder,
    )

    return recognizer, encoder


def test_public_match_api():
    recognizer, encoder = build_recognizer()

    audio = np.ones(16000, dtype=np.float32)

    result = recognizer.match(audio, sample_rate=16000)

    assert result.text == "go in"
    assert result.score > 0.99
    assert result.command.text == "go in"
    assert encoder.load_count == 1
    assert encoder.encode_audio_count == 1


def test_rank_api():
    recognizer, _ = build_recognizer()

    audio = np.zeros(16000, dtype=np.float32)

    results = recognizer.rank(
        audio,
        sample_rate=16000,
        top_k=2,
    )

    assert len(results) == 2
    assert results[0].text == "go out"
    assert results[0].score >= results[1].score


def test_set_commands_does_not_reload_model():
    recognizer, encoder = build_recognizer()

    recognizer.set_commands(["stop tracking"])

    audio = -np.ones(16000, dtype=np.float32)
    result = recognizer.match(audio, sample_rate=16000)

    assert result.text == "stop tracking"
    assert encoder.load_count == 1


def test_integer_pcm_input():
    recognizer, _ = build_recognizer()

    audio = np.full(
        16000,
        fill_value=np.iinfo(np.int16).max,
        dtype=np.int16,
    )

    result = recognizer.match(audio, sample_rate=16000)

    assert result.text == "go in"


def test_stereo_audio_input():
    recognizer, _ = build_recognizer()

    audio = np.ones((16000, 2), dtype=np.float32)

    result = recognizer.match(audio, sample_rate=16000)

    assert result.text == "go in"


def test_empty_audio_is_rejected():
    recognizer, _ = build_recognizer()

    try:
        recognizer.match(
            np.array([], dtype=np.float32),
            sample_rate=16000,
        )
    except ValueError:
        return

    raise AssertionError("Empty audio should raise ValueError")


def test_future_structured_fields_are_preserved():
    encoder = FakeEncoder()

    command = CommandSpec(
        text="go in",
        action="move",
        target="camera",
        position="inside",
    )

    recognizer = PhonoCommand(
        commands=[command],
        encoder=encoder,
    )

    result = recognizer.match(
        np.ones(16000, dtype=np.float32),
        sample_rate=16000,
    )

    assert result.command.action == "move"
    assert result.command.target == "camera"
    assert result.command.position == "inside"
