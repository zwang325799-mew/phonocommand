import math
import pytest
import numpy as np
import torch
import torch.nn.functional as F

from phonocommand import (
    MatchStatus,
    PhonoCommand,
    RejectionConfig,
)


class FakeEncoder:
    sample_rate = 16000

    def load(self):
        pass

    def text_to_ipa(self, text: str, language: str) -> str:
        return text.lower()

    def encode_text(self, ipa_texts):
        vectors = {
            "go in": [1.0, 0.0, 0.0],
            "go out": [0.0, 1.0, 0.0],
            "stop tracking": [0.0, 0.0, 1.0],
        }

        result = torch.tensor(
            [vectors[text] for text in ipa_texts],
            dtype=torch.float32,
        )
        return F.normalize(result, dim=-1)

    def encode_audio(self, audio_clips):
        audio = np.asarray(audio_clips[0], dtype=np.float32)
        marker = float(audio.mean())

        if marker > 0.8:
            # 明确匹配 go in
            vector = [1.0, 0.0, 0.0]
        elif marker > 0.4:
            # go in 和 go out 很接近
            vector = [0.71, 0.70, 0.0]
        elif marker > 0.0:
            # 与三个命令同样相似，最高余弦分数约为 0.577
            vector = [1.0, 1.0, 1.0]
        else:
            # 明确匹配 stop tracking
            vector = [0.0, 0.0, 1.0]

        result = torch.tensor([vector], dtype=torch.float32)
        return F.normalize(result, dim=-1)


def build_recognizer():
    return PhonoCommand(
        commands=[
            "go in",
            "go out",
            "stop tracking",
        ],
        encoder=FakeEncoder(),
        rejection=RejectionConfig(
            min_score=0.60,
            min_margin=0.10,
        ),
    )


def test_clear_match_is_accepted():
    recognizer = build_recognizer()

    result = recognizer.match(
        np.ones(16000, dtype=np.float32),
        sample_rate=16000,
    )

    assert result.status is MatchStatus.MATCH
    assert result.accepted is True
    assert result.text == "go in"
    assert result.command is not None
    assert result.candidate_text == "go in"
    assert result.margin > 0.10


def test_low_score_becomes_no_match():
    recognizer = build_recognizer()

    audio = np.full(16000, 0.2, dtype=np.float32)

    result = recognizer.match(
        audio,
        sample_rate=16000,
    )

    assert result.score < 0.60
    assert result.status is MatchStatus.NO_MATCH
    assert result.accepted is False
    assert result.text is None
    assert result.command is None
    assert result.index is None
    assert result.margin == pytest.approx(0.0, abs=1e-6)
    assert result.candidate_text in {
        "go in",
        "go out",
        "stop tracking",
    }


def test_close_candidates_become_ambiguous():
    recognizer = build_recognizer()

    audio = np.full(16000, 0.6, dtype=np.float32)

    result = recognizer.match(
        audio,
        sample_rate=16000,
    )

    assert result.status is MatchStatus.AMBIGUOUS
    assert result.accepted is False
    assert result.text is None
    assert result.command is None
    assert result.candidate_text == "go in"
    assert result.margin < 0.10


def test_negative_audio_matches_stop():
    recognizer = build_recognizer()

    audio = -np.ones(16000, dtype=np.float32)

    result = recognizer.match(
        audio,
        sample_rate=16000,
    )

    assert result.status is MatchStatus.MATCH
    assert result.text == "stop tracking"


def test_rejection_can_be_disabled():
    recognizer = PhonoCommand(
        commands=[
            "go in",
            "go out",
            "stop tracking",
        ],
        encoder=FakeEncoder(),
        rejection=None,
    )

    audio = np.full(16000, 0.2, dtype=np.float32)

    result = recognizer.match(
        audio,
        sample_rate=16000,
    )

    assert result.status is MatchStatus.MATCH
    assert result.text is not None


def test_single_command_has_infinite_margin():
    recognizer = PhonoCommand(
        commands=["go in"],
        encoder=FakeEncoder(),
        rejection=RejectionConfig(
            min_score=None,
            min_margin=0.10,
        ),
    )

    result = recognizer.match(
        np.ones(16000, dtype=np.float32),
        sample_rate=16000,
    )

    assert result.status is MatchStatus.MATCH
    assert math.isinf(result.margin)


def test_invalid_rejection_config_is_rejected():
    try:
        RejectionConfig(
            min_score=1.5,
            min_margin=0.1,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid min_score should raise ValueError")

    try:
        RejectionConfig(
            min_score=0.5,
            min_margin=-0.1,
        )
    except ValueError:
        return

    raise AssertionError("Negative min_margin should raise ValueError")
