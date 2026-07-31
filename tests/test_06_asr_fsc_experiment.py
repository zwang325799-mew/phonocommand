from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent

SCRIPT_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "asr_fsc_experiment.py"
)

COMMANDS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "fsc"
    / "command_banks"
    / "k_8"
    / "commands.json"
)


def load_experiment_module():
    assert SCRIPT_PATH.is_file(), (
        f"Missing experiment script: "
        f"{SCRIPT_PATH}"
    )

    spec = importlib.util.spec_from_file_location(
        "asr_fsc_experiment",
        SCRIPT_PATH,
    )

    assert spec is not None
    assert spec.loader is not None

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


@pytest.fixture(scope="module")
def experiment():
    return load_experiment_module()


@pytest.fixture(scope="module")
def commands():
    assert COMMANDS_PATH.is_file(), (
        f"Missing commands file: "
        f"{COMMANDS_PATH}"
    )

    with COMMANDS_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    assert data["num_commands"] == 8
    assert len(data["commands"]) == 8

    return data["commands"]


def test_existing_command_bank_is_unchanged(
    commands,
):
    assert commands == [
        "Put on the music",
        "Start the music",
        "Turn off the music",
        "Turn the temperature down",
        "Volume up",
        "Turn off the lamp",
        (
            "Decrease the temperature "
            "in the bedroom"
        ),
        "Kitchen lights on",
    ]


@pytest.mark.parametrize(
    "raw,expected",
    [
        (
            "Kitchen Lights On",
            "kitchen lights on",
        ),
        (
            "  Kitchen   lights   on  ",
            "kitchen lights on",
        ),
        (
            "Kitchen, lights on!",
            "kitchen lights on",
        ),
        (
            "TURN-OFF the lamp.",
            "turn off the lamp",
        ),
        (
            "",
            "",
        ),
        (
            "   ",
            "",
        ),
    ],
)
def test_normalize_text(
    experiment,
    raw,
    expected,
):
    assert (
        experiment.normalize_text(raw)
        == expected
    )


@pytest.mark.parametrize(
    "left,right,expected",
    [
        (
            "",
            "",
            0,
        ),
        (
            "a",
            "",
            1,
        ),
        (
            "",
            "abc",
            3,
        ),
        (
            "abc",
            "abc",
            0,
        ),
        (
            "abc",
            "abd",
            1,
        ),
        (
            "kitten",
            "sitting",
            3,
        ),
    ],
)
def test_levenshtein_distance(
    experiment,
    left,
    right,
    expected,
):
    assert (
        experiment.levenshtein_distance(
            left,
            right,
        )
        == expected
    )


def test_text_similarity_identical_is_one(
    experiment,
):
    score = experiment.text_similarity(
        "Kitchen Lights On!",
        "kitchen lights on",
    )

    assert score == pytest.approx(
        1.0
    )


def test_text_similarity_is_symmetric(
    experiment,
):
    score_ab = experiment.text_similarity(
        "kitchen light on",
        "kitchen lights on",
    )

    score_ba = experiment.text_similarity(
        "kitchen lights on",
        "kitchen light on",
    )

    assert score_ab == pytest.approx(
        score_ba
    )


def test_text_similarity_empty_strings(
    experiment,
):
    assert (
        experiment.text_similarity(
            "",
            "",
        )
        == pytest.approx(1.0)
    )

    assert (
        experiment.text_similarity(
            "",
            "volume up",
        )
        == pytest.approx(0.0)
    )


def test_related_text_scores_higher(
    experiment,
):
    related = experiment.text_similarity(
        "kitchen light on",
        "Kitchen lights on",
    )

    unrelated = experiment.text_similarity(
        "kitchen light on",
        "Volume up",
    )

    assert related > unrelated
    assert related > 0.9


def test_rank_commands_returns_two_results(
    experiment,
    commands,
):
    ranking = experiment.rank_commands(
        "kitchen light on",
        commands,
        top_k=2,
    )

    assert isinstance(
        ranking,
        list,
    )

    assert len(ranking) == 2

    for row in ranking:
        assert set(row) == {
            "text",
            "score",
        }

        assert isinstance(
            row["text"],
            str,
        )

        assert isinstance(
            row["score"],
            float,
        )

        assert (
            0.0
            <= row["score"]
            <= 1.0
        )


def test_rank_commands_selects_expected_top1(
    experiment,
    commands,
):
    ranking = experiment.rank_commands(
        "kitchen light on",
        commands,
        top_k=2,
    )

    assert (
        ranking[0]["text"]
        == "Kitchen lights on"
    )

    assert (
        ranking[0]["score"]
        == pytest.approx(
            16 / 17
        )
    )

    assert (
        ranking[0]["score"]
        >= ranking[1]["score"]
    )


def test_rank_commands_preserves_original_command_text(
    experiment,
    commands,
):
    ranking = experiment.rank_commands(
        "VOLUME UP!",
        commands,
        top_k=2,
    )

    assert (
        ranking[0]["text"]
        == "Volume up"
    )

    assert (
        ranking[0]["score"]
        == pytest.approx(1.0)
    )


def test_rank_commands_margin_can_be_computed(
    experiment,
    commands,
):
    ranking = experiment.rank_commands(
        "kitchen light on",
        commands,
        top_k=2,
    )

    margin = (
        ranking[0]["score"]
        - ranking[1]["score"]
    )

    assert margin > 0.0
    assert margin <= 1.0


@pytest.mark.parametrize(
    "model_name,expected",
    [
        (
            "small.en",
            "small_en",
        ),
        (
            "large-v3-turbo",
            "large_v3_turbo",
        ),
        (
            (
                "Systran/"
                "faster-whisper-small.en"
            ),
            (
                "systran_"
                "faster_whisper_small_en"
            ),
        ),
    ],
)
def test_model_slug(
    experiment,
    model_name,
    expected,
):
    assert (
        experiment.model_slug(
            model_name
        )
        == expected
    )


def test_pure_helpers_do_not_load_whisper(
    experiment,
    commands,
    monkeypatch,
):
    class ForbiddenWhisperModel:
        def __init__(
            self,
            *args,
            **kwargs,
        ):
            raise AssertionError(
                "Pure helper tests must not "
                "instantiate WhisperModel."
            )

    # 支持模块级导入和函数内部延迟导入两种实现。
    if hasattr(
        experiment,
        "WhisperModel",
    ):
        monkeypatch.setattr(
            experiment,
            "WhisperModel",
            ForbiddenWhisperModel,
        )

    normalized = (
        experiment.normalize_text(
            "Kitchen Lights On!"
        )
    )

    ranking = experiment.rank_commands(
        normalized,
        commands,
        top_k=2,
    )

    assert (
        normalized
        == "kitchen lights on"
    )

    assert (
        ranking[0]["text"]
        == "Kitchen lights on"
    )


def test_rank_commands_rejects_empty_bank(
    experiment,
):
    with pytest.raises(
        ValueError,
        match=r"(?i)command",
    ):
        experiment.rank_commands(
            "volume up",
            [],
            top_k=2,
        )


@pytest.mark.parametrize(
    "top_k",
    [
        0,
        -1,
    ],
)
def test_rank_commands_rejects_invalid_top_k(
    experiment,
    top_k,
):
    with pytest.raises(
        ValueError,
        match=r"(?i)top_k",
    ):
        experiment.rank_commands(
            "volume up",
            [
                "Volume up",
            ],
            top_k=top_k,
        )