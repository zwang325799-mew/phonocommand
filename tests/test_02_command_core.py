import torch
import torch.nn.functional as F

from phonocommand.command_bank import CommandBank
from phonocommand.definitions import CommandSpec
from phonocommand.matcher import NearestMatcher


class FakeTextEncoder:
    def text_to_ipa(self, text: str, language: str) -> str:
        return text.lower()

    def encode_text(self, ipa_texts):
        vectors = {
            "go in": [0.9, 0.1, 0.0],
            "enter": [1.0, 0.0, 0.0],
            "go out": [0.0, 1.0, 0.0],
            "stop tracking": [0.0, 0.0, 1.0],
        }

        tensor = torch.tensor(
            [vectors[text] for text in ipa_texts],
            dtype=torch.float32,
        )
        return F.normalize(tensor, dim=-1)


def build_bank():
    return CommandBank(
        commands=[
            CommandSpec(text="go in", aliases=("enter",)),
            "go out",
            "stop tracking",
        ],
        encoder=FakeTextEncoder(),
    )


def test_command_bank_flattens_aliases():
    bank = build_bank()

    assert len(bank) == 3
    assert bank.template_count == 4
    assert bank.template_texts == [
        "go in",
        "enter",
        "go out",
        "stop tracking",
    ]
    assert bank.template_to_command == [0, 0, 1, 2]
    assert bank.embeddings.shape == (4, 3)


def test_alias_returns_canonical_command():
    bank = build_bank()
    matcher = NearestMatcher(bank)

    result = matcher.match(torch.tensor([1.0, 0.0, 0.0]))

    assert result.text == "go in"
    assert result.matched_text == "enter"
    assert result.index == 0
    assert result.score > 0.99


def test_rank_returns_unique_commands():
    bank = build_bank()
    matcher = NearestMatcher(bank)

    results = matcher.rank(
        torch.tensor([0.8, 0.6, 0.0]),
        top_k=3,
    )

    assert len(results) == 3
    assert len({result.index for result in results}) == 3
    assert results[0].score >= results[1].score
    assert results[1].score >= results[2].score


def test_empty_command_list_is_rejected():
    try:
        CommandBank(commands=[], encoder=FakeTextEncoder())
    except ValueError:
        return

    raise AssertionError("Empty command bank should raise ValueError")
