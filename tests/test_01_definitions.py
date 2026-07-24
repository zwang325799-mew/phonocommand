from phonocommand.definitions import CommandSpec, MatchResult


def test_plain_command_defaults():
    command = CommandSpec(text="  go in  ")

    assert command.text == "go in"
    assert command.language == "eng"
    assert command.aliases == ()
    assert command.action is None
    assert command.target is None
    assert command.position is None
    assert command.metadata == {}


def test_structured_command_fields_are_reserved():
    command = CommandSpec(
        text="move camera left",
        aliases=("camera left", "  move left  ", ""),
        action="move",
        target="camera",
        position="left",
        metadata={"priority": 1},
    )

    assert command.aliases == ("camera left", "move left")
    assert command.action == "move"
    assert command.target == "camera"
    assert command.position == "left"
    assert command.metadata["priority"] == 1


def test_match_result_contains_public_fields():
    command = CommandSpec(text="go in", aliases=("enter",))

    result = MatchResult(
        text="go in",
        matched_text="enter",
        score=0.92,
        index=0,
        command=command,
    )

    assert result.text == "go in"
    assert result.matched_text == "enter"
    assert result.score == 0.92
    assert result.index == 0
    assert result.command is command


def test_empty_command_is_rejected():
    try:
        CommandSpec(text="   ")
    except ValueError:
        return

    raise AssertionError("Empty command text should raise ValueError")
