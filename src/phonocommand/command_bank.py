
import json
from pathlib import Path
from typing import List, Dict, Any

from .definitions import CommandIntent, CommandTemplate

def load_command_intents_from_json(file_path: Path) -> List[CommandIntent]:
    """
    Loads command intents from a JSON file.

    This function reads a JSON file containing command specifications and
    parses it into a list of CommandIntent objects, stripping out any
    legacy or transport-specific fields (e.g., ros_packet).

    Args:
        file_path: The path to the commands.json file.

    Returns:
        A list of CommandIntent objects.
    """
    if not file_path.is_file():
        raise FileNotFoundError(f"Command catalog not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    intents = []
    for command_spec in data.get("commands", []):
        # The main "command" text and all "aliases" become templates.
        templates = [CommandTemplate(text=alias) for alias in command_spec.get("aliases", [])]
        
        intent = CommandIntent(
            id=command_spec["index"],
            name=command_spec["command"],
            action=command_spec["action"],
            target=command_spec.get("target"),
            templates=templates,
        )
        intents.append(intent)

    return intents

def get_command_intents() -> List[CommandIntent]:
    """
    Default loader that points to the standard commands.json location.
    """
    catalog_path = Path(__file__).resolve().parent.parent.parent / "data" / "commands.json"
    return load_command_intents_from_json(catalog_path)

