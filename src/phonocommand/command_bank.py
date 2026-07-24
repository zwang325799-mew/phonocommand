
from __future__ import annotations
from typing import Sequence, List
import torch

from .definitions import CommandSpec

class CommandBank:
    """
    Stores and manages command templates and their pre-computed embeddings.
    """
    def __init__(
        self,
        commands: Sequence[str | CommandSpec],
        encoder,
        default_language: str = "eng",
    ):
        if not commands:
            raise ValueError("At least one command is required.")

        self.encoder = encoder
        self.commands = self._normalize_commands(commands, default_language)
        
        self.template_texts: List[str] = []
        self.template_to_command: List[int] = []

        for i, command in enumerate(self.commands):
            # Add the canonical text
            self.template_texts.append(command.text)
            self.template_to_command.append(i)
            # Add all aliases
            for alias in command.aliases:
                self.template_texts.append(alias)
                self.template_to_command.append(i)
        
        self._build_embeddings()

    def _normalize_commands(
        self,
        commands: Sequence[str | CommandSpec],
        default_language: str,
    ) -> List[CommandSpec]:
        normalized = []
        for command in commands:
            if isinstance(command, str):
                normalized.append(CommandSpec(text=command, language=default_language))
            elif isinstance(command, CommandSpec):
                normalized.append(command)
            else:
                raise TypeError("Each command must be a string or CommandSpec.")
        return normalized

    def _build_embeddings(self):
        """Generates IPA and embeddings for all templates."""
        ipa_texts = [
            self.encoder.text_to_ipa(text, lang)
            for text, lang in self._get_texts_with_language()
        ]
        self.embeddings = self.encoder.encode_text(ipa_texts)

    def _get_texts_with_language(self) -> List[tuple[str, str]]:
        """Returns a list of (text, language) for all templates."""
        texts_with_lang = []
        for i, template_text in enumerate(self.template_texts):
            command_idx = self.template_to_command[i]
            command = self.commands[command_idx]
            texts_with_lang.append((template_text, command.language))
        return texts_with_lang

    def __len__(self) -> int:
        return len(self.commands)

    @property
    def template_count(self) -> int:
        return len(self.template_texts)

