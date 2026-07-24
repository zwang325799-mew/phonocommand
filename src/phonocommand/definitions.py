
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, List, Mapping, Optional, Tuple

# ==============================================================================
# V2 API: New public-facing types
# ==============================================================================

@dataclass(frozen=True)
class CommandSpec:
    """
    Defines a command to be recognized. This is a public-facing API object.
    """
    text: str
    language: str = "eng"
    aliases: Tuple[str, ...] = ()
    action: Optional[str] = None
    target: Optional[str] = None
    position: Optional[str] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # Validate and clean the 'text' field
        if not isinstance(self.text, str):
            raise TypeError("CommandSpec.text must be a string.")
        
        cleaned_text = self.text.strip()
        if not cleaned_text:
            raise ValueError("CommandSpec.text cannot be empty or just whitespace.")
        
        # Use object.__setattr__ because the class is frozen
        object.__setattr__(self, 'text', cleaned_text)

        # Clean up aliases: remove whitespace and filter out empty strings
        cleaned_aliases = tuple(
            alias.strip() for alias in self.aliases if alias and alias.strip()
        )
        object.__setattr__(self, 'aliases', cleaned_aliases)


@dataclass(frozen=True)
class MatchResult:
    """
    Represents the result of a successful match. This is a public-facing API object.
    """
    text: str  # The canonical text of the matched command
    matched_text: str  # The specific text/alias that scored highest
    score: float  # The similarity score (e.g., cosine similarity)
    index: int  # The index of the command in the registered list
    command: CommandSpec  # The full CommandSpec object that was matched


# ==============================================================================
# V1 Legacy Types: Kept for backward compatibility during transition.
# New code should not use these.
# ==============================================================================

@dataclass
class CommandTemplate:
    """Represents a single text variation of a command."""
    text: str
    lang_code: str = "eng"  # Assume English for now
    ipa_text: Optional[str] = None
    # embedding: Optional[torch.Tensor] = None # Embedding will be stored in the bank

@dataclass
class CommandIntent:
    """
    Represents a unique command intent, which groups multiple ways
    of expressing the same action.
    """
    id: int
    name: str  # The canonical name, e.g., "go in"
    action: str
    target: Optional[str]
    templates: List[CommandTemplate] = field(default_factory=list)

    def __post_init__(self):
        # Ensure the main command text is also included as a template
        if not any(t.text == self.name for t in self.templates):
            self.templates.insert(0, CommandTemplate(text=self.name))

