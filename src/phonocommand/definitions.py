
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional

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

