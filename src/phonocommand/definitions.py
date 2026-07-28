
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Mapping, Optional, Tuple

# ==============================================================================
# V2 API: New public-facing types
# ==============================================================================

class MatchStatus(str, Enum):
    """
    Indicates the status of a match attempt, especially for open-set rejection.
    """
    MATCH = "MATCH"          # A confident match was found.
    NO_MATCH = "NO_MATCH"    # The best candidate failed the minimum score threshold.
    AMBIGUOUS = "AMBIGUOUS"  # The margin between the top two candidates was too small.

    def __str__(self):
        return self.value

@dataclass(frozen=True)
class RejectionConfig:
    """
    Configuration for the open-set rejection policy.
    """
    min_score: Optional[float] = None
    min_margin: Optional[float] = None

    def __post_init__(self):
        if self.min_score is not None and not (0.0 <= self.min_score <= 1.0):
            raise ValueError("min_score must be between 0.0 and 1.0.")
        if self.min_margin is not None and self.min_margin < 0.0:
            raise ValueError("min_margin must be non-negative.")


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
    Represents the result of a match attempt, including rejection status.
    This is a public-facing API object.
    """
    # Fields are made optional to support both old and new style initialization.
    # The __post_init__ block handles validation and default value logic.
    score: float
    matched_text: str

    text: Optional[str] = None
    index: Optional[int] = None
    command: Optional[CommandSpec] = None
    
    status: MatchStatus = MatchStatus.MATCH
    candidate_text: Optional[str] = None
    candidate_index: Optional[int] = None
    second_score: Optional[float] = None
    margin: Optional[float] = None

    def __post_init__(self):
        # This logic ensures that the object is consistent, regardless of
        # how it was initialized.
        
        # If status is MATCH, core fields (text, index, command) must be present.
        if self.status == MatchStatus.MATCH:
            if self.text is None or self.index is None or self.command is None:
                raise TypeError(
                    "For a successful MATCH, 'text', 'index', and 'command' are required."
                )
            # For backward compatibility, populate candidate fields if they are missing.
            if self.candidate_text is None:
                object.__setattr__(self, 'candidate_text', self.text)
            if self.candidate_index is None:
                object.__setattr__(self, 'candidate_index', self.index)
        
        # If status is not MATCH, core fields must be None.
        else:
            if self.text is not None or self.index is not None or self.command is not None:
                raise TypeError(
                    "For a non-MATCH status, 'text', 'index', and 'command' must be None."
                )
            # Candidate fields must be present for rejected matches.
            if self.candidate_text is None or self.candidate_index is None:
                 raise TypeError(
                    "For a non-MATCH status, 'candidate_text' and 'candidate_index' are required."
                )

    @property
    def accepted(self) -> bool:
        """Returns True if the match was accepted, False otherwise."""
        return self.status == MatchStatus.MATCH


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

