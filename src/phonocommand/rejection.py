
from __future__ import annotations
import math
from typing import List, Optional, Tuple

from .definitions import (
    CommandSpec,
    MatchResult,
    MatchStatus,
    RejectionConfig,
)

# A ranked candidate is a tuple of (score, command_index, template_index)
RankedCandidate = Tuple[float, int, int]

class RejectionPolicy:
    """
    Applies open-set rejection rules to a ranked list of candidates.
    """

    def __init__(
        self,
        config: RejectionConfig,
        commands: List[CommandSpec],
        command_templates: List[List[str]],
    ):
        """
        Initializes the rejection policy.

        Args:
            config: The rejection configuration (min_score, min_margin).
            commands: The list of registered CommandSpec objects.
            command_templates: A list where each item is a list of text templates
                               (canonical text + aliases) for the corresponding command.
        """
        self._config = config
        self._commands = commands
        self._command_templates = command_templates

    def apply(self, ranked_candidates: List[RankedCandidate]) -> MatchResult:
        """
        Applies the rejection policy to the ranked candidates and returns a MatchResult.

        Args:
            ranked_candidates: A list of (score, command_index, template_index) tuples,
                               sorted from best to worst score.

        Returns:
            A MatchResult object with the final status and details.
        """
        if not ranked_candidates:
            # This should ideally not happen if there are commands registered.
            # Handle it gracefully just in case.
            return self._create_empty_result()

        # Get top two candidates
        top1 = ranked_candidates[0]
        top2 = ranked_candidates[1] if len(ranked_candidates) > 1 else None

        score1, command_idx1, template_idx1 = top1
        
        score2: Optional[float] = None
        margin = math.inf

        if top2:
            score2, _, _ = top2
            margin = score1 - score2

        # Apply rejection rules
        status = self._get_status(score1, margin)

        # Get details for the top candidate (which is always present)
        top_command_spec = self._commands[command_idx1]
        candidate_text = top_command_spec.text
        matched_text = self._command_templates[command_idx1][template_idx1]

        # If match is accepted, fill in the full details
        if status == MatchStatus.MATCH:
            return MatchResult(
                score=score1,
                matched_text=matched_text,
                text=candidate_text,
                command=top_command_spec,
                index=command_idx1,
                status=MatchStatus.MATCH,
                candidate_text=candidate_text,
                candidate_index=command_idx1,
                second_score=score2,
                margin=margin,
            )
        else:
            # If rejected or ambiguous, fill only candidate info
            return MatchResult(
                score=score1,
                matched_text=matched_text,
                status=status,
                candidate_text=candidate_text,
                candidate_index=command_idx1,
                second_score=score2,
                margin=margin,
                # Core fields are None for non-matches
                text=None,
                command=None,
                index=None,
            )

    def _get_status(self, top_score: float, margin: float) -> MatchStatus:
        """Determines the match status based on score and margin."""
        # Check min_score threshold
        if self._config.min_score is not None and top_score < self._config.min_score:
            return MatchStatus.NO_MATCH

        # Check min_margin threshold
        if self._config.min_margin is not None and margin < self._config.min_margin:
            return MatchStatus.AMBIGUOUS

        # If all checks pass
        return MatchStatus.MATCH

    def _create_empty_result(self) -> MatchResult:
        """Creates a placeholder result for when no candidates are available."""
        return MatchResult(
            score=0.0,
            matched_text="",
            status=MatchStatus.NO_MATCH,
            candidate_text="",
            candidate_index=-1,
            text=None,
            command=None,
            index=None,
        )
