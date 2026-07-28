
from __future__ import annotations
from typing import List, Optional
import torch
import torch.nn.functional as F

from .command_bank import CommandBank
from .definitions import CommandSpec, MatchResult, MatchStatus
from .rejection import RankedCandidate

class NearestMatcher:
    """
    Finds the best command match for a given audio embedding using
    nearest-neighbor search based on cosine similarity.
    """
    def __init__(self, command_bank: CommandBank):
        self.command_bank = command_bank

    def match(self, audio_embedding: torch.Tensor) -> Optional[MatchResult]:
        """
        Returns the single best match for the audio embedding.

        Args:
            audio_embedding: A single (D,) or (1, D) tensor.

        Returns:
            The best MatchResult, or None if the command bank is empty.
        """
        results = self.rank(audio_embedding, top_k=1)
        return results[0] if results else None

    def rank(
        self,
        audio_embedding: torch.Tensor,
        top_k: int | None = None,
    ) -> List[MatchResult]:
        """
        Ranks all commands by similarity to the audio embedding.

        This method performs a closed-set match, creating MatchResult objects
        that assume a successful match.

        Args:
            audio_embedding: A single (D,) or (1, D) tensor.
            top_k: The number of results to return. If None, returns all.

        Returns:
            A list of MatchResult objects, sorted from best to worst score.
        """
        ranked_candidates = self.rank_raw(audio_embedding, top_k=top_k)

        results = []
        for score, command_idx, template_idx in ranked_candidates:
            command = self.command_bank.commands[command_idx]
            
            # This method is for closed-set matching, so we construct a
            # backward-compatible MatchResult.
            result = MatchResult(
                text=command.text,
                matched_text=self.command_bank.command_templates[command_idx][template_idx],
                score=score,
                index=command_idx,
                command=command,
            )
            results.append(result)
        
        return results

    def rank_raw(
        self,
        audio_embedding: torch.Tensor,
        top_k: int | None = None,
    ) -> List[RankedCandidate]:
        """
        Ranks commands and returns raw tuples of (score, command_idx, template_idx).

        This is a lower-level method used by `rank` and `PhonoCommand.match`
        for applying rejection policies.

        Args:
            audio_embedding: A single (D,) or (1, D) tensor.
            top_k: The number of results to return. If None, returns all.

        Returns:
            A sorted list of (score, command_index, template_index) tuples.
        """
        if len(self.command_bank) == 0:
            return []

        # 1. Normalize audio embedding and ensure correct shape
        if audio_embedding.dim() == 1:
            audio_embedding = audio_embedding.unsqueeze(0)
        
        audio_embedding = F.normalize(audio_embedding, p=2, dim=1)

        # 2. Compute cosine similarity
        # Command embeddings are assumed to be pre-normalized
        similarities = audio_embedding @ self.command_bank.embeddings.T
        
        # 3. Find the best score for each *command*, not each *template*
        num_commands = len(self.command_bank.commands)
        best_scores = torch.full((num_commands,), -1.0, device=similarities.device)
        
        # This will store the index within the flat `self.command_bank.embeddings` tensor
        best_template_indices_flat = torch.full((num_commands,), -1, dtype=torch.long)

        template_scores = similarities.squeeze(0)
        
        for i, score in enumerate(template_scores):
            command_idx, _ = self.command_bank.flat_template_to_command_map[i]
            if score > best_scores[command_idx]:
                best_scores[command_idx] = score
                best_template_indices_flat[command_idx] = i

        # 4. Sort commands by their best score
        sorted_scores, sorted_command_indices = torch.sort(best_scores, descending=True)

        # 5. Construct raw result list
        results: List[RankedCandidate] = []
        
        # Determine the number of results to process
        num_to_return = top_k if top_k is not None else num_commands

        for i in range(min(num_to_return, num_commands)):
            score = sorted_scores[i].item()
            if score < -0.5:  # Filter out commands that were not matched at all
                continue

            command_idx = sorted_command_indices[i].item()
            
            # Get the original flat template index
            flat_template_idx = best_template_indices_flat[command_idx].item()
            
            # Map it back to the per-command template index
            _, template_idx_local = self.command_bank.flat_template_to_command_map[flat_template_idx]

            results.append((score, command_idx, template_idx_local))
            
        return results
