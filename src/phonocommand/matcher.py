
from __future__ import annotations
from typing import List, Optional
import torch
import torch.nn.functional as F

from .command_bank import CommandBank
from .definitions import MatchResult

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

        Args:
            audio_embedding: A single (D,) or (1, D) tensor.
            top_k: The number of results to return. If None, returns all.

        Returns:
            A list of MatchResult objects, sorted from best to worst score.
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
        num_commands = len(self.command_bank)
        best_scores = torch.full((num_commands,), -1.0, device=similarities.device)
        best_template_indices = torch.full((num_commands,), -1, dtype=torch.long)

        template_scores = similarities.squeeze(0)
        
        for i, score in enumerate(template_scores):
            command_idx = self.command_bank.template_to_command[i]
            if score > best_scores[command_idx]:
                best_scores[command_idx] = score
                best_template_indices[command_idx] = i

        # 4. Sort commands by their best score
        sorted_scores, sorted_command_indices = torch.sort(best_scores, descending=True)

        # 5. Construct MatchResult objects
        results = []
        for i in range(num_commands):
            score = sorted_scores[i].item()
            if score < -0.5:  # Filter out commands that were not matched at all
                continue

            command_idx = sorted_command_indices[i].item()
            template_idx = best_template_indices[command_idx].item()
            
            command = self.command_bank.commands[command_idx]
            
            result = MatchResult(
                text=command.text,
                matched_text=self.command_bank.template_texts[template_idx],
                score=score,
                index=command_idx,
                command=command,
            )
            results.append(result)

        # 6. Return top_k results
        if top_k is not None:
            return results[:top_k]
        
        return results
