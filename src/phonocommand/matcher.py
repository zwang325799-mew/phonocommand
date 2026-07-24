
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Dict
import torch

from .definitions import CommandIntent, CommandTemplate
from .clap_ipa import ClapIpaEncoder

class CommandBank:
    """
    Stores and manages command templates and their pre-computed embeddings.
    """
    def __init__(self, intents: List[CommandIntent], encoder: ClapIpaEncoder):
        self.intents = intents
        self.encoder = encoder
        
        self.templates: List[CommandTemplate] = []
        self.template_to_intent: Dict[int, CommandIntent] = {}
        
        # Flatten all templates from all intents
        for i, intent in enumerate(self.intents):
            for template in intent.templates:
                template_idx = len(self.templates)
                self.templates.append(template)
                self.template_to_intent[template_idx] = intent

        # Generate IPA and embeddings
        self._build_embeddings()

    def _build_embeddings(self):
        """Generates IPA and embeddings for all templates."""
        print(f"Building command bank with {len(self.templates)} templates...")
        
        # Generate IPA if not present
        for template in self.templates:
            if not template.ipa_text:
                template.ipa_text = self.encoder.text_to_ipa(template.text, template.lang_code)
        
        ipa_texts = [t.ipa_text for t in self.templates]
        self.embeddings = self.encoder.encode_text(ipa_texts)
        print("Command bank built successfully.")

    def __len__(self) -> int:
        return len(self.templates)

@dataclass
class MatchResult:
    """Represents a single match result."""
    intent: CommandIntent
    template: CommandTemplate
    score: float

class NearestMatcher:
    """
    Finds the best command match for a given audio embedding using
    nearest-neighbor search based on cosine similarity.
    """
    def __init__(self, command_bank: CommandBank):
        self.command_bank = command_bank

    def match(self, audio_embedding: torch.Tensor) -> Optional[MatchResult]:
        """
        Compares a single audio embedding against all command embeddings.

        Args:
            audio_embedding: A single (1, D) or (D,) tensor.

        Returns:
            The best MatchResult or None if no commands are in the bank.
        """
        if len(self.command_bank) == 0:
            return None

        # Ensure audio_embedding is a 2D tensor for matmul
        if audio_embedding.dim() == 1:
            audio_embedding = audio_embedding.unsqueeze(0)
        
        # Cosine similarity
        similarity = (audio_embedding @ self.command_bank.embeddings.T)
        
        # Find the best score
        best_score, best_idx = torch.max(similarity, dim=1)
        
        best_template_idx = best_idx.item()
        
        result = MatchResult(
            intent=self.command_bank.template_to_intent[best_template_idx],
            template=self.command_bank.templates[best_template_idx],
            score=best_score.item(),
        )
        
        return result
