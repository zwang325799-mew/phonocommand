
from __future__ import annotations

import warnings
from typing import List, Optional, Sequence, Union

import numpy as np
import torch
from scipy.signal import resample_poly

from .clap_ipa import ClapIpaEncoder
from .command_bank import CommandBank
from .definitions import CommandSpec, MatchResult, MatchStatus, RejectionConfig
from .matcher import NearestMatcher
from .rejection import RejectionPolicy


class PhonoCommand:
    """
    A class to recognize spoken commands from audio.
    """

    def __init__(
        self,
        commands: Sequence[Union[str, CommandSpec]],
        *,
        language: str = "eng",
        rejection: Optional[RejectionConfig] = None,
        device: Optional[str] = None,
        encoder=None,
    ):
        """
        Initializes the PhonoCommand recognizer.

        Args:
            commands: A sequence of command strings or CommandSpec objects.
            language: The default language for commands specified as strings.
            rejection: Configuration for open-set rejection. If None, rejection
                       is disabled (closed-set recognition).
            device: The torch device to run inference on (e.g., "cpu", "cuda").
            encoder: An optional pre-initialized encoder. If None, a default
                     ClapIpaEncoder will be created.
        """
        if encoder is None:
            self.encoder = ClapIpaEncoder(device=device)
        else:
            self.encoder = encoder
        self.encoder.load()

        self._command_bank: Optional[CommandBank] = None
        self._matcher: Optional[NearestMatcher] = None
        self._rejection_config = rejection
        self._rejection_policy: Optional[RejectionPolicy] = None
        self._default_language = language

        self.set_commands(commands)

    def set_commands(self, commands: Sequence[Union[str, CommandSpec]]) -> None:
        """
        Updates the set of commands to be recognized.

        This operation is efficient and does not require reloading the model.

        Args:
            commands: A sequence of command strings or CommandSpec objects.
        """
        self._command_bank = CommandBank(
            commands, self.encoder, default_language=self._default_language
        )
        self._matcher = NearestMatcher(self._command_bank)
        
        if self._rejection_config and self._command_bank:
            self._rejection_policy = RejectionPolicy(
                config=self._rejection_config,
                commands=self._command_bank.commands,
                command_templates=self._command_bank.command_templates,
            )
        else:
            self._rejection_policy = None

    def _process_audio(self, audio, sample_rate: int) -> np.ndarray:
        """
        Validates, normalizes, and resamples audio to the format required by the encoder.
        """
        if not hasattr(audio, "__len__") or len(audio) == 0:
            raise ValueError("Input audio cannot be empty.")

        # 1. Convert to numpy float32 array
        if isinstance(audio, list):
            audio = np.array(audio, dtype=np.float32)
        elif isinstance(audio, torch.Tensor):
            audio = audio.numpy().astype(np.float32)
        elif not isinstance(audio, np.ndarray):
            raise TypeError(f"Unsupported audio type: {type(audio)}")

        if audio.dtype != np.float32:
             # Scale integer PCM to [-1, 1]
            if np.issubdtype(audio.dtype, np.integer):
                max_val = np.iinfo(audio.dtype).max
                audio = audio.astype(np.float32) / max_val
            else:
                audio = audio.astype(np.float32)

        # 2. Validate audio data
        if np.isnan(audio).any() or np.isinf(audio).any():
            raise ValueError("Audio data contains NaN or infinite values.")

        # 3. Convert to mono if necessary
        if audio.ndim > 1:
            if audio.ndim == 2 and min(audio.shape) == 1:
                 audio = audio.flatten() # Convert (N, 1) or (1, N) to (N,)
            else:
                warnings.warn(f"Multi-channel audio detected (shape: {audio.shape}). Converting to mono by averaging channels.", UserWarning)
                audio = audio.mean(axis=0) # Average across channels

        # 4. Resample if sample rates differ
        target_sr = self.encoder.sample_rate
        if sample_rate != target_sr:
            audio = resample_poly(audio, up=target_sr, down=sample_rate)
            audio = audio.astype(np.float32)

        return audio


    def match(
        self,
        audio,
        *,
        sample_rate: int,
    ) -> Optional[MatchResult]:
        """
        Finds the best command match for the given audio, applying rejection if configured.

        Args:
            audio: The audio data to analyze. Can be a numpy.ndarray,
                   torch.Tensor, or Python list.
            sample_rate: The sample rate of the input audio.

        Returns:
            A MatchResult object with the outcome. If no commands are registered,
            returns None.
        """
        if not self._matcher or not self._command_bank:
            return None

        processed_audio = self._process_audio(audio, sample_rate)
        audio_embedding = self.encoder.encode_audio([processed_audio])[0]

        # If rejection is disabled, use the old closed-set behavior
        if self._rejection_config is None:
            return self._matcher.match(audio_embedding)

        # Rejection is enabled: get top 2 candidates for policy application
        ranked_candidates = self._matcher.rank_raw(audio_embedding, top_k=2)

        if not ranked_candidates:
            # Create a dummy "no match" result if matcher returns nothing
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

        # Apply the rejection policy
        if not self._rejection_policy:
             raise RuntimeError(
                "Rejection policy was not initialized. This is an internal error."
            )
        return self._rejection_policy.apply(ranked_candidates)

    def rank(
        self,
        audio,
        *,
        sample_rate: int,
        top_k: Optional[int] = None,
    ) -> List[MatchResult]:
        """
        Ranks all registered commands by their similarity to the given audio.

        Args:
            audio: The audio data to analyze. Can be a numpy.ndarray,
                   torch.Tensor, or Python list.
            sample_rate: The sample rate of the input audio.
            top_k: The maximum number of results to return. If None, all
                   commands are ranked and returned.

        Returns:
            A list of MatchResult objects, sorted from best to worst score.
        """
        if not self._matcher:
            return []

        processed_audio = self._process_audio(audio, sample_rate)
        audio_embedding = self.encoder.encode_audio([processed_audio])[0]
        
        # rank() always returns the full ranked list without applying rejection
        return self._matcher.rank(audio_embedding, top_k=top_k)
