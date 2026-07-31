
import sys
from pathlib import Path
from typing import List, Dict, Any

# --- Resolve module name collision ---
# This ensures that the local 'clap-ipa' module is imported instead of any
# system-wide 'clap' library. The path is relative to this file's location.
# _project_root = Path(__file__).resolve().parent.parent.parent.parent
# _clap_path = _project_root / "clap-ipa"
# if str(_clap_path) not in sys.path:
#     sys.path.insert(0, str(_clap_path))

import numpy as np
import torch
import torch.nn.functional as F
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    DebertaV2Tokenizer,
    T5ForConditionalGeneration,
    WhisperConfig,
)
from clap.encoders import PhoneEncoder, SpeechEncoder


class ClapIpaEncoder:
    """
    Encoder for generating embeddings from audio and IPA text using CLAP-IPA models.
    This class is responsible for loading the necessary models and providing
    methods to encode audio and text into a common embedding space.
    """

    def __init__(
        self,
        speech_model_path: str = "anyspeech/clap-ipa-tiny-speech",
        phone_model_path: str = "anyspeech/clap-ipa-tiny-phone",
        g2p_model_path: str = "charsiu/g2p_multilingual_byT5_tiny_16_layers_100",
        ipa_tokenizer_path: str = "charsiu/IPATokenizer",
        speech_processor_path: str = "openai/whisper-base",
        g2p_tokenizer_path: str = "google/byt5-small",
        device: str = None,
    ):
        """
        Initializes the encoder with model paths and device.
        Models are not loaded until .load() is called.
        """
        print("Initializing ClapIpaEncoder...")
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        print(f"ClapIpaEncoder using device: {self.device}")

        self.speech_model_path = speech_model_path
        self.phone_model_path = phone_model_path
        self.g2p_model_path = g2p_model_path
        self.ipa_tokenizer_path = ipa_tokenizer_path
        self.speech_processor_path = speech_processor_path
        self.g2p_tokenizer_path = g2p_tokenizer_path

        self.speech_encoder: SpeechEncoder = None
        self.phone_encoder: PhoneEncoder = None
        self.g2p_model: T5ForConditionalGeneration = None
        self.ipa_tokenizer: DebertaV2Tokenizer = None
        self.speech_processor = None
        self.g2p_tokenizer = None
        
        self.sample_rate = 16000

    def load(self):
        """Load all models from Hugging Face or cache."""
        if self.speech_encoder is not None:
            print("Models already loaded.")
            return

        print("Loading CLAP-IPA models...")
        self.phone_encoder = (
            PhoneEncoder.from_pretrained(self.phone_model_path)
            .eval()
            .to(self.device)
        )

        # Create a pristine config to avoid conflicts with other transformer models
        proj_size = self.phone_encoder.config.proj_size
        speech_config = WhisperConfig.from_pretrained(self.speech_model_path)
        speech_config._attn_implementation = "eager"
        speech_config.proj_size = proj_size

        self.speech_encoder = (
            SpeechEncoder.from_pretrained(
                self.speech_model_path, config=speech_config
            )
            .eval()
            .to(self.device)
        )
        self.g2p_model = (
            T5ForConditionalGeneration.from_pretrained(self.g2p_model_path)
            .eval()
            .to(self.device)
        )
        self.ipa_tokenizer = DebertaV2Tokenizer.from_pretrained(
            self.ipa_tokenizer_path
        )
        self.speech_processor = AutoProcessor.from_pretrained(
            self.speech_processor_path
        )
        self.g2p_tokenizer = AutoTokenizer.from_pretrained(
            self.g2p_tokenizer_path
        )
        print("CLAP-IPA models loaded.")

    def text_to_ipa(self, text: str, lang_code: str) -> str:
        """Converts a single text string to its IPA representation."""
        if self.g2p_model is None or self.g2p_tokenizer is None:
            raise RuntimeError("G2P models are not loaded. Call .load() first.")

        prompt = f"<{lang_code}>: {text}"
        encoded = self.g2p_tokenizer(
            [prompt], padding=True, add_special_tokens=False, return_tensors="pt"
        ).to(self.device)

        with torch.inference_mode():
            predicted_ids = self.g2p_model.generate(**encoded, num_beams=1, max_length=64)
        
        pronunciations = self.g2p_tokenizer.batch_decode(predicted_ids, skip_special_tokens=True)
        ipa = " ".join([p.strip() for p in pronunciations if p.strip()])

        if not ipa:
            raise RuntimeError(f"G2P returned empty for '{text}'.")

        return ipa

    def encode_text(self, ipa_texts: List[str]) -> torch.Tensor:
        """
        Encodes a list of IPA strings into a tensor of normalized embeddings.
        """
        if self.phone_encoder is None:
            raise RuntimeError("Models not loaded. Call .load() first.")

        phone_batch = self.ipa_tokenizer(
            ipa_texts,
            return_attention_mask=True,
            return_token_type_ids=False,
            add_special_tokens=False,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.inference_mode():
            phone_output = self.phone_encoder(**phone_batch, return_dict=True)
            text_embeddings = F.normalize(phone_output.pooler_output, dim=-1)
        
        return text_embeddings

    def encode_audio(self, audio_clips: List[np.ndarray]) -> torch.Tensor:
        """
        Encodes a list of audio clips (as numpy arrays) into a tensor of normalized embeddings.
        """
        if self.speech_encoder is None or self.speech_processor is None:
            raise RuntimeError("Models not loaded. Call .load() first.")

        speech_batch = self.speech_processor(
            list(audio_clips),
            sampling_rate=self.sample_rate,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
        )

        input_feature_length = (
            speech_batch["input_features"].shape[-1]
        )

        attention_mask = speech_batch[
            "attention_mask"
        ]

        mask_length = attention_mask.shape[-1]

        if mask_length > input_feature_length:
            attention_mask = attention_mask[
                ...,
                :input_feature_length,
            ]
        elif mask_length < input_feature_length:
            attention_mask = F.pad(
                attention_mask,
                (
                    0,
                    input_feature_length
                    - mask_length,
                ),
                value=0,
            )

        speech_batch["attention_mask"] = (
            attention_mask
        )

        speech_batch = speech_batch.to(
            self.device
        )

        with torch.inference_mode():
            speech_output = self.speech_encoder(**speech_batch, return_dict=True)
            audio_embeddings = F.normalize(speech_output.pooler_output, dim=-1)
            
        return audio_embeddings
