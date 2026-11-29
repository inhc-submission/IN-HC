#!/usr/bin/env python3
"""IN-HC (HybridCodec) as an OmniVoice audio tokenizer (inference only).

Exposes the slice of the ``HiggsAudioV2TokenizerModel`` interface that
``OmniVoice.generate()`` uses -- ``encode(wav).audio_codes``,
``decode(codes).audio_values``, ``config.frame_rate``, ``config.hop_length``
and ``device`` -- so a model trained on IN-HC tokens can clone voices and
decode its output without other changes to the generation code.

``OmniVoice.from_pretrained`` uses it when the checkpoint directory holds a
``hybridcodec.json`` file naming the codec::

    {"codec": "inhc-submission/IN-HC"}          # Hugging Face id or local directory

The codec package (``codec/`` in this repository) must be installed. Codes are
stacked semantic-first into ``[B, C, T]`` (1 x 16384 semantic + up to 11 x 1024
acoustic, 25 Hz at 24 kHz), with the same fp16 autocast on CUDA that
``omnivoice/scripts/extract_hybridcodec_tokens.py`` used to make the training
tokens.
"""

import json
from types import SimpleNamespace

import torch

CONFIG_NAME = "hybridcodec.json"


class HybridCodecAudioTokenizer:
    def __init__(self, codec: str, device="cuda", num_codebooks: int = 12):
        from hybridcodec.inhc import FRAME_RATE, SAMPLE_RATE, INHC

        self.codec = INHC.from_pretrained(codec, device=device, autocast=True)
        self.model = self.codec.model
        # A model trained on the first N codebooks gets N-codebook prompts.
        self.num_codebooks = num_codebooks
        self.config = SimpleNamespace(
            sample_rate=SAMPLE_RATE,
            hop_length=SAMPLE_RATE // FRAME_RATE,
            frame_rate=FRAME_RATE,
        )
        self.feature_extractor = SimpleNamespace(sampling_rate=SAMPLE_RATE)

    @classmethod
    def from_config_file(cls, path: str, device="cuda", num_codebooks: int = 12):
        with open(path) as f:
            c = json.load(f)
        return cls(c["codec"], device=device, num_codebooks=num_codebooks)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @torch.no_grad()
    def encode(self, wav: torch.Tensor) -> SimpleNamespace:
        """wav: [B, 1, T] (or [B, T]) at ``config.sample_rate`` -> codes [B, num_codebooks, T']."""
        if wav.dim() == 2:
            wav = wav.unsqueeze(1)
        codes = self.codec.encode(wav, self.config.sample_rate, n_codebooks=12)
        return SimpleNamespace(audio_codes=codes[:, : self.num_codebooks])

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> SimpleNamespace:
        """codes: [B, C, T'] (C <= 12, semantic first) -> waveform [B, 1, T] (float32)."""
        return SimpleNamespace(audio_values=self.codec.decode(codes))
