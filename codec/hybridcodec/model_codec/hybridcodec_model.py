# Copyright (c) 2025 Amphion.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""HybridCodec (SED_AED): the IN-HC codec model."""
import random
from typing import List, Union

import torch
from torch import nn

from .dac_model import DAC


class HybridCodec(nn.Module):
    """DAC encoder/decoder with a semantic codebook (distilled from an SSL
    teacher during training) and an acoustic residual quantizer.

    Codes are [B, n, T] at sample_rate / prod(encoder_rates) Hz: codebook 0 is
    semantic, codebooks 1..n-1 acoustic. Any prefix of the codebooks decodes.
    """

    def __init__(
        self,
        encoder_dim: int = 64,
        encoder_rates: List[int] = [2, 4, 8, 8],
        latent_dim: int = None,
        decoder_dim: int = 1536,
        decoder_rates: List[int] = [8, 8, 4, 2],
        n_codebooks: int = 9,
        codebook_size: int = 1024,
        semantic_codebook_size: int = 16384,
        codebook_dim: Union[int, list] = 8,
        semantic_codebook_dim: int = 8,
        quantizer_dropout: float = 0.0,
        sample_rate: int = 44100,
        is_causal: bool = False,
        distill_semantic_encoder: bool = True,
        distill_semantic_decoder: bool = False,
        distill_acoustic_encoder: bool = False,
        distill_acoustic_decoder: bool = False,
        semantic_downsample_factor: int = 2,
    ):
        super().__init__()
        # teacher frames per codec frame (50 Hz teacher -> 25 Hz codec)
        self.semantic_downsample_factor = semantic_downsample_factor
        self.encoder_rates = encoder_rates
        self.dac = DAC(
            encoder_dim=encoder_dim,
            encoder_rates=encoder_rates,
            latent_dim=latent_dim,
            decoder_dim=decoder_dim,
            decoder_rates=decoder_rates,
            n_codebooks=n_codebooks,
            codebook_size=codebook_size,
            semantic_codebook_size=semantic_codebook_size,
            codebook_dim=codebook_dim,
            semantic_codebook_dim=semantic_codebook_dim,
            quantizer_dropout=quantizer_dropout,
            sample_rate=sample_rate,
            distill_semantic_encoder=distill_semantic_encoder,
            distill_semantic_decoder=distill_semantic_decoder,
            distill_acoustic_encoder=distill_acoustic_encoder,
            distill_acoustic_decoder=distill_acoustic_decoder,
            is_causal=is_causal,
        )

    @torch.no_grad()
    def encode(self, audio_data, num_quantizers=None, sample_rate=24000):
        """Audio [B, 1, T] -> (semantic codes [B, 1, T'], acoustic codes [B, n-1, T'] or None)."""
        assert not self.training
        return self.dac.encode(audio_data, sample_rate=sample_rate, n_quantizers=num_quantizers)

    @torch.no_grad()
    def decode_from_codes(self, semantic_codes, acoustic_codes):
        """semantic codes [B, 1, T'] and acoustic codes [B, k, T'] (or None) -> audio [B, 1, T]."""
        return self.dac.decode_from_codes(acoustic_codes, semantic_codes)

    def forward(
        self,
        audio_data: torch.Tensor,
        sample_rate: int = 24000,
        n_quantizers: int = None,
        bypass_quantize_rate: float = 0.125,
        possibly_no_quantizer: bool = False,
    ):
        """Training forward; returns (acoustic, semantic) dicts. On a
        `bypass_quantize_rate` fraction of steps the acoustic quantizer is
        bypassed, which trains decoding from the semantic codebook alone."""
        bypass_quantize = self.training and random.random() < bypass_quantize_rate
        if n_quantizers == 1:
            bypass_quantize = True
        semantic, acoustic = self.dac(
            audio_data,
            sample_rate,
            n_quantizers,
            bypass_quantize=bypass_quantize,
            possibly_no_quantizer=possibly_no_quantizer,
        )
        return acoustic, semantic
