# Copyright (c) 2025 Amphion.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""
DAC encoder/decoder (https://github.com/descriptinc/descript-audio-codec) with
IN-HC's two quantizers: a semantic quantizer and an acoustic residual quantizer
on what the semantic stream leaves, each wrapped in ConvNeXt adapters.
"""
import math
from typing import List, Union

import numpy as np
import torch
import torch.nn.functional as F
from audiotools.ml import BaseModel
from easydict import EasyDict as edict
from torch import nn

from .cnn import ConvNeXtBlock
from .dac_layers import Snake1d, WNConv1d, WNConvTranspose1d
from .dac_quantize import ResidualVectorQuantize


def init_weights(m):
    if isinstance(m, nn.Conv1d):
        nn.init.trunc_normal_(m.weight, std=0.02)
        nn.init.constant_(m.bias, 0)


def pad_to_length(x, length, pad_value=0):
    """Right-pad (or trim) the last dimension to `length`."""
    if length > x.shape[-1]:
        return F.pad(x, (0, length - x.shape[-1]), value=pad_value)
    return x[..., :length]


class ResidualUnit(nn.Module):
    def __init__(self, dim: int = 16, dilation: int = 1):
        super().__init__()
        pad = ((7 - 1) * dilation) // 2
        self.block = nn.Sequential(
            Snake1d(dim),
            WNConv1d(dim, dim, kernel_size=7, dilation=dilation, padding=pad),
            Snake1d(dim),
            WNConv1d(dim, dim, kernel_size=1),
        )

    def forward(self, x):
        y = self.block(x)
        pad = (x.shape[-1] - y.shape[-1]) // 2
        if pad > 0:
            x = x[..., pad:-pad]
        return x + y


class EncoderBlock(nn.Module):
    def __init__(self, dim: int = 16, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            ResidualUnit(dim // 2, dilation=1),
            ResidualUnit(dim // 2, dilation=3),
            ResidualUnit(dim // 2, dilation=9),
            Snake1d(dim // 2),
            WNConv1d(
                dim // 2,
                dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, d_model: int = 64, strides: list = [2, 4, 8, 8], d_latent: int = 64):
        super().__init__()
        self.block = [WNConv1d(1, d_model, kernel_size=7, padding=3)]
        # EncoderBlocks double the channels as they downsample by `stride`
        for stride in strides:
            d_model *= 2
            self.block += [EncoderBlock(d_model, stride=stride)]
        self.block += [
            Snake1d(d_model),
            WNConv1d(d_model, d_latent, kernel_size=3, padding=1),
        ]
        self.block = nn.Sequential(*self.block)
        self.enc_dim = d_model

    def forward(self, x):
        return self.block(x)


class DecoderBlock(nn.Module):
    def __init__(self, input_dim: int = 16, output_dim: int = 8, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            Snake1d(input_dim),
            WNConvTranspose1d(
                input_dim,
                output_dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
            ResidualUnit(output_dim, dilation=1),
            ResidualUnit(output_dim, dilation=3),
            ResidualUnit(output_dim, dilation=9),
        )

    def forward(self, x):
        return self.block(x)


class Decoder(nn.Module):
    def __init__(self, input_channel, channels, rates, d_out: int = 1):
        super().__init__()
        layers = [WNConv1d(input_channel, channels, kernel_size=7, padding=3)]
        for i, stride in enumerate(rates):
            input_dim = channels // 2**i
            output_dim = channels // 2 ** (i + 1)
            layers += [DecoderBlock(input_dim, output_dim, stride)]
        layers += [
            Snake1d(output_dim),
            WNConv1d(output_dim, d_out, kernel_size=7, padding=3),
            nn.Tanh(),
        ]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


def _adapter(enabled, dim, is_causal):
    """Five ConvNeXt blocks, or the identity."""
    if not enabled:
        return nn.Identity()
    return nn.Sequential(
        *[ConvNeXtBlock(dim=dim, intermediate_dim=2048, is_causal=is_causal) for _ in range(5)]
    )


class DAC(BaseModel):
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
        distill_semantic_encoder: bool = True,
        distill_semantic_decoder: bool = False,
        distill_acoustic_encoder: bool = False,
        distill_acoustic_decoder: bool = False,
        is_causal: bool = False,
    ):
        super().__init__()
        self.encoder_dim = encoder_dim
        self.encoder_rates = encoder_rates
        self.decoder_dim = decoder_dim
        self.decoder_rates = decoder_rates
        self.sample_rate = sample_rate
        if latent_dim is None:
            latent_dim = encoder_dim * (2 ** len(encoder_rates))
        self.latent_dim = latent_dim
        self.hop_length = np.prod(encoder_rates)
        self.n_codebooks = n_codebooks
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim

        self.encoder = Encoder(encoder_dim, encoder_rates, latent_dim)
        # codebook 0: the semantic quantizer (never dropped)
        self.quantizer_semantic = ResidualVectorQuantize(
            input_dim=latent_dim,
            n_codebooks=1,
            codebook_size=semantic_codebook_size,
            codebook_dim=semantic_codebook_dim,
            quantizer_dropout=False,
        )
        # codebooks 1..n-1: the acoustic residual quantizer
        self.quantizer_acoustic = ResidualVectorQuantize(
            input_dim=latent_dim,
            n_codebooks=n_codebooks - 1,
            codebook_size=codebook_size,
            codebook_dim=codebook_dim,
            quantizer_dropout=quantizer_dropout,
        )
        self.decoder = Decoder(latent_dim, decoder_dim, decoder_rates)
        self.apply(init_weights)

        # ConvNeXt adapters before/after each quantizer
        self.convnext_encoder = _adapter(distill_semantic_encoder, latent_dim, is_causal)
        self.convnext_decoder = _adapter(distill_semantic_decoder, latent_dim, is_causal)
        self.convnext_encoder_acoustic = _adapter(distill_acoustic_encoder, latent_dim, is_causal)
        self.convnext_decoder_acoustic = _adapter(distill_acoustic_decoder, latent_dim, is_causal)

    def preprocess(self, audio_data, sample_rate):
        if sample_rate is None:
            sample_rate = self.sample_rate
        assert sample_rate == self.sample_rate
        length = audio_data.shape[-1]
        right_pad = math.ceil(length / self.hop_length) * self.hop_length - length
        return nn.functional.pad(audio_data, (0, right_pad))

    def encode(self, audio_data: torch.Tensor, sample_rate=24000, n_quantizers: int = None):
        """Audio [B, 1, T] -> (semantic codes [B, 1, T'], acoustic codes [B, n-1, T'] or None).

        `n_quantizers` counts the semantic codebook; None means all of them.
        """
        assert not self.training
        z = self.encoder(self.preprocess(audio_data, sample_rate))

        z_semantic, codes_semantic, _, _, _, _ = self.quantizer_semantic(
            self.convnext_encoder(z), n_quantizers=None, possibly_no_quantizer=False
        )
        z_semantic = self.convnext_decoder(z_semantic)

        n_acoustic = None if n_quantizers is None else n_quantizers - 1
        if n_acoustic is not None and n_acoustic <= 0:
            return codes_semantic, None
        _, codes_acoustic, _, _, _, _ = self.quantizer_acoustic(
            self.convnext_encoder_acoustic(z - z_semantic),
            n_quantizers=n_acoustic,
            possibly_no_quantizer=False,
        )
        return codes_semantic, codes_acoustic

    def decode_from_codes(self, acoustic_codes: torch.Tensor, semantic_codes: torch.Tensor):
        """(acoustic codes [B, k, T'] or None, semantic codes [B, 1, T']) -> audio [B, 1, T]."""
        z = self.convnext_decoder(self.quantizer_semantic.from_codes(semantic_codes)[0])
        if acoustic_codes is not None:
            z = z + self.convnext_decoder_acoustic(self.quantizer_acoustic.from_codes(acoustic_codes)[0])
        return self.decoder(z)

    def forward(
        self,
        audio_data: torch.Tensor,
        sample_rate: int = None,
        n_quantizers: int = None,
        bypass_quantize: bool = False,
        possibly_no_quantizer: bool = False,
    ):
        """Training forward. bypass_quantize switches the acoustic quantizer off,
        so the decoder reconstructs from the semantic codebook alone.

        Returns (semantic, acoustic) dicts; acoustic["x"] is the decoded audio.
        """
        length = audio_data.shape[-1]
        z = self.encoder(self.preprocess(audio_data, sample_rate))

        (
            z_semantic,
            semantic_codes,
            semantic_latents,
            semantic_commitment_loss,
            semantic_codebook_loss,
            semantic_first_layer_quantized,
        ) = self.quantizer_semantic(
            self.convnext_encoder(z), n_quantizers, possibly_no_quantizer=possibly_no_quantizer
        )
        z_semantic = self.convnext_decoder(z_semantic)

        if bypass_quantize:
            z_acoustic = 0.0
            acoustic_codes = acoustic_latents = acoustic_first_layer_quantized = None
            acoustic_commitment_loss = acoustic_codebook_loss = 0.0
        else:
            (
                z_acoustic,
                acoustic_codes,
                acoustic_latents,
                acoustic_commitment_loss,
                acoustic_codebook_loss,
                acoustic_first_layer_quantized,
            ) = self.quantizer_acoustic(
                self.convnext_encoder_acoustic(z - z_semantic),
                n_quantizers,
                possibly_no_quantizer=possibly_no_quantizer,
            )
            z_acoustic = self.convnext_decoder_acoustic(z_acoustic)

        x = pad_to_length(self.decoder(z_semantic + z_acoustic), length)

        semantic = edict(
            {
                "x": z_semantic,
                "codes": semantic_codes,
                "latents": semantic_latents,
                "penalty": semantic_commitment_loss,
                "vq/codebook_loss": semantic_codebook_loss,
                "metrics": {},
                "bypassed_quantize": bypass_quantize,
                "first_layer_quantized": semantic_first_layer_quantized,
            }
        )
        acoustic = edict(
            {
                "x": x,
                "z": z_acoustic,
                "codes": acoustic_codes,
                "latents": acoustic_latents,
                "penalty": acoustic_commitment_loss,
                "vq/codebook_loss": acoustic_codebook_loss,
                "metrics": {},
                "first_layer_quantized": acoustic_first_layer_quantized,
            }
        )
        return semantic, acoustic
