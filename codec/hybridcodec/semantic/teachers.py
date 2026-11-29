"""The semantic teacher: the SSL model whose features the semantic codebook is
distilled onto during training (data2vec-AQC Large for IN-HC).

Two halves, built from the same TeacherSpec:

  Featurizer   per-utterance feature extraction, runs in the dataloader workers
               (holds no model weights, since the dataset is copied into every worker)
  Teacher      holds the model, runs on GPU in the training loop

`layer` is the output of the Nth transformer block, i.e. HF hidden_states[N]
(hidden_states[0] is the pre-encoder embedding).
"""

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(frozen=True)
class TeacherSpec:
    """How to build one teacher, and what its model expects to be fed."""

    model_factory: Callable      # () -> transformers PreTrainedModel class
    extractor_factory: Callable  # () -> transformers FeatureExtractor class
    input_key: str               # kwarg name the model takes
    dim: int                     # feature width; must equal the codec's latent_dim
    frame_rate: int              # Hz, before the codec's avg_pool downsample


def _data2vec_aqc():
    from transformers import Data2VecAudioModel, Wav2Vec2FeatureExtractor

    # data2vec-AQC's AQC parts are training-only heads; its forward path is
    # stock data2vec-audio, so it loads as a plain HF model once converted
    # (convert_data2vec_aqc_to_hf.py).
    return TeacherSpec(
        model_factory=lambda: Data2VecAudioModel,
        extractor_factory=lambda: Wav2Vec2FeatureExtractor,
        input_key="input_values",
        dim=1024,
        frame_rate=50,
    )


SPECS = {
    "data2vec_aqc": _data2vec_aqc,
}


class Featurizer:
    """Dataset side: mono 16 kHz waveform -> (feature, mask) for one utterance."""

    def __init__(self, spec: TeacherSpec, path: str):
        self.spec = spec
        self.extractor = spec.extractor_factory().from_pretrained(path)

    def __call__(self, wav_16k: torch.Tensor):
        """wav_16k: (T,) or (1, T)."""
        if wav_16k.dim() > 1:
            wav_16k = wav_16k.squeeze(0)
        feats = self.extractor(wav_16k, sampling_rate=16000, return_tensors="pt")
        return feats[self.spec.input_key][0], feats["attention_mask"][0]


class SemanticTeacher:
    """Training side: batched features -> hidden state at `layer`."""

    def __init__(self, spec: TeacherSpec, path: str, layer: int):
        self.spec = spec
        self.layer = layer
        self.model = spec.model_factory().from_pretrained(path).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @property
    def dim(self):
        return self.spec.dim

    @property
    def frame_rate(self):
        return self.spec.frame_rate

    def to(self, device):
        self.model = self.model.to(device)
        return self

    def encode(self, input_features, attention_mask):
        """(B, T, ...) -> (B, T', C), the raw (unnormalised) hidden state at `layer`, fp32."""
        out = self.model(
            **{self.spec.input_key: input_features},
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        return out.hidden_states[self.layer].float()


def _spec(name: str) -> TeacherSpec:
    if name not in SPECS:
        raise KeyError(f"unknown semantic teacher {name!r}; have {sorted(SPECS)}")
    return SPECS[name]()


def build_featurizer(name: str, path: str) -> Featurizer:
    """Dataloader side. Holds no model weights."""
    return Featurizer(_spec(name), path)


def build_teacher(name: str, path: str, layer: int) -> SemanticTeacher:
    """Training side. Holds the SSL model."""
    return SemanticTeacher(_spec(name), path, layer)
