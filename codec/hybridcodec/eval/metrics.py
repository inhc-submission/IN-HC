"""Speaker similarity (SIM) and UTMOS for decoded codec audio.

SIM has two interchangeable backends, because the two bodies of prior work this
project compares against use different speaker encoders and their scores are NOT
on the same scale:

  rawnet3  (default)  ESPnet-SPK RawNet3, `espnet/voxcelebs12_rawnet3`.
                      What VERSA's `speaker` metric uses, so this reproduces the
                      numbers already in ../versa/results_*.
  ecapa               ECAPA-TDNN over WavLM-Large, weights from
                      wavlm_large_finetune.pth. What A-DMA and F5-TTS use.

Validated on 25 identical files (SED_AED / dev_clean / 1 quantizer, 60k)
against the stored VERSA results in ../versa/results_60k:

    UTMOS          ours 1.6726   VERSA 1.6726     exact
    SIM rawnet3    ours 0.3345   VERSA 0.3323     within VERSA's own +/-0.003
    SIM ecapa      ours 0.2040   -- different encoder, different scale

Both SIM backends are cosine similarity between speaker embeddings; they simply
come from different models. Pick one per table and stay with it -- never mix
rawnet3 and ecapa numbers in one comparison.

Pairing
-------
A-DMA's `run_sim` compares a *generated* utterance against a *speaker prompt* --
two different utterances by one speaker, which is the TTS voice-cloning
question. A codec must instead be compared against its OWN ground-truth
utterance, paired by filename. Both backends here do the latter, matching VERSA.

UTMOS is reference-free (SpeechMOS utmos22_strong), so it needs no ground truth.
"""

import os

import librosa
import torch
import torch.nn.functional as F
from tqdm import tqdm

SR = 16000
AUDIO_EXTS = (".wav", ".flac")
SIM_BACKENDS = ("rawnet3", "ecapa")
RAWNET3_TAG = "espnet/voxcelebs12_rawnet3"


def _load_16k(path, device=None):
    """Mono 16 kHz, loaded exactly the way VERSA and A-DMA's UTMOS do.

    The resampler is NOT an implementation detail here. librosa defaults to
    soxr_hq; torchaudio's Resample defaults to a much cheaper sinc filter, and
    RawNet3 is sensitive enough to the difference to shift SIM substantially --
    measured on one file, 0.4182 (librosa) vs 0.2937 (torchaudio), which is the
    gap between reproducing VERSA's numbers and not. Do not "optimise" this to
    torchaudio.
    """
    wav, sr = librosa.load(path, sr=None, mono=True)
    if sr != SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    t = torch.from_numpy(wav).unsqueeze(0)
    return t if device is None else t.to(device)


class _RawNet3:
    """ESPnet-SPK RawNet3 -- the encoder VERSA's `speaker` metric uses."""

    name = "rawnet3"

    def __init__(self, device="cuda", model_tag=RAWNET3_TAG):
        from espnet2.bin.spk_inference import Speech2Embedding

        self.model = Speech2Embedding.from_pretrained(
            model_tag=model_tag, device=device
        )
        self.device = device

    @torch.no_grad()
    def embed(self, wav):
        # Speech2Embedding wants (T,) or (B, T); ours arrives as (1, T)
        return self.model(wav.squeeze(0).to(self.device)).reshape(1, -1)


class _Ecapa:
    """ECAPA-TDNN over WavLM-Large -- the encoder A-DMA / F5-TTS use."""

    name = "ecapa"

    def __init__(self, ckpt_path, device="cuda"):
        from .ecapa_tdnn import ECAPA_TDNN_SMALL

        model = ECAPA_TDNN_SMALL(feat_dim=1024, feat_type="wavlm_large", config_path=None)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        # The checkpoint carries all 488 fine-tuned WavLM tensors, so whatever
        # s3prl initialised the upstream with is overwritten here.
        model.load_state_dict(state["model"], strict=False)
        self.model = model.eval().to(device)
        self.device = device

    @torch.no_grad()
    def embed(self, wav):
        return self.model(wav.to(self.device))


def load_sim_model(backend="rawnet3", device="cuda", ecapa_ckpt=None,
                   model_tag=RAWNET3_TAG):
    if backend == "rawnet3":
        return _RawNet3(device=device, model_tag=model_tag)
    if backend == "ecapa":
        if not ecapa_ckpt or not os.path.exists(ecapa_ckpt):
            raise SystemExit(
                f"ecapa backend needs --sim-ckpt; not found: {ecapa_ckpt}\n"
                "  huggingface-cli download hidoba/wavlm_large_finetune "
                "wavlm_large_finetune.pth --local-dir eval_models"
            )
        return _Ecapa(ecapa_ckpt, device=device)
    raise SystemExit(f"unknown sim backend {backend!r}; have {list(SIM_BACKENDS)}")


def speaker_similarity(audio_dir, gt_dir, model, quiet=False):
    """Mean cosine similarity between each decoded file and its ground truth.

    Paired by basename. Files with no ground-truth counterpart are counted and
    reported rather than silently dropped -- a large `missing` means the wrong
    --gt-dir was passed.
    """
    names = sorted(f for f in os.listdir(audio_dir) if f.endswith(AUDIO_EXTS))
    sims, missing = [], 0

    for name in tqdm(names, desc="  SIM", leave=False, disable=quiet):
        gt = os.path.join(gt_dir, name)
        if not os.path.exists(gt):
            missing += 1
            continue
        e_gen = model.embed(_load_16k(os.path.join(audio_dir, name)))
        e_ref = model.embed(_load_16k(gt))
        sims.append(F.cosine_similarity(e_gen, e_ref)[0].item())

    if not sims:
        return None, 0, missing
    return sum(sims) / len(sims), len(sims), missing


def load_utmos_model(device="cuda"):
    """SpeechMOS utmos22_strong, as used by A-DMA's eval_utmos.py."""
    predictor = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
    return predictor.to(device).eval()


@torch.no_grad()
def utmos(audio_dir, model, device="cuda", quiet=False):
    """Mean UTMOS over a directory. Reference-free, so no ground truth needed."""
    names = sorted(f for f in os.listdir(audio_dir) if f.endswith(AUDIO_EXTS))
    scores = []

    for name in tqdm(names, desc="  UTMOS", leave=False, disable=quiet):
        wav = _load_16k(os.path.join(audio_dir, name), device)
        scores.append(model(wav, SR).item())

    if not scores:
        return None, 0
    return sum(scores) / len(scores), len(scores)
