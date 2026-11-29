"""IN-HC: load the released codec and encode / decode speech at any number of codebooks.

    import torchaudio
    from hybridcodec.inhc import INHC

    codec = INHC.from_pretrained("checkpoints/IN-HC", device="cuda")   # or "inhc-submission/IN-HC"
    wav, sr = torchaudio.load("speech.wav")
    codes = codec.encode(wav, sr, n_codebooks=8)   # LongTensor [B, 8, T'], 25 Hz, semantic first
    audio = codec.decode(codes)                    # FloatTensor [B, 1, T] at 24 kHz
    INHC.kbps(8)                                   # 2.1

Codebook 0 is the semantic codebook (16,384 entries, 14 bits); codebooks 1-11 are the acoustic
residual quantizer (1,024 entries, 10 bits each). Any prefix of 1-12 codebooks decodes, at
0.35 + 0.25 (n - 1) kbps. Encoding with n codebooks gives the first n codes of a full encode.

On CUDA the model runs under fp16 autocast by default; pass autocast=False for fp32.
"""
import os
from contextlib import nullcontext

import torch
import torchaudio

SAMPLE_RATE = 24000
FRAME_RATE = 25
N_CODEBOOKS = 12
WEIGHTS = "model.safetensors"
CONFIG = "config.yaml"


def _check_not_lfs_pointer(path):
    """A clone made without Git LFS holds a ~130-byte pointer file instead of the weights."""
    if os.path.getsize(path) < 1024:
        with open(path, "rb") as f:
            if f.read(64).startswith(b"version https://git-lfs"):
                raise RuntimeError(
                    f"{path} is a Git LFS pointer, not the weights. Install git-lfs and run "
                    "`git lfs pull` in the repository, or load the Hugging Face copy instead."
                )


class INHC:
    def __init__(self, model, device="cpu", autocast=True):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.autocast = autocast
        if self.device.type == "cuda":
            # The first CUDA call of a process can run different kernels than
            # later ones; a short warm-up makes codes reproducible from the start.
            self.decode(self.encode(torch.zeros(1, SAMPLE_RATE)))

    @classmethod
    def from_pretrained(cls, name_or_path, device="cpu", autocast=True, revision=None):
        """name_or_path: a local directory holding config.yaml and model.safetensors, or a
        Hugging Face model id (downloaded with huggingface_hub)."""
        import hydra
        import safetensors.torch
        from omegaconf import OmegaConf

        path = name_or_path
        if not os.path.isdir(path):
            from huggingface_hub import snapshot_download

            path = snapshot_download(name_or_path, revision=revision, allow_patterns=[CONFIG, WEIGHTS])
        weights = os.path.join(path, WEIGHTS)
        _check_not_lfs_pointer(weights)
        cfg = OmegaConf.load(os.path.join(path, CONFIG))
        model = hydra.utils.instantiate(cfg.model)
        safetensors.torch.load_model(model, weights, strict=True)
        return cls(model, device=device, autocast=autocast)

    @staticmethod
    def kbps(n_codebooks):
        if not 1 <= n_codebooks <= N_CODEBOOKS:
            raise ValueError(f"n_codebooks must be 1..{N_CODEBOOKS}")
        return FRAME_RATE * (14 + 10 * (n_codebooks - 1)) / 1000

    def _ctx(self):
        if self.autocast and self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.float16)
        return nullcontext()

    @staticmethod
    def _batch(wav):
        """[T] | [C, T] | [B, C, T] -> mono [B, 1, T]."""
        if wav.dim() == 1:
            wav = wav[None, None]
        elif wav.dim() == 2:
            wav = wav.mean(0, keepdim=True)[None]
        elif wav.dim() == 3:
            wav = wav.mean(1, keepdim=True)
        else:
            raise ValueError(f"expected [T], [C, T] or [B, C, T], got {tuple(wav.shape)}")
        return wav

    @torch.no_grad()
    def encode(self, wav, sample_rate=SAMPLE_RATE, n_codebooks=N_CODEBOOKS):
        """Waveform -> codes [B, n_codebooks, T'] (int64, semantic codebook first)."""
        if not 1 <= n_codebooks <= N_CODEBOOKS:
            raise ValueError(f"n_codebooks must be 1..{N_CODEBOOKS}")
        wav = self._batch(wav.float())
        if sample_rate != SAMPLE_RATE:
            wav = torchaudio.functional.resample(wav, sample_rate, SAMPLE_RATE)
        with self._ctx():
            semantic, acoustic = self.model.encode(
                wav.to(self.device), sample_rate=SAMPLE_RATE, num_quantizers=n_codebooks
            )
        codes = semantic if acoustic is None else torch.cat([semantic, acoustic], dim=1)
        return codes.long()

    @torch.no_grad()
    def decode(self, codes):
        """codes [B, n, T'] (1 <= n <= 12, semantic first) -> waveform [B, 1, T] float32, 24 kHz."""
        if codes.dim() != 3 or not 1 <= codes.shape[1] <= N_CODEBOOKS:
            raise ValueError(f"expected codes [B, 1..{N_CODEBOOKS}, T], got {tuple(codes.shape)}")
        codes = codes.to(self.device).long()
        acoustic = codes[:, 1:] if codes.shape[1] > 1 else None
        with self._ctx():
            audio = self.model.decode_from_codes(codes[:, :1], acoustic)
        return audio.float()
