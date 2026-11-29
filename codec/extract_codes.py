"""
Extract HybridCodec tokens for LLM-based TTS, and decode tokens back to audio.

Two modes, one checkpoint:

  encode : audio -> discrete codes (what an LM is trained to predict)
  decode : discrete codes -> audio (what turns an LM's output back into speech)

Code layout of IN-HC (25 Hz), per utterance:

  semantic  [1, T]   16384-entry semantic codebook
  acoustic  [11, T]  residual acoustic codebooks, 1024 entries each

T is 25 frames/sec of audio. Both tensors are saved together in one .pt per
utterance, so a TTS dataloader can pick whichever stage it needs.

Examples
--------
# extract codes (and reconstructed audio, to eyeball that the checkpoint is sane)
python extract_codes.py encode \
    --ckpt ../checkpoints/IN-HC \
    --wav-scp ../eval/test_sets/hindi/wav.scp \
    --out-dir codes/hindi --save-audio

# decode codes an LM produced (or the ones just extracted) back to waveform
python extract_codes.py decode \
    --ckpt <same checkpoint> \
    --codes-dir codes/hindi/codes \
    --out-dir codes/hindi/resynth
"""
import argparse
import os
import sys
import warnings
from contextlib import nullcontext

import torch
import torchaudio
from tqdm import tqdm

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_ROOT)

SAMPLE_RATE = 24000
# arms.sh maps every SED_AED variant (including the d2vaqc / indic ones) to this
DEFAULT_CONFIG = "hybridcodec_25hz_16384_1024_12vq_SED_AED.yaml"


def resolve_ckpt(path):
    """Accept either an accelerate checkpoint dir or the model.safetensors itself."""
    if os.path.isdir(path):
        candidate = os.path.join(path, "model.safetensors")
        if not os.path.exists(candidate):
            raise FileNotFoundError(
                f"no model.safetensors in {path} (model_1.safetensors is the "
                "discriminator, not the codec)"
            )
        return candidate
    if not os.path.exists(path):
        raise FileNotFoundError(f"checkpoint not found: {path}")
    return path


def load_model(config_name, ckpt_path, device):
    import hydra
    import safetensors.torch
    from hydra import initialize_config_dir

    with initialize_config_dir(
        version_base="1.3", config_dir=os.path.join(REPO_ROOT, "hybridcodec/conf/model")
    ):
        cfg = hydra.compose(config_name=config_name, overrides=[])
        model = hydra.utils.instantiate(cfg.model)

    print(f"Loading {ckpt_path}")
    safetensors.torch.load_model(model, ckpt_path)
    model = model.to(device).eval()

    return model


def ctx(autocast, device):
    if autocast and "cuda" in str(device):
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def read_wav_scp(path):
    utts = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                utts.append(tuple(parts))
    return utts


def load_audio(path, device):
    audio, sr = torchaudio.load(path)
    if sr != SAMPLE_RATE:
        audio = torchaudio.functional.resample(audio, sr, SAMPLE_RATE)
    if audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)
    return audio.reshape(1, 1, -1).to(device)


@torch.no_grad()
def cmd_encode(args):
    device = args.device
    model = load_model(args.config, resolve_ckpt(args.ckpt), device)

    if args.wav_scp:
        utts = read_wav_scp(args.wav_scp)
    else:
        utts = [(os.path.splitext(os.path.basename(p))[0], p) for p in args.wav]
    print(f"{len(utts)} utterances")

    code_dir = os.path.join(args.out_dir, "codes")
    os.makedirs(code_dir, exist_ok=True)
    if args.save_audio:
        audio_dir = os.path.join(args.out_dir, "audio")
        os.makedirs(audio_dir, exist_ok=True)

    for uttid, path in tqdm(utts):
        out_path = os.path.join(code_dir, f"{uttid}.pt")
        if os.path.exists(out_path) and not args.overwrite:
            continue
        try:
            audio = load_audio(path, device)
            with ctx(not args.no_autocast, device):
                semantic, acoustic = model.encode(
                    audio, sample_rate=SAMPLE_RATE, num_quantizers=args.n_quantizers
                )
            torch.save(
                {
                    "semantic": semantic.squeeze(0).cpu(),          # [1, T]
                    "acoustic": None if acoustic is None else acoustic.squeeze(0).cpu(),  # [n_q-1, T]
                    "sample_rate": SAMPLE_RATE,
                    "frame_rate": 25,
                    "n_quantizers": args.n_quantizers,
                    "uttid": uttid,
                },
                out_path,
            )
            if args.save_audio:
                with ctx(not args.no_autocast, device):
                    recon = model.decode_from_codes(semantic, acoustic)
                torchaudio.save(
                    os.path.join(audio_dir, f"{uttid}.wav"),
                    recon.to(torch.float32).cpu().squeeze(0),
                    SAMPLE_RATE,
                )
        except Exception as e:
            print(f"error on {uttid}: {e}")


@torch.no_grad()
def cmd_decode(args):
    device = args.device
    model = load_model(args.config, resolve_ckpt(args.ckpt), device)

    files = sorted(f for f in os.listdir(args.codes_dir) if f.endswith(".pt"))
    print(f"{len(files)} code files")
    os.makedirs(args.out_dir, exist_ok=True)

    for fname in tqdm(files):
        uttid = os.path.splitext(fname)[0]
        out_path = os.path.join(args.out_dir, f"{uttid}.wav")
        if os.path.exists(out_path) and not args.overwrite:
            continue
        try:
            blob = torch.load(os.path.join(args.codes_dir, fname), map_location="cpu")
            semantic = blob["semantic"].unsqueeze(0).to(device)
            acoustic = blob["acoustic"]
            if acoustic is not None:
                acoustic = acoustic.unsqueeze(0).to(device)
            with ctx(not args.no_autocast, device):
                audio = model.decode_from_codes(semantic, acoustic)
            torchaudio.save(
                out_path, audio.to(torch.float32).cpu().squeeze(0), SAMPLE_RATE
            )
        except Exception as e:
            print(f"error on {uttid}: {e}")


def main():
    # Shared options live on a parent parser so they can be passed *after* the
    # subcommand (`encode --ckpt ...`), which is how the examples above read.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=DEFAULT_CONFIG,
                        help=f"model config under hybridcodec/conf/model (default: {DEFAULT_CONFIG})")
    common.add_argument("--ckpt", required=True,
                        help="accelerate checkpoint dir, or a model.safetensors path")
    common.add_argument("--out-dir", required=True)
    common.add_argument("--device", default="cuda:0")
    common.add_argument("--no-autocast", action="store_true",
                        help="run fp32; the default fp16 autocast matches infer_audios.py")
    common.add_argument("--overwrite", action="store_true")

    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("encode", parents=[common],
                       help="audio -> codes (+ optional reconstructed audio)")
    src_grp = e.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--wav-scp", help="Kaldi wav.scp: '<uttid> <path>' per line")
    src_grp.add_argument("--wav", nargs="+", help="explicit audio paths")
    e.add_argument("--n-quantizers", type=int, default=None,
                   help="how many of the 12 to keep (default: all)")
    e.add_argument("--save-audio", action="store_true",
                   help="also write the round-tripped waveform")
    e.set_defaults(func=cmd_encode)

    d = sub.add_parser("decode", parents=[common], help="saved codes -> audio")
    d.add_argument("--codes-dir", required=True, help="directory of .pt files from `encode`")
    d.set_defaults(func=cmd_decode)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
