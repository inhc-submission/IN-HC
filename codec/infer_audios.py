"""
Encode + decode a wav.scp through the codec at several numbers of codebooks
(the decode stage of evaluate.py / run_eval.sh).

Example (the released checkpoint):
    python infer_audios.py \
        --config hybridcodec_25hz_16384_1024_12vq_SED_AED.yaml \
        --ckpt   ../checkpoints/IN-HC/model.safetensors \
        --wav-scp ../eval/test_sets/hindi/wav.scp \
        --out-dir inference_audios/released/hindi --device cuda:0

Writes <out-dir>/<n>_quantizer/<basename of the input wav> for every n in
--quantizers. Batch mode zero-pads the utterances of a batch to the longest one
and trims each output back to its input length (fp16 autocast on CUDA). For
one-off use, hybridcodec.inhc.INHC is simpler.
"""
import argparse
import os
import sys
import warnings
from contextlib import nullcontext

import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# Prefer this repo's hybridcodec over anything else on sys.path, regardless of CWD.
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_ROOT)

SAMPLE_RATE = 24000


# ==========================================
#               MODEL LOADING
# ==========================================

def read_wav_scp(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"wav.scp not found at: {filepath}")
    with open(filepath, "r") as f:
        wav_paths = [line.strip().split(maxsplit=1)[-1] for line in f if line.strip()]
    print(f"Loaded {len(wav_paths)} audio paths from {filepath}")
    return wav_paths


def get_model(config_name, model_path):
    import hydra
    from hydra import initialize_config_dir

    with initialize_config_dir(
        version_base="1.3", config_dir=os.path.join(REPO_ROOT, "hybridcodec/conf/model")
    ):
        cfg = hydra.compose(config_name=config_name, overrides=[])
        model = hydra.utils.instantiate(cfg.model)

    if model_path is None:
        warnings.warn("model_path is not given, model will be loaded without weights")
    else:
        print(f"Loading model from {model_path}")
        import safetensors.torch

        safetensors.torch.load_model(model, model_path)
        print("Model loaded successfully")

    model.eval()
    return model




# ==========================================
#             INFERENCE WRAPPER
# ==========================================

class Inference:
    """Encode/decode wrapper (fp16 autocast on CUDA)."""

    def __init__(self, hybridcodec_model, device="cuda", autocast=True):
        if not torch.cuda.is_available() and "cuda" in device:
            warnings.warn("CUDA is not available, switching to CPU.")
            device = "cpu"
        self.model = hybridcodec_model.to(device).eval()
        self.device = device
        self.autocast = autocast
        if "cuda" in device:
            # The first CUDA call of a process can run different kernels than
            # later ones; a short warm-up makes codes reproducible from the start.
            self.decode(*self.encode(torch.zeros(1, 1, SAMPLE_RATE)))

    def _ctx(self):
        if self.autocast and "cuda" in self.device:
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()

    @torch.no_grad()
    def encode(self, audio, sample_rate=SAMPLE_RATE, n_quantizers=None):
        with self._ctx():
            return self.model.encode(
                audio.to(self.device), sample_rate=sample_rate, num_quantizers=n_quantizers
            )

    @torch.no_grad()
    def decode(self, semantic_codes, acoustic_codes):
        semantic_codes = semantic_codes.to(self.device)
        if acoustic_codes is not None:
            acoustic_codes = acoustic_codes.to(self.device)
        with self._ctx():
            audio = self.model.decode_from_codes(semantic_codes, acoustic_codes)
        return audio.to(torch.float32)


# ==========================================
#                  DATA
# ==========================================

class CustomDataset(Dataset):
    def __init__(self, paths, target_sr=SAMPLE_RATE):
        self.paths = paths
        self.target_sr = target_sr

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        try:
            audio, sr = torchaudio.load(self.paths[index])
            if sr != self.target_sr:
                audio = torchaudio.functional.resample(audio, sr, self.target_sr)
            if audio.shape[0] > 1:
                audio = audio.mean(dim=0, keepdim=True)
            return audio, self.target_sr, os.path.basename(self.paths[index])
        except Exception as e:
            print(f"Error loading {self.paths[index]}: {e}")
            return torch.zeros(1, 16000), self.target_sr, "error"


def custom_collate_fn(batch):
    batch = [b for b in batch if b[2] != "error"]
    if not batch:
        return None
    audios, srs, audio_names = zip(*batch)
    audios = [a.T for a in audios]
    audio_lens = [a.size(0) for a in audios]
    padded = pad_sequence(audios, batch_first=True)
    padding_mask = torch.ones(len(audios), padded.size(1), dtype=torch.bool)
    for i, l in enumerate(audio_lens):
        padding_mask[i, :l] = False
    return {
        "audio": padded.transpose(1, 2),
        "audio_name": list(audio_names),
        "audio_len": torch.tensor(audio_lens),
        "padding_mask": padding_mask,
        "sample_rate": srs[0],
    }


# ==========================================
#                  RUNNERS
# ==========================================

def _make_dirs(save_dir, n_quantizers):
    dirs = []
    for n in n_quantizers:
        p = os.path.join(save_dir, f"{n}_quantizer")
        os.makedirs(p, exist_ok=True)
        dirs.append(p)
        print(f"Directory ready: {p}")
    return dirs


def infer_save_audios(inference_model, audio_paths, save_dir, n_quantizers, device):
    quantizer_dirs = _make_dirs(save_dir, n_quantizers)
    for audio_path in tqdm(audio_paths, desc="Processing Audios"):
        audio_name = os.path.basename(audio_path)
        try:
            audio, sr = torchaudio.load(audio_path)
            audio = torchaudio.functional.resample(audio, sr, SAMPLE_RATE)
            if audio.shape[0] > 1:
                audio = audio.mean(dim=0, keepdim=True)
            audio = audio.reshape(1, 1, -1).to(device)
            for n, s_dir in zip(n_quantizers, quantizer_dirs):
                save_path = os.path.join(s_dir, audio_name)
                if os.path.exists(save_path):
                    continue
                sem, ac = inference_model.encode(audio, n_quantizers=n)
                out = inference_model.decode(sem, ac)
                torchaudio.save(save_path, out.cpu().squeeze(0), SAMPLE_RATE)
        except Exception as e:
            print(f"Failed on {audio_name}: {e}")


def infer_save_audios_batch(inference_model, dataloader, save_dir, n_quantizers, resume, device):
    quantizer_dirs = _make_dirs(save_dir, n_quantizers)
    for idx, batch in enumerate(tqdm(dataloader, desc="Processing Batches")):
        if idx < resume or batch is None:
            continue
        audios = batch["audio"].to(device)
        audio_names = batch["audio_name"]
        audio_lens = batch["audio_len"].to(device)
        try:
            for n, s_dir in zip(n_quantizers, quantizer_dirs):
                sem, ac = inference_model.encode(audios, n_quantizers=n)
                out_audios = inference_model.decode(sem, ac)
                finals = [out_audios[i, :, :L].clone() for i, L in enumerate(audio_lens)]
                for audio, audio_name in zip(finals, audio_names):
                    torchaudio.save(os.path.join(s_dir, audio_name), audio.cpu(), SAMPLE_RATE)
        except Exception as e:
            print(f"Batch {idx} failed: {e}")
            print("Failed audios:", audio_names)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True,
                   help="model config filename under hybridcodec/conf/model/")
    p.add_argument("--ckpt", default=None, help="path to model.safetensors")
    p.add_argument("--wav-scp", required=True, help="wav.scp listing input audio")
    p.add_argument("--out-dir", required=True,
                   help="output root; one <n>_quantizer/ subdir is created per count")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--quantizers", default="1,2,4,8,12",
                   help="comma-separated quantizer counts (default: 1,2,4,8,12)")
    p.add_argument("--mode", choices=["batch", "single"], default="batch")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--resume-batch", type=int, default=0,
                   help="skip the first N batches (batch mode only)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--no-autocast", action="store_true", help="disable fp16 autocast")
    return p.parse_args()


def decode_wav_scp(config, ckpt, wav_scp, out_dir, quantizers="1,2,4,8,12",
                   device="cuda:0", mode="batch", batch_size=16, num_workers=4,
                   resume_batch=0, autocast=True):
    """Decode a wav.scp into out_dir/<n>_quantizer/.

    Split out of main() so evaluate.py can run decoding as a stage without
    shelling out; main() is now a thin argparse wrapper over this.
    """
    n_quantizers = [int(x) for x in str(quantizers).split(",") if str(x).strip()]
    print(f"--- Inference on {device} | quantizers={n_quantizers} ---")

    model = get_model(config, ckpt)
    inference = Inference(model, device=device, autocast=autocast)
    wav_paths = read_wav_scp(wav_scp)

    if mode == "batch":
        print(f"Mode: batch (bs={batch_size}) | resuming from batch {resume_batch}")
        loader = DataLoader(
            CustomDataset(wav_paths), batch_size=batch_size, shuffle=False,
            collate_fn=custom_collate_fn, num_workers=num_workers,
        )
        infer_save_audios_batch(inference, loader, out_dir, n_quantizers,
                                resume_batch, device)
    else:
        print("Mode: single file")
        infer_save_audios(inference, wav_paths, out_dir, n_quantizers, device)

    del inference, model
    from hybridcodec.eval.runner import free_cuda

    free_cuda()

    # A batch that raises (CUDA OOM being the common one, e.g. when another job
    # shares the GPU) is caught per-batch above so one failure does not lose the
    # whole run. But that leaves those utterances with no decoded file at all,
    # and nothing downstream would notice: the scoring stages average over the
    # files that exist, so a decode that quietly dropped 10% of the test set
    # reports a confident number over a biased subset. Longer utterances are the
    # ones that OOM, so the subset skews short -- optimistic, exactly the failure
    # score_wer refuses to make. Fail here instead.
    if resume_batch == 0:
        expected = len(wav_paths)
        short = {}
        for n in n_quantizers:
            d = os.path.join(out_dir, f"{n}_quantizer")
            got = len([f for f in os.listdir(d) if f.endswith(".wav")]) if os.path.isdir(d) else 0
            if got != expected:
                short[n] = got
        if short:
            raise RuntimeError(
                "decode incomplete -- refusing to leave a partial test set: "
                + ", ".join(f"{n}_quantizer has {g}/{expected}" for n, g in sorted(short.items()))
                + ". Re-run with a smaller --batch-size (long utterances are the "
                  "ones that fail) or on a less contended GPU."
            )

    print("--- Inference Complete ---")
    return out_dir


def main():
    args = parse_args()
    decode_wav_scp(
        config=args.config, ckpt=args.ckpt, wav_scp=args.wav_scp,
        out_dir=args.out_dir, quantizers=args.quantizers, device=args.device,
        mode=args.mode, batch_size=args.batch_size, num_workers=args.num_workers,
        resume_batch=args.resume_batch, autocast=not args.no_autocast,
    )


if __name__ == "__main__":
    main()
