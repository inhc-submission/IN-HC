#!/usr/bin/env python
"""Parameter count and real-time factor for one checkpoint.

Two modes, measuring different things:

  single   batch size 1 -- true RTF, the latency you would actually see
  batch    batch size 16 -- throughput, how much audio the GPU can chew through

Runs standalone or as the `benchmark` stage of evaluate.py.

  python benchmark_rtf.py \
      --config hybridcodec_25hz_16384_1024_12vq_SED_AED.yaml \
      --ckpt   ../checkpoints/IN-HC/model.safetensors \
      --wav-scp ../eval/test_sets/test_clean/wav.scp \
      --mode single

"""

import argparse
import os
import sys
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if sys.path[0] != REPO_ROOT:
    sys.path.insert(0, REPO_ROOT)

from infer_audios import (  # noqa: E402
    CustomDataset,
    Inference,
    custom_collate_fn,
    get_model,
)

SAMPLE_RATE = 24000
DEFAULT_WAV_SCP = "../eval/test_sets/test_clean/wav.scp"


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def run(config, ckpt, mode="single", device="cuda:0",
        wav_scp=DEFAULT_WAV_SCP, n_quantizers=12, warmup=5):
    """-> dict of results. `mode` is "single" (RTF) or "batch" (throughput)."""
    batch_size = 1 if mode == "single" else 16
    print(f"--- benchmark: {config} | mode={mode} | device={device} ---")

    raw_model = get_model(config_name=config, model_path=ckpt)
    params = count_parameters(raw_model)
    print(f"Model parameters: {params / 1e6:.2f}M")

    wrapper = Inference(hybridcodec_model=raw_model, device=device)

    with open(wav_scp) as f:
        wav_paths = [line.strip().split(maxsplit=1)[-1] for line in f if line.strip()]
    loader = DataLoader(
        CustomDataset(wav_paths, target_sr=SAMPLE_RATE),
        batch_size=batch_size, shuffle=False, collate_fn=custom_collate_fn,
    )

    # Warm up so cuDNN autotuning and lazy init do not land inside the timer.
    dummy = torch.randn(1, 1, SAMPLE_RATE * 3).to(device)
    for _ in range(warmup):
        s_c, a_c = wrapper.encode(dummy, n_quantizers=n_quantizers)
        wrapper.decode(s_c, a_c)
    torch.cuda.synchronize()

    total_audio, total_time = 0.0, 0.0
    for batch in tqdm(loader, desc=f"  {mode}"):
        if batch is None:
            continue
        audios = batch["audio"].to(device)
        total_audio += torch.sum(batch["audio_len"]).item() / SAMPLE_RATE

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        s_c, a_c = wrapper.encode(audios, n_quantizers=n_quantizers)
        wrapper.decode(s_c, a_c)
        torch.cuda.synchronize()
        total_time += time.perf_counter() - t0

    rtf = total_time / total_audio if total_audio else float("nan")
    result = {
        "config": config, "mode": mode, "params": params,
        "audio_seconds": total_audio, "inference_seconds": total_time,
        "rtf": rtf, "speedup": (total_audio / total_time) if total_time else float("nan"),
    }

    label = "True RTF" if mode == "single" else "Throughput RTF"
    print("\n" + "=" * 40)
    print(f"RESULTS  {config}  [{mode}]")
    print(f"  Total parameters : {params:,}")
    print(f"  Audio processed  : {total_audio:.2f}s")
    print(f"  Inference time   : {total_time:.2f}s")
    print(f"  {label:<17}: {rtf:.4f}")
    if mode == "batch":
        print(f"  Faster than RT   : {result['speedup']:.2f}x")
    print("=" * 40)
    return result


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--mode", default="single", choices=["single", "batch"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--wav-scp", default=DEFAULT_WAV_SCP)
    p.add_argument("--quantizers", type=int, default=12)
    args = p.parse_args()

    run(args.config, args.ckpt, args.mode, args.device, args.wav_scp, args.quantizers)


if __name__ == "__main__":
    main()
