#!/usr/bin/env python
"""Speaker similarity between decoded audio and its ground truth, per quantizer count.

The SIM counterpart to score_wer.py: same <n>_quantizer/ layout, same
CSV-append behaviour. Runs standalone or as the `sim` stage of evaluate.py.

  python score_sim.py \
      --audio-dir inference_audios/released/test_clean \
      --gt-dir    ../eval/test_sets/test_clean/wav \
      --out-csv   results/eval_runs.csv

Two backends, whose scores are NOT on the same scale -- never mix them in one
table:

  --sim-backend rawnet3   (default) ESPnet-SPK RawNet3, reproduces VERSA
  --sim-backend ecapa     ECAPA-TDNN over WavLM-Large, matches A-DMA / F5-TTS

Each decoded file is paired with its OWN ground-truth utterance by basename.
That is the codec question; A-DMA's original compares against a speaker prompt,
which is the TTS voice-cloning one.

Environment: needs espnet2 (rawnet3) or s3prl (ecapa). Both are extras:
`pip install -e ".[eval]"`.
"""

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if sys.path[0] != REPO_ROOT:
    sys.path.insert(0, REPO_ROOT)

from hybridcodec.eval.metrics import (  # noqa: E402
    SIM_BACKENDS,
    load_sim_model,
    speaker_similarity,
)
from hybridcodec.eval.runner import (  # noqa: E402
    append_csv,
    free_cuda,
    n_quantizers,
    print_table,
    quantizer_dirs,
)


def add_args(p):
    """Shared with evaluate.py so the two never drift."""
    p.add_argument("--gt-dir", help="ground-truth wav directory; pairs by basename")
    p.add_argument("--sim-backend", default="rawnet3", choices=list(SIM_BACKENDS),
                   help="rawnet3 reproduces VERSA; ecapa matches A-DMA / F5-TTS")
    p.add_argument("--sim-ckpt", default="eval_models/wavlm_large_finetune.pth",
                   help="ecapa backend only")
    return p


def run(audio_dir, gt_dir, backend="rawnet3", ecapa_ckpt=None, device="cuda:0"):
    """-> {quantizer_dir: {"sim": float|None, "n": int}}"""
    dirs = quantizer_dirs(audio_dir)
    print(f"SIM  ({audio_dir})  backend={backend}")
    model = load_sim_model(backend, device=device, ecapa_ckpt=ecapa_ckpt)
    out = {}
    try:
        for q in dirs:
            s, n, missing = speaker_similarity(
                os.path.join(audio_dir, q), gt_dir, model
            )
            if missing:
                print(f"    {q}: {missing} files had no ground-truth counterpart")
            out[q] = {"sim": s, "n": n}
            print(f"    {q}: SIM = {s:.4f} | n = {n}" if s is not None
                  else f"    {q}: SIM = -")
    finally:
        del model
        free_cuda()
    return out


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--audio-dir", required=True,
                   help="directory containing <n>_quantizer/ subdirectories")
    add_args(p)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-csv", default=None)
    args = p.parse_args()

    if not args.gt_dir:
        raise SystemExit("--gt-dir is required")

    results = run(args.audio_dir, args.gt_dir, args.sim_backend,
                  args.sim_ckpt, args.device)

    print_table(
        f"SIM SUMMARY ({args.sim_backend})  {args.audio_dir}",
        [("quantizer", 16), ("SIM", 10), ("n", 10)],
        [[q,
          "-" if results[q]["sim"] is None else f"{results[q]['sim']:.4f}",
          str(results[q]["n"])] for q in results],
    )

    if args.out_csv:
        append_csv(
            args.out_csv,
            ["audio_dir", "sim_backend", "n_quantizers", "n_utts", "sim"],
            [[args.audio_dir, args.sim_backend, n_quantizers(q), results[q]["n"],
              None if results[q]["sim"] is None else round(results[q]["sim"], 6)]
             for q in results],
        )


if __name__ == "__main__":
    main()
