#!/usr/bin/env python
"""UTMOS (SpeechMOS utmos22_strong) per quantizer count.

Reference-free, so unlike WER and SIM it needs no ground truth -- it scores the
decoded audio on its own. Same <n>_quantizer/ layout and CSV-append behaviour as
score_wer.py and score_sim.py. Runs standalone or as the `utmos` stage of
evaluate.py.

  python score_utmos.py \
      --audio-dir inference_audios/60k/SED_AED/test_clean \
      --out-csv   results/eval_runs.csv

Matches A-DMA's eval_utmos.py, and reproduces VERSA's pseudo_mos exactly
(1.6726 on both, over 25 identical files).
"""

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if sys.path[0] != REPO_ROOT:
    sys.path.insert(0, REPO_ROOT)

from hybridcodec.eval.metrics import load_utmos_model, utmos  # noqa: E402
from hybridcodec.eval.runner import (  # noqa: E402
    append_csv,
    free_cuda,
    n_quantizers,
    print_table,
    quantizer_dirs,
)


def run(audio_dir, device="cuda:0"):
    """-> {quantizer_dir: {"utmos": float|None, "n": int}}"""
    dirs = quantizer_dirs(audio_dir)
    print(f"UTMOS  ({audio_dir})")
    model = load_utmos_model(device)
    out = {}
    try:
        for q in dirs:
            u, n = utmos(os.path.join(audio_dir, q), model, device)
            out[q] = {"utmos": u, "n": n}
            print(f"    {q}: UTMOS = {u:.4f} | n = {n}" if u is not None
                  else f"    {q}: UTMOS = -")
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
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-csv", default=None)
    args = p.parse_args()

    results = run(args.audio_dir, args.device)

    print_table(
        f"UTMOS SUMMARY  {args.audio_dir}",
        [("quantizer", 16), ("UTMOS", 10), ("n", 10)],
        [[q,
          "-" if results[q]["utmos"] is None else f"{results[q]['utmos']:.4f}",
          str(results[q]["n"])] for q in results],
    )

    if args.out_csv:
        append_csv(
            args.out_csv,
            ["audio_dir", "n_quantizers", "n_utts", "utmos"],
            [[args.audio_dir, n_quantizers(q), results[q]["n"],
              None if results[q]["utmos"] is None else round(results[q]["utmos"], 6)]
             for q in results],
        )


if __name__ == "__main__":
    main()
