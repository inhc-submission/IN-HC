#!/usr/bin/env python
"""Entry point for everything you can do with a trained checkpoint.

Pick any subset of stages. Each is also a standalone script, if you would rather
run one directly:

  decode     infer_audios.py     encode+decode a wav.scp at several quantizer counts
  wer        score_wer.py        faster-whisper + jiwer
  sim        score_sim.py        speaker similarity against ground truth
  utmos      score_utmos.py      SpeechMOS utmos22_strong, reference-free
  benchmark  benchmark_rtf.py    parameter count and real-time factor

Stages always run in the order above, whatever order you list them in, so
--stages wer,decode still decodes before scoring.

Examples
--------
  # only decode
  python evaluate.py --stages decode --config <cfg> --ckpt <ck> \\
      --wav-scp <scp> --out-dir inference_audios/60k/SED_AED/test_clean

  # decode, then WER and SIM over what was just decoded
  python evaluate.py --stages decode,wer,sim --config <cfg> --ckpt <ck> \\
      --wav-scp <scp> --out-dir <dir> --ref <text> --gt-dir <gt>

  # score audio decoded earlier -- no checkpoint needed
  python evaluate.py --stages wer,sim,utmos --out-dir <dir> --ref <text> --gt-dir <gt>

  # only benchmark
  python evaluate.py --stages benchmark --config <cfg> --ckpt <ck>

--out-dir is both where decoded audio is written and where the scoring stages
read from, so one flag controls both halves. run_eval.sh wraps this with the
arm -> config/checkpoint map in arms.sh.

Environment: wer needs faster-whisper; sim needs espnet2 (rawnet3) or s3prl
(ecapa). Install with `pip install -e ".[eval]"`.
"""

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if sys.path[0] != REPO_ROOT:
    sys.path.insert(0, REPO_ROOT)

STAGES = ("decode", "wer", "sim", "utmos", "benchmark")


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--stages", default="decode,wer,sim,utmos",
                   help=f"comma-separated subset of {','.join(STAGES)}")
    p.add_argument("--device", default="cuda:0")

    g = p.add_argument_group("model -- decode and benchmark")
    g.add_argument("--config", help="model config under hybridcodec/conf/model/")
    g.add_argument("--ckpt", help="path to model.safetensors")

    g = p.add_argument_group("decode")
    g.add_argument("--wav-scp", help="input wav.scp to decode")
    g.add_argument("--quantizers", default="1,2,4,8,12")
    g.add_argument("--decode-mode", default="batch", choices=["batch", "single"])
    g.add_argument("--batch-size", type=int, default=16)
    g.add_argument("--num-workers", type=int, default=4)
    g.add_argument("--resume-batch", type=int, default=0)
    g.add_argument("--no-autocast", action="store_true")

    g = p.add_argument_group("output")
    g.add_argument("--out-dir", required=True,
                   help="where decoded audio is written AND where scoring reads from")
    g.add_argument("--out-csv", default="results/eval_runs.csv",
                   help="empty string to skip writing a CSV")

    g = p.add_argument_group("wer")
    g.add_argument("--ref", help="reference text, '<id> <transcript>' per line")
    g.add_argument("--lang", default="en")
    g.add_argument("--ngpu", type=int, default=1, help="WER worker processes")
    g.add_argument("--asr-backend", default="whisper", choices=["whisper", "indicconformer"])
    g.add_argument("--asr-model", default="../asr_models/faster-whisper-large-v3",
                   help="whisper backend only -- local snapshot_download dir; "
                        "a bare hub id also works if cached or online")
    g.add_argument("--compute-type", default="float16", help="whisper backend only")
    g.add_argument("--beam-size", type=int, default=5, help="whisper backend only")
    g.add_argument("--decoding", default="ctc", choices=["ctc", "rnnt"],
                   help="indicconformer backend only")
    g.add_argument("--indicconformer-path",
                   default="../asr_models/indic-conformer-600m-multilingual",
                   help="indicconformer backend only -- local snapshot_download dir")

    g = p.add_argument_group("sim")
    g.add_argument("--gt-dir", help="ground-truth wav dir; pairs by basename")
    g.add_argument("--sim-backend", default="rawnet3", choices=["rawnet3", "ecapa"],
                   help="rawnet3 reproduces VERSA; ecapa matches A-DMA / F5-TTS")
    g.add_argument("--sim-ckpt", default="eval_models/wavlm_large_finetune.pth",
                   help="ecapa backend only")

    g = p.add_argument_group("benchmark")
    g.add_argument("--benchmark-modes", default="single,batch")
    g.add_argument("--benchmark-scp", default=None,
                   help="defaults to --wav-scp, then to the test_clean sorted scp")

    return p.parse_args()


def check_requirements(args, stages):
    """Fail before doing any work rather than three hours into a decode."""
    problems = []
    if {"decode", "benchmark"} & stages and not (args.config and args.ckpt):
        problems.append("--config and --ckpt are required for decode/benchmark")
    if "decode" in stages and not args.wav_scp:
        problems.append("--wav-scp is required for decode")
    if "wer" in stages and not args.ref:
        problems.append("--ref is required for wer")
    if "sim" in stages and not args.gt_dir:
        problems.append("--gt-dir is required for sim")
    if ("sim" in stages and args.sim_backend == "ecapa"
            and not os.path.exists(args.sim_ckpt)):
        problems.append(
            f"ecapa backend needs --sim-ckpt; not found: {args.sim_ckpt}\n"
            "       huggingface-cli download hidoba/wavlm_large_finetune "
            "wavlm_large_finetune.pth --local-dir eval_models"
        )
    if problems:
        raise SystemExit("\n".join(f"error: {m}" for m in problems))


def main():
    args = parse_args()
    requested = {s.strip() for s in args.stages.split(",") if s.strip()}
    unknown = requested - set(STAGES)
    if unknown:
        raise SystemExit(f"unknown stages: {sorted(unknown)}; have {list(STAGES)}")
    stages = [s for s in STAGES if s in requested]  # canonical order
    check_requirements(args, requested)
    print(f"stages: {', '.join(stages)}")

    from hybridcodec.eval.runner import free_cuda

    rows = {}

    def record(q, **kv):
        rows.setdefault(q, {}).update(kv)

    if "decode" in stages:
        import infer_audios as ia

        ia.decode_wav_scp(
            config=args.config, ckpt=args.ckpt, wav_scp=args.wav_scp,
            out_dir=args.out_dir, quantizers=args.quantizers, device=args.device,
            mode=args.decode_mode, batch_size=args.batch_size,
            num_workers=args.num_workers, resume_batch=args.resume_batch,
            autocast=not args.no_autocast,
        )
        free_cuda()

    if "wer" in stages:
        import multiprocessing as mp

        import score_wer as sw
        from hybridcodec.eval.runner import quantizer_dirs

        mp.set_start_method("spawn", force=True)
        cfg = {"model": args.asr_model, "compute_type": args.compute_type,
               "beam_size": args.beam_size, "lang": args.lang, "ngpu": args.ngpu,
               "backend": args.asr_backend, "decoding": args.decoding,
               "indicconformer_path": args.indicconformer_path}
        refs = sw.load_refs(args.ref)
        print(f"WER  ({args.out_dir})")
        for q in quantizer_dirs(args.out_dir):
            raw, norm, n = sw.run_quantizer_folder(
                os.path.join(args.out_dir, q), refs, cfg
            )
            record(q, wer_raw=raw, wer_norm=norm, n_utts=n)

    if "sim" in stages:
        import score_sim as ss

        for q, r in ss.run(args.out_dir, args.gt_dir, args.sim_backend,
                           args.sim_ckpt, args.device).items():
            record(q, sim=r["sim"], n_utts=r["n"])

    if "utmos" in stages:
        import score_utmos as su

        for q, r in su.run(args.out_dir, args.device).items():
            record(q, utmos=r["utmos"], n_utts=r["n"])

    if "benchmark" in stages:
        import benchmark_rtf as br

        scp = args.benchmark_scp or args.wav_scp or br.DEFAULT_WAV_SCP
        for mode in (m.strip() for m in args.benchmark_modes.split(",") if m.strip()):
            br.run(args.config, args.ckpt, mode, args.device, scp)

    if not rows:
        return

    def fmt(v, scale=1.0, nd=4):
        return "-" if v is None else f"{scale * v:.{nd}f}"

    ordered = sorted(rows, key=lambda d: int(d.split("_")[0]))
    width = 68
    print("\n" + "=" * width)
    print(f"SUMMARY  {args.out_dir}   [sim backend: {args.sim_backend}]")
    print("=" * width)
    print(f"{'quantizer':<14}{'norm WER %':>12}{'raw WER %':>12}"
          f"{'SIM':>10}{'UTMOS':>10}{'n':>10}")
    print("-" * width)
    for q in ordered:
        r = rows[q]
        print(f"{q:<14}{fmt(r.get('wer_norm'), 100, 2):>12}"
              f"{fmt(r.get('wer_raw'), 100, 2):>12}"
              f"{fmt(r.get('sim')):>10}{fmt(r.get('utmos')):>10}"
              f"{r.get('n_utts', 0):>10}")

    if args.out_csv:
        from hybridcodec.eval.runner import append_csv, n_quantizers

        append_csv(
            args.out_csv,
            ["audio_dir", "n_quantizers", "n_utts", "wer_norm_pct", "wer_raw_pct",
             "sim_backend", "sim", "utmos"],
            [[args.out_dir, n_quantizers(q), rows[q].get("n_utts", 0),
              None if rows[q].get("wer_norm") is None
              else round(100 * rows[q]["wer_norm"], 4),
              None if rows[q].get("wer_raw") is None
              else round(100 * rows[q]["wer_raw"], 4),
              args.sim_backend if rows[q].get("sim") is not None else None,
              None if rows[q].get("sim") is None else round(rows[q]["sim"], 6),
              None if rows[q].get("utmos") is None else round(rows[q]["utmos"], 6)]
             for q in ordered],
        )


if __name__ == "__main__":
    main()
