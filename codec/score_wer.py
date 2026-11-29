"""
Transcribe decoded audio and report WER per quantizer count.

Two ASR backends:
  * whisper (default) -- faster-whisper large-v3. ~99 languages; see
    faster_whisper.tokenizer._LANGUAGE_CODES for the exact set.
  * indicconformer -- ai4bharat/indic-conformer-600m-multilingual, an
    ONNX-based hybrid CTC+RNNT model covering exactly the 22 official Indian
    languages (several of which -- Bodo, Dogri, Kashmiri, Konkani, Maithili,
    Manipuri, Odia, Santali -- Whisper has no code for at all). Gated on HF:
    accept the model's terms at the URL below and configure a token
    (`huggingface-cli login` or $HF_TOKEN) before using this backend.
    https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual
    Language codes differ from Whisper's for several languages -- see the
    model's README (as, bn, brx, doi, gu, hi, kn, kok, ks, mai, ml, mni, mr,
    ne, or, pa, sa, sat, sd, ta, te, ur).

Expects --audio-dir to contain <n>_quantizer/ subdirectories (as produced by
infer_audios.py). Writes <n>_quantizer_{ref,hyp}.txt alongside them
and prints a summary; --out-csv also appends machine-readable rows.

Examples
--------
python score_wer.py \
    --audio-dir inference_audios/released/test_clean \
    --ref ../eval/test_sets/test_clean/text \
    --lang en --ngpu 1

python score_wer.py \
    --audio-dir inference_audios/released/hindi \
    --ref ../eval/test_sets/hindi/text \
    --asr-backend indicconformer --lang hi --ngpu 2
"""
import argparse
import csv
import multiprocessing as mp
import os
import re
import string

import torch
from jiwer import wer
from tqdm import tqdm

ORT_INTRA_OP_THREADS = int(os.environ.get("ORT_INTRA_OP_THREADS", "8"))

AUDIO_EXTS = (".wav", ".flac", ".mp3")


def normalize_text(text):
    """Standard ASR normalization: lowercase, drop punctuation, collapse spaces."""
    if not text:
        return ""
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", text).strip()


def load_refs(reference_file):
    refs = {}
    if not os.path.exists(reference_file):
        raise FileNotFoundError(f"reference file not found: {reference_file}")
    with open(reference_file, "r") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                refs[parts[0] + ".wav"] = parts[1].lower()
    print(f"Loaded {len(refs)} references from {reference_file}")
    return refs


def _transcribe_whisper(gpu_id, file_list, quantizer_path, cfg):
    from faster_whisper import WhisperModel

    # gpu_id counts workers, not devices: several workers deliberately share
    # one card, and CUDA_VISIBLE_DEVICES may expose only that card. Wrap into
    # the visible set so worker 5 of 8 does not address a cuda:5 that is not
    # there.
    dev = gpu_id % max(1, torch.cuda.device_count())
    torch.cuda.set_device(dev)
    model = WhisperModel(cfg["model"], device="cuda", device_index=dev,
                         compute_type=cfg["compute_type"])
    results = {}
    for fname in tqdm(file_list, position=gpu_id, desc=f"GPU {gpu_id}"):
        path = os.path.join(quantizer_path, fname)
        try:
            segments, _ = model.transcribe(path, beam_size=cfg["beam_size"],
                                           language=cfg["lang"])
            results[fname] = " ".join(s.text for s in segments).strip().lower()
        except Exception as e:
            print(f"[GPU {gpu_id}] Error on {fname}: {e}")
    return results


def _preload_cuda_libs():
    """Make ORT's CUDA provider loadable, or leave it to fail loudly.

    onnxruntime-gpu dlopen()s libcudnn_*.so.9 / libcublas*.so.12 by soname but
    ships neither; the nvidia-*-cu12 wheels torch pulls in do ship them, and
    nothing puts those directories on the loader path. The provider then fails
    to load and ORT falls back to CPU with only a *warning* -- a ~40x slowdown
    that looks like a successful run. glibc satisfies a dlopen by soname from
    already-loaded objects, so preloading these into the global namespace is
    enough. LD_LIBRARY_PATH cannot do it from here: the loader reads it once at
    process start, so setting os.environ after the fact has no effect.
    """
    import ctypes
    import glob

    try:
        import nvidia
    except ImportError:
        return

    libs = []
    for root in nvidia.__path__:
        for sub in ("cudnn", "cublas", "cufft", "curand"):
            libs += sorted(glob.glob(os.path.join(root, sub, "lib", "lib*.so.*")))
    # Two passes: these have load-order dependencies among themselves and the
    # first pass leaves the dependents resolvable for the second.
    for _ in range(2):
        for lib in libs:
            try:
                ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass


def _load_indicconformer(path):
    """Build the model from a local snapshot dir, or fall back to a hub id.

    The model card's remote code hardcodes
    `snapshot_download(repo_id=pretrained_model_name_or_path)` inside its own
    from_pretrained, so handing it a local directory fails with "Repo id must
    be in the form 'repo_name' or 'namespace/repo_name'". Everything the model
    actually reads comes from `config.ts_folder`, so for a local dir import
    model_onnx.py off disk and construct against that dir directly. That also
    keeps a machine with no internet access from ever reaching for the hub.
    """
    if not os.path.isdir(path):
        from transformers import AutoModel

        return AutoModel.from_pretrained(path, trust_remote_code=True)

    import importlib.util
    import json

    _preload_cuda_libs()
    spec = importlib.util.spec_from_file_location(
        "indic_asr_onnx", os.path.join(path, "model_onnx.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # The model builds 27 ONNX sessions (a shared graph plus one joint head per
    # language). Each would default its intra-op pool to one thread per core,
    # which on a 200+ core node means thousands of threads fighting over
    # affinity -- megabytes of "pthread_setaffinity_np failed" per run. The
    # CUDA provider does the actual work, so a small CPU pool is plenty.
    opts = mod.ort.SessionOptions()
    opts.intra_op_num_threads = ORT_INTRA_OP_THREADS
    opts.inter_op_num_threads = 1
    _session = mod.ort.InferenceSession

    def _with_opts(model_path, *args, **kwargs):
        kwargs.setdefault("sess_options", opts)
        return _session(model_path, *args, **kwargs)

    mod.ort.InferenceSession = _with_opts

    # config.json's values, not the class defaults: they disagree (SOS is 256
    # in the released config, 5632 in the signature).
    with open(os.path.join(path, "config.json")) as f:
        hp = {k: v for k, v in json.load(f).items() if k != "auto_map"}
    model = mod.IndicASRModel(mod.IndicASRConfig(ts_folder=path, **hp))

    # Refuse the silent CPU fallback described in _preload_cuda_libs: on a full
    # test-set sweep it is the difference between hours and days, and nothing
    # downstream would reveal that it happened.
    import torch as _torch

    if _torch.cuda.is_available():
        providers = model.models["encoder"].get_providers()
        if "CUDAExecutionProvider" not in providers:
            raise RuntimeError(
                "indicconformer fell back to CPU: ORT loaded only "
                f"{providers}. onnxruntime-gpu needs cuDNN 9 and CUDA 12 "
                "libraries it does not ship; see _preload_cuda_libs. Scoring "
                "on CPU would be ~40x slower, so this is fatal rather than a "
                "warning."
            )
    return model


def _transcribe_indicconformer(gpu_id, file_list, quantizer_path, cfg):
    # ONNX Runtime's CUDA execution provider is pinned by CUDA_VISIBLE_DEVICES
    # at process start, not by an in-process device-id call (unlike the
    # WhisperModel/torch path above) -- this must be set before the model
    # loads, and this worker runs in its own spawned process so it's safe to
    # scope here. gpu_id indexes the *visible* devices, so an outer mask (one
    # eval shard per card) is honoured instead of clobbered.
    vis = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d]
    os.environ["CUDA_VISIBLE_DEVICES"] = (
        vis[gpu_id % len(vis)] if vis else str(gpu_id)
    )
    import torchaudio

    model = _load_indicconformer(cfg["indicconformer_path"])
    results = {}
    for fname in tqdm(file_list, position=gpu_id, desc=f"GPU {gpu_id}"):
        path = os.path.join(quantizer_path, fname)
        try:
            wav, sr = torchaudio.load(path)
            if wav.shape[0] > 1:
                wav = torch.mean(wav, dim=0, keepdim=True)
            if sr != 16000:
                wav = torchaudio.functional.resample(wav, sr, 16000)
            hyp = model(wav, cfg["lang"], cfg.get("decoding", "ctc"))
            results[fname] = str(hyp).strip().lower()
        except Exception as e:
            print(f"[GPU {gpu_id}] Error on {fname}: {e}")
    return results


def transcribe_worker(gpu_id, file_list, quantizer_path, return_dict, cfg):
    """One GPU transcribes a stripe of the file list."""
    try:
        if cfg["backend"] == "indicconformer":
            results = _transcribe_indicconformer(gpu_id, file_list, quantizer_path, cfg)
        else:
            results = _transcribe_whisper(gpu_id, file_list, quantizer_path, cfg)
        return_dict[gpu_id] = results
    except Exception as e:
        print(f"[GPU {gpu_id}] Critical Worker Error: {e}")


def _transcribe_pool(files, quantizer_path, cfg):
    """Run one pool of workers over `files`.

    -> (results, dead). `dead` lists (gpu_id, exitcode) for workers that died
    without reporting; their entire stripe is missing from `results`, since a
    worker only publishes once, after its whole list is done.
    """
    ngpus = max(1, min(cfg["ngpu"], len(files)))
    chunks = [files[i::ngpus] for i in range(ngpus)]

    manager = mp.Manager()
    return_dict = manager.dict()
    procs = []
    for gpu_id in range(ngpus):
        p = mp.Process(target=transcribe_worker,
                       args=(gpu_id, chunks[gpu_id], quantizer_path, return_dict, cfg))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()

    dead = [(i, p.exitcode) for i, p in enumerate(procs) if p.exitcode != 0]

    results = {}
    for gpu_id in return_dict.keys():
        results.update(return_dict[gpu_id])
    return results, dead


def run_quantizer_folder(quantizer_path, refs, cfg):
    name = os.path.basename(quantizer_path)
    print(f"\n[*] Processing {name} ...")
    if not os.path.isdir(quantizer_path):
        print(f"    path not found: {quantizer_path}")
        return None, None, 0

    files = sorted(f for f in os.listdir(quantizer_path) if f.endswith(AUDIO_EXTS))
    if not files:
        print("    no audio files found.")
        return None, None, 0

    # A file can lose its transcript two ways:
    #
    #   * the whole worker dies -- faster-whisper's CUDA backend aborts in C++
    #     ("CUDA failed with error an illegal instruction was encountered"),
    #     which the try/except in transcribe_worker never sees, taking that
    #     worker's entire stripe with it;
    #   * one file raises -- e.g. CUDA OOM when something else lands on the GPU
    #     -- and transcribe_worker catches it, prints, and moves on.
    #
    # The second leaves exitcode 0, so checking exitcode alone does not catch
    # it. The only question that covers both is "does every file have a
    # transcript?", so ask exactly that, retry whatever is missing, and fail if
    # it is still missing afterwards. A WER over a partial, non-random subset of
    # the test set is worse than no WER at all -- and both failures correlate
    # with *harder* audio, so the subset is biased optimistic.
    all_results, dead = _transcribe_pool(files, quantizer_path, cfg)
    missing = [f for f in files if f not in all_results]
    if missing:
        why = f"{len(dead)} worker(s) died {dead}; " if dead else ""
        print(f"    WARNING: {why}{len(missing)}/{len(files)} files have no "
              f"transcript -- retrying those")
        retried, _ = _transcribe_pool(missing, quantizer_path, cfg)
        all_results.update(retried)
        still = [f for f in files if f not in all_results]
        if still:
            raise RuntimeError(
                f"{name}: {len(still)}/{len(files)} files still untranscribed "
                f"after retry (workers died: {dead or 'none'}). Refusing to "
                f"report WER over a partial test set. First: {still[:3]}"
            )
        print(f"    recovered: all {len(files)} files transcribed")

    file_ids, hyps, gold = [], [], []
    for fname, hyp in all_results.items():
        ref = refs.get(fname, "")
        if ref:
            file_ids.append(fname)
            hyps.append(hyp)
            gold.append(ref)

    if not gold:
        print(f"    no reference entry matched any file in {name} "
              f"({len(all_results)} transcribed) -- check --ref")
        return None, None, 0

    out_root = os.path.dirname(quantizer_path)
    for suffix, texts in (("ref", gold), ("hyp", hyps)):
        with open(os.path.join(out_root, f"{name}_{suffix}.txt"), "w", encoding="utf-8") as f:
            for fid, t in zip(file_ids, texts):
                f.write(f"{fid}\t{t}\n")

    wer_raw = wer(gold, hyps)
    wer_norm = wer([normalize_text(t) for t in gold], [normalize_text(t) for t in hyps])
    print(f"    {name}: Norm WER = {wer_norm:.4f} | Raw WER = {wer_raw:.4f} | n = {len(gold)}")
    return wer_raw, wer_norm, len(gold)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audio-dir", required=True,
                   help="directory containing <n>_quantizer/ subdirectories")
    p.add_argument("--ref", required=True, help="reference text file: '<id> <transcript>'")
    p.add_argument("--lang", default="en", help="ASR language code (default: en)")
    p.add_argument("--ngpu", type=int, default=4, help="worker processes / GPUs")
    p.add_argument("--asr-backend", default="whisper", choices=["whisper", "indicconformer"])
    p.add_argument("--model", default="../asr_models/faster-whisper-large-v3",
                   help="whisper backend only -- local snapshot_download dir "
                        "so it loads offline on GPU nodes; a bare hub id "
                        "(e.g. Systran/faster-whisper-large-v3) also works if "
                        "already cached or if that node has internet")
    p.add_argument("--compute-type", default="float16", help="whisper backend only")
    p.add_argument("--beam-size", type=int, default=5, help="whisper backend only")
    p.add_argument("--decoding", default="ctc", choices=["ctc", "rnnt"],
                   help="indicconformer backend only")
    p.add_argument("--indicconformer-path",
                   default="../asr_models/indic-conformer-600m-multilingual",
                   help="indicconformer backend only -- local snapshot_download dir, "
                        "not the bare hub id, so it loads offline on GPU nodes")
    p.add_argument("--out-csv", default=None,
                   help="append rows (arm inferred from --audio-dir) to this CSV")
    return p.parse_args()


def main():
    args = parse_args()
    mp.set_start_method("spawn", force=True)
    cfg = {"model": args.model, "compute_type": args.compute_type,
           "beam_size": args.beam_size, "lang": args.lang, "ngpu": args.ngpu,
           "backend": args.asr_backend, "decoding": args.decoding,
           "indicconformer_path": args.indicconformer_path}

    print(f"audio_dir = {args.audio_dir}")
    refs = load_refs(args.ref)

    quantizers = sorted(
        (d for d in os.listdir(args.audio_dir) if d.endswith("_quantizer")),
        key=lambda d: int(d.split("_")[0]),
    )
    if not quantizers:
        raise SystemExit(f"no *_quantizer directories under {args.audio_dir}")

    results = {}
    for q in quantizers:
        results[q] = run_quantizer_folder(os.path.join(args.audio_dir, q), refs, cfg)

    print("\n" + "=" * 56)
    print(f"WER SUMMARY  ({args.audio_dir})")
    print("=" * 56)
    print(f"{'quantizer':<16}{'norm WER %':>12}{'raw WER %':>12}{'n':>10}")
    print("-" * 56)
    for q, (raw, norm, n) in results.items():
        rn = f"{100*norm:.2f}" if norm is not None else "-"
        rr = f"{100*raw:.2f}" if raw is not None else "-"
        print(f"{q:<16}{rn:>12}{rr:>12}{n:>10}")

    if args.out_csv:
        os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
        new = not os.path.exists(args.out_csv)
        with open(args.out_csv, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["audio_dir", "n_quantizers", "n_utts", "wer_norm_pct", "wer_raw_pct"])
            for q, (raw, norm, n) in results.items():
                if norm is None:
                    continue
                w.writerow([args.audio_dir, int(q.split("_")[0]), n,
                            round(100 * norm, 4), round(100 * raw, 4)])
        print(f"\nappended to {args.out_csv}")


if __name__ == "__main__":
    main()
