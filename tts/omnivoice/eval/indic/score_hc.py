#!/usr/bin/env python3
"""WER, speaker similarity and UTMOS for synthesised TTS test lists.

Uses the codec's evaluation code (codec/score_wer.py, codec/hybridcodec/eval/
metrics.py), imported from ../codec or $INHC_CODEC_ROOT; needs the codec's
[eval] extra.

* WER hypotheses: IndicConformer-600M (CTC) for Indian languages, faster-whisper
  large-v3 (beam 5) for English.
* SIM: RawNet3 (ESPnet-SPK) cosine similarity between the generated audio and
  the voice-cloning prompt (``ref_audio``).
* UTMOS: UTMOS22 strong (SpeechMOS).

Per utterance it writes ``<out_dir>/<test_set>.jsonl`` with
``{"id", "hyp_ic" | "hyp_fw", "sim_rawnet3", "utmos"}``; ids already present
are skipped, so re-launching resumes.
"""

import argparse
import json
import os
import sys
import time

TTS_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
HC_ROOT = os.environ.get("INHC_CODEC_ROOT", os.path.join(os.path.dirname(TTS_ROOT), "codec"))
ASR_ROOT = os.environ.get("ASR_MODELS", "asr_models")  # faster-whisper-large-v3, indic-conformer-600m-multilingual


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test_lists", nargs="+", required=True)
    p.add_argument("--wav_dir", required=True, help="<wav_dir>/<id>.wav")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--fw_model", default=f"{ASR_ROOT}/faster-whisper-large-v3")
    p.add_argument("--ic_model", default=f"{ASR_ROOT}/indic-conformer-600m-multilingual")
    p.add_argument("--no_sim", action="store_true", help="skip SIM")
    p.add_argument("--nj_per_gpu", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args()


def load_jobs(args):
    os.makedirs(args.out_dir, exist_ok=True)
    jobs = []
    for path in args.test_lists:
        name = os.path.splitext(os.path.basename(path))[0]
        out = os.path.join(args.out_dir, f"{name}.jsonl")
        done = set()
        if os.path.exists(out):
            with open(out, encoding="utf-8") as f:
                done = {json.loads(l)["id"] for l in f if l.strip()}
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        for r in rows[: args.limit or None]:
            wav = os.path.join(args.wav_dir, f"{r['id']}.wav")
            if r["id"] not in done and os.path.exists(wav):
                jobs.append((name, r["id"], r["asr_lang"], r["ref_audio"], wav))
    # Same-prompt targets together, so a worker reuses the prompt embeddings.
    jobs.sort(key=lambda j: (j[0], j[3]))
    return jobs


def worker(rank, n_gpu, args, jobs, counter):
    # ONNX Runtime's CUDA provider follows CUDA_VISIBLE_DEVICES at load time
    # (see score_wer._transcribe_indicconformer), so pin this process to one
    # card before anything touches CUDA.
    vis = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d]
    os.environ["CUDA_VISIBLE_DEVICES"] = vis[rank % len(vis)] if vis else str(rank % n_gpu)
    sys.path.insert(0, HC_ROOT)
    import torch
    import torch.nn.functional as F
    import torchaudio
    from hybridcodec.eval.metrics import SR, _load_16k, load_sim_model, load_utmos_model

    dev = "cuda:0"
    langs = {j[2] for j in jobs}
    mos = load_utmos_model(dev)
    rawnet = None if args.no_sim else load_sim_model("rawnet3", device=dev)
    fw = ic = None
    if "en" in langs:
        from faster_whisper import WhisperModel
        fw = WhisperModel(args.fw_model, device="cuda", device_index=0, compute_type="float16")
    if langs - {"en"}:
        sys.path.insert(0, HC_ROOT)
        import score_wer
        ic = score_wer._load_indicconformer(args.ic_model)

    prompt_cache = {}
    outs = {}
    with torch.no_grad():
        for name, utt, lang, ref, wav in jobs:
            rec = {"id": utt}
            try:
                x = _load_16k(wav, dev)
                rec["utmos"] = mos(x, SR).item()
                if rawnet is not None:
                    if ref not in prompt_cache:
                        prompt_cache.clear()
                        prompt_cache[ref] = rawnet.embed(_load_16k(ref, dev))
                    rec["sim_rawnet3"] = F.cosine_similarity(
                        rawnet.embed(x), prompt_cache[ref]).item()
                if lang == "en":
                    segs, _ = fw.transcribe(wav, beam_size=5, language="en")
                    rec["hyp_fw"] = " ".join(s.text for s in segs).strip().lower()
                else:
                    # Loaded exactly as score_wer._transcribe_indicconformer does.
                    w, sr = torchaudio.load(wav)
                    if w.shape[0] > 1:
                        w = torch.mean(w, dim=0, keepdim=True)
                    if sr != 16000:
                        w = torchaudio.functional.resample(w, sr, 16000)
                    rec["hyp_ic"] = str(ic(w, lang, "ctc")).strip().lower()
            except Exception as e:  # noqa: BLE001 -- recorded, scored as missing
                rec["error"] = repr(e)[:300]
            if name not in outs:
                outs[name] = open(os.path.join(args.out_dir, f"{name}.jsonl"), "a",
                                  encoding="utf-8")
            outs[name].write(json.dumps(rec, ensure_ascii=False) + "\n")
            outs[name].flush()
            with counter.get_lock():
                counter.value += 1
    for f in outs.values():
        f.close()


def main():
    args = parse_args()
    import torch
    import torch.multiprocessing as mp

    jobs = load_jobs(args)
    n_gpu = torch.cuda.device_count()
    world = n_gpu * args.nj_per_gpu
    print(f"{len(jobs)} clips to score on {n_gpu} GPUs x {args.nj_per_gpu} procs", flush=True)
    if not jobs:
        return
    # Contiguous chunks keep same-prompt targets in one worker.
    chunk = (len(jobs) + world - 1) // world
    ctx = mp.get_context("spawn")
    counter = ctx.Value("i", 0)
    procs = [ctx.Process(target=worker,
                         args=(r, n_gpu, args, jobs[r * chunk:(r + 1) * chunk], counter))
             for r in range(world)]
    t0 = time.time()
    for p in procs:
        p.start()
    while any(p.is_alive() for p in procs):
        time.sleep(30)
        print(f"[{(time.time()-t0)/60:6.1f} min] {counter.value}/{len(jobs)} clips", flush=True)
    print(f"finished {counter.value} clips in {(time.time()-t0)/60:.1f} min", flush=True)
    if any(p.exitcode for p in procs):
        raise SystemExit("a worker failed")


if __name__ == "__main__":
    main()
