#!/usr/bin/env python3
"""Extract IN-HC (HybridCodec) tokens into OmniVoice training shards.

Input is either an ESPnet/Kaldi-style data dir (--data_dir: wav.scp, text and an
optional utt2lang) or a JSONL manifest (--input_jsonl), one utterance per line:
    {"id": "utt1", "audio_path": "/data/utt1.wav", "text": "...", "language_id": "hi"}
(language_id is optional; --language_id is the fallback).

Runs in the codec environment (it imports the IN-HC codec package from ../codec and needs
only torch, soundfile, hydra/omegaconf and safetensors -- no webdataset, since
the shards are plain tar files written with ``tarfile``).

HybridCodec emits 1 semantic codebook (16384 entries) + N-1 acoustic codebooks
(1024 entries each). They are stacked semantic-first into ``[C, T]`` int16,
which is the layout OmniVoice's ``audio_codebook_sizes = [16385] + [1025] * 11``
expects (each size is valid + 1 for the mask token).

Output layout (identical to omnivoice/scripts/extract_audio_tokens.py):
    <out_dir>/audios/shard-r{rank}-{idx:06d}.tar   {id}.npy members, int16 [C, T]
    <out_dir>/txts/shard-r{rank}-{idx:06d}.jsonl   one JSON label per utterance
    <out_dir>/data.lst                             <tar> <jsonl> <count> <seconds>

Multi-GPU: launch one process per GPU with --rank/--world_size (utterances are
strided across ranks), then run once more with --merge to write data.lst.
Each rank writes a .done marker, so a finished rank is skipped on re-launch.

Example (4 GPUs):
    for r in 0 1 2 3; do
      CUDA_VISIBLE_DEVICES=$((r+1)) python extract_hybridcodec_tokens.py \\
          --data_dir data/multilingual_tts_5k --shuffle_seed 0 \\
          --out_dir tokens/multilingual_tts_5k --rank $r --world_size 4 &
    done; wait
    python extract_hybridcodec_tokens.py --out_dir tokens/multilingual_tts_5k --merge
"""

import argparse
import glob
import io
import json
import logging
import os
import random
import sys
import tarfile
import time

import numpy as np

EXPECTED_NUM_CODEBOOKS = 12
SEMANTIC_SIZE, ACOUSTIC_SIZE = 16384, 1024


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", help="ESPnet dir with wav.scp and text "
                   "(utt2dur optional; durations are recomputed from audio). An "
                   "optional utt2lang gives per-utterance language ids.")
    p.add_argument("--input_jsonl", help="Alternative to --data_dir: JSONL with id, "
                   "audio_path, text and optional language_id per line.")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--codec", default="inhc-submission/IN-HC",
                   help="IN-HC codec: a Hugging Face model id or a local directory with "
                   "config.yaml and model.safetensors (needs the codec/ package installed).")
    p.add_argument("--path_filter", default=None,
                   help="Keep only utterances whose wav path contains this substring.")
    p.add_argument("--language_id", default="en",
                   help="Language id for utterances not listed in <data_dir>/utt2lang.")
    p.add_argument("--text_case", choices=["sentence", "lower", "keep"], default="sentence",
                   help="LibriSpeech transcripts are ALL CAPS; 'sentence' lowercases and "
                   "capitalises the first letter so training text resembles inference text.")
    p.add_argument("--shuffle_seed", type=int, default=None,
                   help="Shuffle utterances with this seed before splitting into ranks "
                   "and shards, so each shard mixes corpora/languages/speakers. Keep "
                   "it fixed across re-launches (the per-rank split depends on it).")
    p.add_argument("--max_utts", type=int, default=None, help="Use only the first N utterances.")
    p.add_argument("--min_sec", type=float, default=0.5)
    p.add_argument("--max_sec", type=float, default=40.0)
    p.add_argument("--samples_per_shard", type=int, default=1000)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--merge", action="store_true",
                   help="Only merge per-rank manifests into data.lst.")
    return p.parse_args()


def read_kv(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split(maxsplit=1)
            if len(parts) == 2:
                out[parts[0]] = parts[1]
    return out


def normalise_text(t, mode):
    t = " ".join(t.split())
    if mode == "keep":
        return t
    t = t.lower()
    if mode == "sentence" and t:
        t = t[0].upper() + t[1:]
    return t


def merge(out_dir):
    parts = sorted(glob.glob(os.path.join(out_dir, "manifest-r*.lst")))
    missing = [p for p in parts if not os.path.exists(p.replace(".lst", ".done"))]
    if missing:
        raise SystemExit(f"ranks not finished: {missing}")
    lines = []
    for p in parts:
        with open(p) as f:
            lines += [l for l in f if l.strip()]
    with open(os.path.join(out_dir, "data.lst"), "w") as f:
        f.writelines(lines)
    n = sum(int(l.split()[2]) for l in lines)
    h = sum(float(l.split()[3]) for l in lines) / 3600
    print(f"data.lst: {len(lines)} shards, {n} utterances, {h:.1f} h")


def load_codec(args, device):
    from hybridcodec.inhc import INHC, SAMPLE_RATE

    codec = INHC.from_pretrained(args.codec, device=device)
    logging.info(f"codec: {args.codec}")
    return codec.model, SAMPLE_RATE, args.codec


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO,
                        format=f"%(asctime)s [rank {args.rank}] %(message)s")
    os.makedirs(os.path.join(args.out_dir, "audios"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "txts"), exist_ok=True)
    if args.merge:
        return merge(args.out_dir)

    done_marker = os.path.join(args.out_dir, f"manifest-r{args.rank}.done")
    if os.path.exists(done_marker):
        logging.info("rank already done, skipping")
        return

    import soundfile as sf
    import torch
    import torchaudio
    from torch.utils.data import DataLoader, Dataset

    if args.input_jsonl:
        wavs, texts, utt2lang = {}, {}, {}
        with open(args.input_jsonl, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["id"] in wavs:
                    raise SystemExit(f"duplicate id {r['id']!r} in {args.input_jsonl}")
                wavs[r["id"]] = r["audio_path"]
                texts[r["id"]] = r["text"]
                if r.get("language_id"):
                    utt2lang[r["id"]] = r["language_id"]
    elif args.data_dir:
        wavs = read_kv(os.path.join(args.data_dir, "wav.scp"))
        texts = read_kv(os.path.join(args.data_dir, "text"))
        utt2lang_path = os.path.join(args.data_dir, "utt2lang")
        utt2lang = read_kv(utt2lang_path) if os.path.exists(utt2lang_path) else {}
    else:
        raise SystemExit("give --data_dir or --input_jsonl")
    utts = sorted(u for u in wavs if u in texts
                  and (args.path_filter is None or args.path_filter in wavs[u]))
    if args.shuffle_seed is not None:
        random.Random(args.shuffle_seed).shuffle(utts)
    if args.max_utts:
        utts = utts[: args.max_utts]
    utts = utts[args.rank :: args.world_size]
    logging.info(f"{len(utts)} utterances for this rank")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, codec_sr, ckpt = load_codec(args, device)

    class Wavs(Dataset):
        """Loads, downmixes and resamples to the codec rate in the worker, so
        the GPU loop is not stalled by CPU resampling of 44.1/48 kHz audio."""

        def __len__(self):
            return len(utts)

        def __getitem__(self, i):
            u = utts[i]
            try:
                x, sr = sf.read(wavs[u], dtype="float32", always_2d=True)
                x = torch.from_numpy(x.mean(axis=1))
                sec = x.numel() / sr
                if sr != codec_sr and args.min_sec <= sec <= args.max_sec:
                    x = torchaudio.functional.resample(x, sr, codec_sr)
                    sr = codec_sr
                return u, x, sr, sec, None
            except Exception as e:  # noqa: BLE001
                return u, None, None, None, repr(e)

    loader = DataLoader(Wavs(), batch_size=None, num_workers=args.num_workers,
                        prefetch_factor=8 if args.num_workers else None)

    manifest = []
    tar = jsonl = None
    shard_idx = count = 0
    dur = 0.0
    n_ok = n_skip = n_err = 0
    err_f = open(os.path.join(args.out_dir, f"errors-r{args.rank}.jsonl"), "w")

    def close_shard():
        nonlocal tar, jsonl
        if tar is not None:
            tar.close(); jsonl.close()
            if count:
                manifest.append((tar.name, jsonl.name, count, dur))
            tar = jsonl = None

    t0 = time.time()
    audio_sec = 0.0
    for i, (u, x, sr, sec, err) in enumerate(loader):
        if err is not None:
            n_err += 1
            err_f.write(json.dumps({"id": u, "reason": err}) + "\n")
            continue
        if not (args.min_sec <= sec <= args.max_sec):
            n_skip += 1
            continue
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                             enabled=device == "cuda"):
            sem, ac = model.encode(x[None, None].to(device), sample_rate=sr)
        codes = torch.cat([sem, ac], dim=1)[0]  # [C, T], semantic first
        if codes.shape[0] != EXPECTED_NUM_CODEBOOKS:
            raise RuntimeError(f"{u}: expected {EXPECTED_NUM_CODEBOOKS} codebooks, "
                               f"got {codes.shape[0]}")
        if codes[0].max() >= SEMANTIC_SIZE or codes[1:].max() >= ACOUSTIC_SIZE \
                or codes.min() < 0:
            raise RuntimeError(f"{u}: code out of range")
        arr = codes.to(torch.int16).cpu().numpy()

        if tar is None or count >= args.samples_per_shard:
            close_shard()
            stem = f"shard-r{args.rank}-{shard_idx:06d}"
            tar = tarfile.open(os.path.abspath(
                os.path.join(args.out_dir, "audios", stem + ".tar")), "w")
            jsonl = open(os.path.abspath(
                os.path.join(args.out_dir, "txts", stem + ".jsonl")), "w", encoding="utf-8")
            shard_idx += 1; count = 0; dur = 0.0

        buf = io.BytesIO(); np.save(buf, arr); data = buf.getvalue()
        info = tarfile.TarInfo(name=f"{u}.npy"); info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
        jsonl.write(json.dumps({
            "id": u,
            "text": normalise_text(texts[u], args.text_case),
            "language_id": utt2lang.get(u, args.language_id),
            "audio_duration": round(sec, 3),
            "num_tokens": int(arr.shape[1]),
        }, ensure_ascii=False) + "\n")
        count += 1; dur += sec; n_ok += 1; audio_sec += sec

        if n_ok % 2000 == 0:
            el = time.time() - t0
            logging.info(f"{i+1}/{len(utts)} done, {audio_sec/3600:.1f} h audio, "
                         f"{audio_sec/el:.0f}x realtime")
    close_shard()
    err_f.close()

    with open(os.path.join(args.out_dir, f"manifest-r{args.rank}.lst"), "w") as f:
        for t, j, c, d in manifest:
            f.write(f"{t} {j} {c} {d:.3f}\n")
    with open(done_marker, "w") as f:
        json.dump({"ok": n_ok, "skipped_duration": n_skip, "errors": n_err,
                   "hours": audio_sec / 3600, "ckpt": ckpt}, f)
    logging.info(f"done: ok={n_ok} skipped={n_skip} errors={n_err} "
                 f"({audio_sec/3600:.1f} h) in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
