#!/usr/bin/env python3
"""Build the test sets from the public corpora.

For every list in eval/lists/codec/<test_set>.tsv this writes a Kaldi-style dir

    <out_dir>/<test_set>/wav.scp   <utt-id> <abs path to wav/<utt-id>.wav>
                         text      <utt-id> <transcript>
                         utt2spk   <utt-id> <speaker>
                         utt2dur   <utt-id> <seconds>
                         wav/      24 kHz mono 16-bit WAV files

holding exactly the listed utterances, resampled to 24 kHz with soxr (HQ).
These dirs are the input of codec/run_eval.sh (codec evaluation) and
tts/examples/run_eval_indic.sh (TTS evaluation; its prompt-target pairs,
eval/lists/tts, are a subset of the same utterances).

Sources and utterance ids:
  * Rasa (ai4bharat/Rasa, test split): rasa_<language>_<filename>
  * IndicVoices-R (ai4bharat/indicvoices_r, test split):
    <Language>_test_<speaker_id>_<row>, where <row> is the 6-digit row index in
    that language's test split. The speaker id inside each listed id is checked
    against the row, so a reordered dataset revision is detected, not used.
  * LibriSpeech test-clean: standard ids, from a local copy of the openslr
    release (https://www.openslr.org/resources/12/test-clean.tar.gz), given
    with --librispeech-dir .../LibriSpeech/test-clean.

Rasa and IndicVoices-R are read in streaming mode, so only their test splits are
downloaded. Both are distributed under their own terms on Hugging Face; accept
them there and log in (`hf auth login`) first if the datasets are gated.

Usage:
    python eval/prepare_test_sets.py --out-dir eval/test_sets \\
        --librispeech-dir /data/LibriSpeech/test-clean
    python eval/prepare_test_sets.py --out-dir eval/test_sets --sets hindi tamil

Needs: datasets, soundfile, soxr, numpy.
"""

import argparse
import csv
import glob
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET_SR = 24000
RASA_REPO, RASA_REVISION = "ai4bharat/Rasa", "d6c802417f027f48b8fb517cd131c6ae4eb9b9ea"
IVR_REPO = "ai4bharat/indicvoices_r"


def read_list(path):
    with open(path, encoding="utf-8") as f:
        return [(r["utt_id"], r["corpus"]) for r in csv.DictReader(f, delimiter="\t")]


def decode_audio(a, dtype):
    """Undecoded datasets Audio value ({"bytes", "path"}) -> (mono array, sample rate).

    Both corpora store 48 kHz 16-bit WAV (IndicVoices-R in stereo). Channels are
    averaged; the dtype matches the datasets decoder (float64 for IndicVoices-R,
    float32 for Rasa).
    """
    import io

    import soundfile as sf

    x, sr = sf.read(io.BytesIO(a["bytes"]), dtype=dtype, always_2d=True)
    return x.mean(axis=1), int(sr)


def load_split(repo, config, revision):
    """Streaming test split with undecoded audio: rows we skip cost no decoding."""
    from datasets import Audio, load_dataset

    ds = load_dataset(repo, config, split="test", streaming=True, revision=revision)
    return ds.cast_column("audio", Audio(decode=False))


def write_wav(path, x, sr):
    import soundfile as sf
    import soxr

    if sr != TARGET_SR:
        x = soxr.resample(x, sr, TARGET_SR)  # quality "HQ" = librosa's default "soxr_hq"
    sf.write(path, x, TARGET_SR)  # 16-bit PCM
    return len(x) / TARGET_SR


class Writer:
    def __init__(self, out_dir, name, workers):
        self.dir = os.path.join(out_dir, name)
        self.wav_dir = os.path.join(self.dir, "wav")
        os.makedirs(self.wav_dir, exist_ok=True)
        self.rows = {}
        self.pool = ThreadPoolExecutor(workers)
        self.jobs = []

    def add(self, utt, text, spk, x, sr):
        path = os.path.abspath(os.path.join(self.wav_dir, f"{utt}.wav"))
        # Transcripts are kept verbatim (including non-breaking spaces); only
        # line breaks, impossible in a Kaldi file, are replaced.
        text = text.replace("\r", " ").replace("\n", " ")
        self.rows[utt] = [path, text, spk, None]
        self.jobs.append((utt, self.pool.submit(write_wav, path, x, sr)))

    def close(self):
        for utt, job in self.jobs:
            self.rows[utt][3] = job.result()
        self.pool.shutdown()
        files = {"wav.scp": 0, "text": 1, "utt2spk": 2, "utt2dur": 3}
        for name, k in files.items():
            with open(os.path.join(self.dir, name), "w", encoding="utf-8") as f:
                for utt in sorted(self.rows):
                    v = self.rows[utt][k]
                    f.write(f"{utt} {v:.3f}\n" if name == "utt2dur" else f"{utt} {v}\n")


def rasa(language, wanted, writer, revision):
    ds = load_split(RASA_REPO, language, revision)
    found = 0
    for r in ds:
        # Some filenames carry a trailing space; the ids were built from the stripped name.
        utt = f"rasa_{r['language'].lower()}_{r['filename'].strip()}"
        if utt in wanted and utt not in writer.rows:
            x, sr = decode_audio(r["audio"], "float32")
            writer.add(utt, r["text"].strip(), f"{r['language']}_{r['gender']}", x, sr)
            found += 1
    return found


def ivr(language, wanted, writer, revision):
    by_row = {}
    for utt in wanted:
        row = int(utt.rsplit("_", 1)[1])
        by_row[row] = utt
    ds = load_split(IVR_REPO, language, revision)
    found = 0
    for i, r in enumerate(ds):
        utt = by_row.get(i)
        if utt is None:
            continue
        spk = r.get("speaker_id", "unknown")
        if utt != f"{language}_test_{spk}_{i:06d}":
            raise SystemExit(f"{IVR_REPO}/{language} row {i} is speaker {spk}, but the list "
                             f"has {utt}: this dataset revision is ordered differently from "
                             f"the one the lists were made from; pass --ivr-revision")
        x, sr = decode_audio(r["audio"], "float64")
        writer.add(utt, r["text"], spk, x, sr)
        found += 1
        if found == len(wanted):
            break
    return found


def librispeech(root, wanted, writer):
    import soundfile as sf

    if not root:
        raise SystemExit("test_clean needs --librispeech-dir (.../LibriSpeech/test-clean)")
    text = {}
    for p in glob.glob(os.path.join(root, "*", "*", "*.trans.txt")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                u, t = line.rstrip("\n").split(" ", 1)
                text[u] = t
    found = 0
    for utt in sorted(wanted):
        spk, chap, _ = utt.split("-")
        x, sr = sf.read(os.path.join(root, spk, chap, f"{utt}.flac"), dtype="float32")
        writer.add(utt, text[utt], spk, x if x.ndim == 1 else x.mean(axis=1), sr)
        found += 1
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default=os.path.join(HERE, "test_sets"))
    p.add_argument("--lists-dir", default=os.path.join(HERE, "lists", "codec"))
    p.add_argument("--sets", nargs="*", default=None, help="default: every list")
    p.add_argument("--librispeech-dir", default=None)
    p.add_argument("--rasa-revision", default=RASA_REVISION)
    p.add_argument("--ivr-revision", default=None)
    p.add_argument("--workers", type=int, default=8, help="threads writing wav files")
    args = p.parse_args()

    names = args.sets or sorted(os.path.basename(f)[:-4]
                                for f in glob.glob(os.path.join(args.lists_dir, "*.tsv")))
    failed = []
    for name in names:
        listed = read_list(os.path.join(args.lists_dir, f"{name}.tsv"))
        by_corpus = {}
        for utt, corpus in listed:
            by_corpus.setdefault(corpus, set()).add(utt)
        writer = Writer(args.out_dir, name, args.workers)
        language = name.capitalize()
        for corpus, wanted in sorted(by_corpus.items()):
            print(f"[{name}] {corpus}: {len(wanted)} utterances", flush=True)
            if corpus == "rasa":
                n = rasa(language, wanted, writer, args.rasa_revision)
            elif corpus == "indicvoices-r":
                n = ivr(language, wanted, writer, args.ivr_revision)
            elif corpus == "librispeech":
                n = librispeech(args.librispeech_dir, wanted, writer)
            else:
                raise SystemExit(f"unknown corpus {corpus}")
            if n != len(wanted):
                missing = sorted(wanted - set(writer.rows))
                failed.append(f"{name}/{corpus}: {len(missing)} of {len(wanted)} not found, "
                              f"e.g. {missing[:3]}")
        writer.close()
        print(f"[{name}] wrote {len(writer.rows)} utterances to {writer.dir}", flush=True)
    if failed:
        print("INCOMPLETE:\n  " + "\n  ".join(failed), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
