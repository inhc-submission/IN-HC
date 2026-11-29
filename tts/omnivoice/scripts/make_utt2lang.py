#!/usr/bin/env python3
"""Derive per-utterance language ids for an ESPnet data dir from its wav paths.

Writes ``<out_dir>/utt2lang`` (``<utt> <omnivoice language id>``) and links
``wav.scp``, ``text`` and ``utt2dur`` from ``--data_dir``, so ``<out_dir>`` can
be passed straight to ``extract_hybridcodec_tokens.py --data_dir``.

The language is read from the wav path: below the corpus directory (the
component after ``--root_marker``, e.g. ``.../data_prep/ivr/Bodo/train/...``),
the first path component -- or ``_``-separated piece of one, e.g.
``IISc_SPICORProject_English_Male_Spk001_HC`` -- that is a language name known
to ``omnivoice.utils.lang_map``. Corpora whose paths carry no language name are
given one with ``--corpus_lang``. Any utterance left unresolved is an error.

Example:
    python -m omnivoice.scripts.make_utt2lang \\
        --data_dir .../dataprep/multilingual_tts_5k \\
        --out_dir data/multilingual_tts_5k \\
        --corpus_lang LibriTTS=English
"""

import argparse
import collections
import os

from omnivoice.utils.lang_map import LANG_NAME_TO_ID


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--root_marker", nargs="+", default=["data_prep", "dataset"],
                   help="Path components that directly precede the corpus directory.")
    p.add_argument("--corpus_lang", nargs="*", default=[],
                   help="CORPUS=Language for corpora without a language in the path.")
    return p.parse_args()


def language_of(path, root_markers, corpus_lang):
    parts = path.split("/")
    roots = [i for i, c in enumerate(parts) if c in root_markers]
    if not roots:
        return None
    rest = parts[roots[-1] + 1 : -1]  # corpus dir .. parent of the wav
    if rest and rest[0] in corpus_lang:
        return corpus_lang[rest[0]]
    for comp in rest[1:]:
        for piece in [comp] + comp.split("_"):
            lang = LANG_NAME_TO_ID.get(piece.lower())
            if lang is not None:
                return lang
    return None


def main():
    args = parse_args()
    corpus_lang = {}
    for item in args.corpus_lang:
        corpus, name = item.split("=", 1)
        corpus_lang[corpus] = LANG_NAME_TO_ID[name.lower()]

    dur = {}
    utt2dur = os.path.join(args.data_dir, "utt2dur")
    if os.path.exists(utt2dur):
        with open(utt2dur) as f:
            for line in f:
                u, d = line.split()
                dur[u] = float(d)

    os.makedirs(args.out_dir, exist_ok=True)
    hours = collections.Counter()
    counts = collections.Counter()
    unresolved = []
    with open(os.path.join(args.data_dir, "wav.scp"), encoding="utf-8") as fin, \
            open(os.path.join(args.out_dir, "utt2lang"), "w", encoding="utf-8") as fout:
        for line in fin:
            utt, path = line.rstrip("\n").split(maxsplit=1)
            lang = language_of(path, args.root_marker, corpus_lang)
            if lang is None:
                unresolved.append(line.rstrip("\n"))
                continue
            fout.write(f"{utt} {lang}\n")
            counts[lang] += 1
            hours[lang] += dur.get(utt, 0.0) / 3600

    if unresolved:
        raise SystemExit(f"{len(unresolved)} utterances without a language, e.g.:\n"
                         + "\n".join(unresolved[:10]))

    for name in ("wav.scp", "text", "utt2dur"):
        src = os.path.abspath(os.path.join(args.data_dir, name))
        dst = os.path.join(args.out_dir, name)
        if os.path.exists(src) and not os.path.lexists(dst):
            os.symlink(src, dst)

    for lang, n in counts.most_common():
        print(f"{lang:<5} {n:9d} utts {hours[lang]:8.1f} h")
    print(f"total {sum(counts.values()):9d} utts {sum(hours.values()):8.1f} h, "
          f"{len(counts)} languages")


if __name__ == "__main__":
    main()
