#!/usr/bin/env python3
"""Build the zero-shot TTS test lists from Kaldi-style test dirs.

With ``--pairs_dir ../eval/lists/tts`` (what run_eval_indic.sh does) the
prompt-target pairs are read from ``<pairs_dir>/<test_set>.tsv``
(target_id, prompt_id, language_id). Without it, pairs are drawn afresh: every
target of ``--min_sec``..``--max_sec`` gets a different utterance of the same
speaker as prompt, picked at random (fixed seed) among those lasting
``--prompt_min_sec``..``--prompt_max_sec``, or the one closest to the middle of
that range if the speaker has none.

Test dirs are ``<data_root>/<test_set>`` (as written by
eval/prepare_test_sets.py; ``<data_root>/<test_set>_test`` is also accepted),
each with wav.scp and text (plus utt2spk and utt2dur when drawing pairs).

Writes ``<out_dir>/<test_set>.jsonl`` in the format ``omnivoice.cli.infer_batch``
and the scorers read::

    id, text, ref_audio, ref_text, language_id, language_name, gt_audio,
    speaker, asr_lang
"""

import argparse
import json
import os
import random

# test set -> (language name, OmniVoice language id, ASR language code)
TEST_SETS = {
    "assamese": ("Assamese", "as", "as"),
    "bengali": ("Bengali", "bn", "bn"),
    "bodo": ("Bodo", "brx", "brx"),
    "dogri": ("Dogri", "dgo", "doi"),
    "gujarati": ("Gujarati", "gu", "gu"),
    "hindi": ("Hindi", "hi", "hi"),
    "kannada": ("Kannada", "kn", "kn"),
    "kashmiri": ("Kashmiri", "ks", "ks"),
    "konkani": ("Konkani", "knn", "kok"),
    "maithili": ("Maithili", "mai", "mai"),
    "malayalam": ("Malayalam", "ml", "ml"),
    "manipuri": ("Manipuri", "mni", "mni"),
    "marathi": ("Marathi", "mr", "mr"),
    "nepali": ("Nepali", "npi", "ne"),
    "odia": ("Odia", "ory", "or"),
    "punjabi": ("Punjabi", "pa", "pa"),
    "sanskrit": ("Sanskrit", "sa", "sa"),
    "santali": ("Santali", "sat", "sat"),
    "sindhi": ("Sindhi", "sd", "sd"),
    "tamil": ("Tamil", "ta", "ta"),
    "telugu": ("Telugu", "te", "te"),
    "urdu": ("Urdu", "ur", "ur"),
    # LibriSpeech test-clean; transcribed with Whisper, not IndicConformer.
    "test_clean": ("English", "en", "en"),
}


def read_kv(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split(maxsplit=1)
            if len(parts) == 2:
                out[parts[0]] = parts[1]
    return out


def read_pairs(path):
    """<pairs_dir>/<test_set>.tsv -> [(target_id, prompt_id, language_id)]."""
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        if header[:2] != ["target_id", "prompt_id"]:
            raise SystemExit(f"{path}: unexpected header {header}")
        return [tuple(l.rstrip("\n").split("\t")) for l in f if l.strip()]


def test_dir(data_root, name):
    for d in (os.path.join(data_root, name), os.path.join(data_root, name + "_test")):
        if os.path.isdir(d):
            return d
    raise SystemExit(f"no test dir for {name} under {data_root}")


def sentence_case(t):
    """LibriSpeech transcripts are ALL CAPS; TTS models expect normal casing."""
    t = t.lower()
    return t[:1].upper() + t[1:]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--pairs_dir", default=None,
                   help="dir of <test_set>.tsv prompt-target pairs (eval/lists/tts); "
                   "without it, prompts are drawn as described above")
    p.add_argument("--test_sets", nargs="*", default=list(TEST_SETS))
    p.add_argument("--min_sec", type=float, default=1.0)
    p.add_argument("--max_sec", type=float, default=30.0)
    p.add_argument("--prompt_min_sec", type=float, default=3.0)
    p.add_argument("--prompt_max_sec", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    mid = (args.prompt_min_sec + args.prompt_max_sec) / 2
    for name in args.test_sets:
        lang_name, lang_id, asr_lang = TEST_SETS[name]
        d = test_dir(args.data_root, name)
        wavs = read_kv(os.path.join(d, "wav.scp"))
        texts = read_kv(os.path.join(d, "text"))
        spk_path, dur_path = os.path.join(d, "utt2spk"), os.path.join(d, "utt2dur")
        spk = read_kv(spk_path) if os.path.exists(spk_path) else {}
        if name == "test_clean":
            texts = {u: sentence_case(t) for u, t in texts.items()}

        def row(u, ref, s):
            return {
                "id": u,
                "text": texts[u],
                "ref_audio": wavs[ref],
                "ref_text": texts[ref],
                "language_id": lang_id,
                "language_name": lang_name,
                "gt_audio": wavs[u],
                "speaker": s,
                "asr_lang": asr_lang,
            }

        rows, skipped = [], 0
        if args.pairs_dir:
            pairs = read_pairs(os.path.join(args.pairs_dir, f"{name}.tsv"))
            missing = [u for t, p, _ in pairs for u in (t, p) if u not in wavs or u not in texts]
            if missing:
                raise SystemExit(f"{name}: {len(missing)} listed utterances missing from {d}, "
                                 f"e.g. {missing[:3]}; re-run eval/prepare_test_sets.py")
            for t, p, lid in pairs:
                if lid != lang_id:
                    raise SystemExit(f"{name}: language {lid} in the pairs, expected {lang_id}")
                rows.append(row(t, p, spk.get(t)))
        else:
            dur = {u: float(x) for u, x in read_kv(dur_path).items()}
            by_spk = {}
            for u in sorted(wavs):
                if u in texts and u in spk and u in dur:
                    by_spk.setdefault(spk[u], []).append(u)
            rng = random.Random(args.seed)
            for s in sorted(by_spk):
                utts = by_spk[s]
                for u in utts:
                    if not (args.min_sec <= dur[u] <= args.max_sec):
                        skipped += 1
                        continue
                    others = [v for v in utts if v != u]
                    if not others:
                        skipped += 1
                        continue
                    ok = [v for v in others
                          if args.prompt_min_sec <= dur[v] <= args.prompt_max_sec]
                    ref = rng.choice(ok) if ok else min(others, key=lambda v: abs(dur[v] - mid))
                    rows.append(row(u, ref, s))
        with open(os.path.join(args.out_dir, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name:<15} {len(rows):5d} targets"
              + ("" if args.pairs_dir else f" ({skipped} skipped by duration)"))


if __name__ == "__main__":
    main()
