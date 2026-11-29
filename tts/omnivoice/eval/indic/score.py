#!/usr/bin/env python3
"""Aggregate WER / SIM / UTMOS per system and test set into one table.

Reads, per system:
    <eval_dir>/hc/<system>/<test_set>.jsonl   IndicConformer / faster-whisper hyps,
                                              SIM (RawNet3 vs prompt), UTMOS
                                              (score_hc.py)

WER follows codec/score_wer.py: references lower-cased, then both
sides normalised with its ``normalize_text`` (lower-case, strip
``string.punctuation``, collapse whitespace), corpus-level ``jiwer.wer``.
Columns:
    WER-IC    IndicConformer-600M CTC (Indic sets)
    WER-Wh    faster-whisper large-v3 (English set)
A target with no generated audio / transcript counts as an empty hypothesis
(all deletions) and is listed under "missing". SIM / UTMOS average over the
clips that were scored. ``--no_sim`` systems get a blank SIM.
"""

import argparse
import json
import os
import re
import string

import jiwer


# Column headers in results.md; results.csv keeps the system ids.
DISPLAY_NAMES = {
    "inhc_omnivoice": "IN-HC-OmniVoice",
    "gt": "Ground truth",
}


def normalize_text(text):
    """As codec/score_wer.py: lowercase, drop ASCII punctuation, collapse spaces."""
    if not text:
        return ""
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", text).strip()


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def wer(refs, hyps_by_id, key=None):
    R, H, missing = [], [], 0
    for r in refs:
        ref = normalize_text(r["text"].lower())
        if not ref:
            continue
        h = hyps_by_id.get(r["id"])
        if h is None:
            missing += 1
            h = ""
        R.append(ref)
        H.append(normalize_text(h))
    return 100 * jiwer.wer(R, H), missing, len(R)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval_dir", required=True)
    p.add_argument("--systems", nargs="+", required=True)
    p.add_argument("--no_sim", nargs="*", default=[])
    p.add_argument("--out", default=None, help="markdown (default <eval_dir>/results.md)")
    args = p.parse_args()

    lists = sorted(f[:-6] for f in os.listdir(os.path.join(args.eval_dir, "lists"))
                   if f.endswith(".jsonl"))
    metrics = ["wer_ic", "wer_wh", "sim_rawnet3", "utmos"]
    table, csv = {}, ["system,test_set,language,n,missing,"
                      + ",".join(metrics)]
    for system in args.systems:
        for ts in lists:
            refs = load_jsonl(os.path.join(args.eval_dir, "lists", f"{ts}.jsonl"))
            hc = [h for h in load_jsonl(os.path.join(args.eval_dir, "hc", system, f"{ts}.jsonl"))
                  if "error" not in h]
            if not hc:
                continue
            row = dict.fromkeys(metrics)
            missing = 0
            if refs[0]["language_id"] == "en":
                row["wer_wh"], missing, n = wer(refs, {h["id"]: h["hyp_fw"] for h in hc})
            else:
                row["wer_ic"], missing, n = wer(refs, {h["id"]: h["hyp_ic"] for h in hc})
            if system not in args.no_sim:
                row["sim_rawnet3"] = mean(h.get("sim_rawnet3") for h in hc)
            row["utmos"] = mean(h.get("utmos") for h in hc)
            row.update(lang=refs[0]["language_name"], n=n, missing=missing)
            table[(system, ts)] = row
            csv.append(f"{system},{ts},{row['lang']},{n},{missing},"
                       + ",".join("" if row[k] is None else f"{row[k]:.4f}" for k in metrics))

    titles = {"wer_ic": "WER % — IndicConformer CTC (Indic) ↓",
              "wer_wh": "WER % — Whisper-large-v3 (English) ↓",
              "sim_rawnet3": "SIM — RawNet3 vs prompt ↑",
              "utmos": "UTMOS ↑"}
    digits = {"sim_rawnet3": 3, "utmos": 2}
    md = []
    for k in metrics:
        rows_ts = [ts for ts in lists
                   if any(table.get((s, ts), {}).get(k) is not None for s in args.systems)]
        if not rows_ts:
            continue
        d = digits.get(k, 2)
        md += [f"\n### {titles[k]}\n", "| Test set | " + " | ".join(DISPLAY_NAMES.get(x, x) for x in args.systems) + " |",
               "|---|" + "---|" * len(args.systems)]
        for ts in rows_ts:
            lang = next(table[(s, ts)]["lang"] for s in args.systems if (s, ts) in table)
            cells = ["" if table.get((s, ts), {}).get(k) is None else f"{table[(s, ts)][k]:.{d}f}"
                     for s in args.systems]
            md.append(f"| {lang} | " + " | ".join(cells) + " |")
        # Means over the rows of this table: over the Indic test sets only, and
        # over all of them.
        indic_ts = [ts for ts in rows_ts if ts != "test_clean"]
        for label, sets in (("Indic mean", indic_ts), ("Overall mean", rows_ts)):
            if len(sets) < 2 or (label == "Overall mean" and sets == indic_ts):
                continue
            avgs = []
            for s in args.systems:
                v = [table[(s, ts)][k] for ts in sets
                     if (s, ts) in table and table[(s, ts)][k] is not None]
                avgs.append(f"{sum(v)/len(v):.{d}f}" if len(v) == len(sets) else "")
            md.append(f"| **{label}** | " + " | ".join(avgs) + " |")
    miss = [f"{s}/{ts}: {r['missing']}" for (s, ts), r in table.items() if r["missing"]]
    if miss:
        md.append("\nMissing outputs (scored as empty hypotheses): " + ", ".join(miss))

    out = args.out or os.path.join(args.eval_dir, "results.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.splitext(out)[0] + ".csv", "w", encoding="utf-8") as f:
        f.write("\n".join(csv) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
