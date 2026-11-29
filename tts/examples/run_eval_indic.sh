#!/bin/bash

# Zero-shot TTS evaluation: the 51,780 prompt-target pairs of ../eval/lists/tts,
# over 22 Indian-language test sets (Rasa + IndicVoices-R) and LibriSpeech test-clean.
#
#   TEST_ROOT=../eval/test_sets bash examples/run_eval_indic.sh
#
# Stages (stage=N stop_stage=M to select; every stage resumes, skipping finished utterances):
#   0  build the lists: the pairs from ../eval/lists/tts, with text and
#      audio paths from the test sets prepared by ../eval/prepare_test_sets.py
#   1  synthesize with each system in SYSTEMS (gt links the real recordings)
#   3  score: WER (IndicConformer-600M CTC for Indian languages, faster-whisper
#      large-v3 for English), SIM (RawNet3, generated vs. prompt) and UTMOS22
#   4  table: <EVAL_DIR>/results.md and results.csv, with Indic and overall means
#
# Systems (SYSTEMS):
#   inhc_omnivoice  IN-HC-OmniVoice ($INHC_OMNIVOICE: Hugging Face id or a local checkpoint)
#   gt              the real target recordings
# Decoding: 32 steps, guidance 2.0, layer penalty 5, no prompt
# pre-processing, output post-processing or denoising.
#
# ASR models go in $ASR_MODELS (see codec/run_eval.sh for the download commands).
# Synthesis needs tts/ installed; scoring needs the codec's [eval] extra. Set
# OV_PY / HC_PY to use different interpreters for the two.

set -euo pipefail

stage=${stage:-0}
stop_stage=${stop_stage:-4}
NJ=${NJ:-1}                                  # processes per GPU, every stage
LIMIT=${LIMIT:-}                             # first N targets per test set (quick checks)
EVAL_DIR=${EVAL_DIR:-exp/eval_indic}
SYSTEMS=${SYSTEMS:-"inhc_omnivoice gt"}
TEST_SETS=${TEST_SETS:-}                     # e.g. "hindi tamil test_clean"; default all 23

TEST_ROOT=${TEST_ROOT:-../eval/test_sets}
PAIRS_DIR=${PAIRS_DIR:-../eval/lists/tts}
INHC_OMNIVOICE=${INHC_OMNIVOICE:-inhc-submission/IN-HC-OmniVoice}
export ASR_MODELS=${ASR_MODELS:-../asr_models}
OV_PY=${OV_PY:-python}                       # synthesis
HC_PY=${HC_PY:-python}                       # scoring

cd "$(dirname "$0")/.."
REPO=$(pwd)
for v in TEST_ROOT PAIRS_DIR ASR_MODELS; do
    [ -e "${!v}" ] && printf -v $v '%s' "$(realpath "${!v}")"
done
export PYTHONPATH=${REPO}:${PYTHONPATH:-}
LIST_DIR=${EVAL_DIR}/lists
mkdir -p ${LIST_DIR}

log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

# Stage 0: test lists
if [ $stage -le 0 ] && [ $stop_stage -ge 0 ]; then
    ${OV_PY} -m omnivoice.eval.indic.build_lists --data_root ${TEST_ROOT} \
        --pairs_dir ${PAIRS_DIR} --out_dir ${LIST_DIR} ${TEST_SETS:+--test_sets ${TEST_SETS}}
fi
LISTS=$(ls ${LIST_DIR}/*.jsonl)

# Combined list of the targets <system> has not synthesized yet; prints the count.
todo_list() {
    ${OV_PY} - "$1" "$2" ${LIMIT:-0} ${LISTS} <<'PY'
import json, os, sys
wav_dir, out, limit, lists = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
n = 0
with open(out, "w", encoding="utf-8") as f:
    for p in lists:
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        for r in rows[: limit or None]:
            if not os.path.exists(os.path.join(wav_dir, r["id"] + ".wav")):
                f.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
print(n)
PY
}

OV_OPTS="--preprocess_prompt False --postprocess_output False \
         --batch_duration 600 --audio_chunk_threshold 1000 ${GEN_OPTS:-}"

synth() {  # synth <system> <model> [extra infer_batch options]
    local sys=$1 model=$2; shift 2
    local out=${EVAL_DIR}/gen/${sys}; mkdir -p ${out}
    local n=$(todo_list ${out} ${EVAL_DIR}/todo_${sys}.jsonl)
    log "[gen ${sys}] ${n} to synthesize with ${model}"
    if [ "$n" -gt 0 ]; then
        ${OV_PY} -m omnivoice.cli.infer_batch --model ${model} \
            --test_list ${EVAL_DIR}/todo_${sys}.jsonl --res_dir ${out} \
            --nj_per_gpu ${NJ} ${OV_OPTS} "$@"
    fi
}

# Stage 1: synthesis (+ ground truth as symlinks)
if [ $stage -le 1 ] && [ $stop_stage -ge 1 ]; then
    for sys in ${SYSTEMS}; do
        t0=$(date +%s)
        case ${sys} in
        inhc_omnivoice)     synth ${sys} ${INHC_OMNIVOICE} --denoise False ;;
        gt)
            out=${EVAL_DIR}/gen/${sys}; mkdir -p ${out}
            ${OV_PY} - ${out} ${LIMIT:-0} ${LISTS} <<'PY'
import json, os, sys
out, limit = sys.argv[1], int(sys.argv[2])
for p in sys.argv[3:]:
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    for r in rows[: limit or None]:
        dst = os.path.join(out, r["id"] + ".wav")
        if not os.path.lexists(dst):
            os.symlink(os.path.abspath(r["gt_audio"]), dst)
PY
            ;;
        *) echo "unknown system ${sys}" >&2; exit 1 ;;
        esac
        log "[gen ${sys}] done in $(( $(date +%s) - t0 )) s"
    done
fi

# (Stage 2 is unused.)

# Stage 3: ASR, SIM and UTMOS
if [ $stage -le 3 ] && [ $stop_stage -ge 3 ]; then
    for sys in ${SYSTEMS}; do
        t0=$(date +%s); log "[score ${sys}]"
        ${HC_PY} omnivoice/eval/indic/score_hc.py --test_lists ${LISTS} \
            --wav_dir ${EVAL_DIR}/gen/${sys} --out_dir ${EVAL_DIR}/hc/${sys} \
            --fw_model ${ASR_MODELS}/faster-whisper-large-v3 \
            --ic_model ${ASR_MODELS}/indic-conformer-600m-multilingual \
            --nj_per_gpu ${NJ} ${LIMIT:+--limit ${LIMIT}}
        log "[score ${sys}] done in $(( $(date +%s) - t0 )) s"
    done
fi

# Stage 4: table
if [ $stage -le 4 ] && [ $stop_stage -ge 4 ]; then
    ${HC_PY} omnivoice/eval/indic/score.py --eval_dir ${EVAL_DIR} \
        --systems ${SYSTEMS}
fi
