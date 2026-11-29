#!/bin/bash
# Codec evaluation: decode every test utterance at 1, 2, 4, 8
# and 12 codebooks, then score WER, SIM and UTMOS. A thin wrapper over
# evaluate.py, looping arms x test sets.
#
#   bash run_eval.sh                                         # released checkpoint, all 23 test sets
#   bash run_eval.sh decode,wer,sim,utmos released "hindi tamil test_clean"
#   bash run_eval.sh decode,wer,sim,utmos train hindi          # newest checkpoint of your own run (STEP=<n> to pick one)
#
# Test sets: build them first with ../eval/prepare_test_sets.py, which writes
# <TEST_ROOT>/<name>/{wav.scp,text,utt2spk,utt2dur,wav/} for the utterances in
# ../eval/lists/codec. ASR models: IndicConformer-600M (Indian languages; gated on
# Hugging Face, accept its terms first) and faster-whisper large-v3 (English),
# downloaded into $ASR_MODELS:
#   hf download ai4bharat/indic-conformer-600m-multilingual --local-dir $ASR_MODELS/indic-conformer-600m-multilingual
#   hf download Systran/faster-whisper-large-v3 --local-dir $ASR_MODELS/faster-whisper-large-v3
#
# Env knobs (all optional):
#   TEST_ROOT    prepared test sets (default ../eval/test_sets)
#   ASR_MODELS   dir with the two ASR models (default ../asr_models)
#   OUT_ROOT     decoded audio (default inference_audios); TAG labels the run
#   QUANTIZERS   default 1,2,4,8,12        BATCH_SIZE   decode batch (default 16)
#   SIM_BACKEND  rawnet3 (default) or ecapa  DEVICE NGPU STEP CKPT_ROOT INHC_CKPT OUT_CSV
set -euo pipefail
cd "$(dirname "$0")"
source ./arms.sh

DEVICE=${DEVICE:-cuda:0}
NGPU=${NGPU:-1}
QUANTIZERS=${QUANTIZERS:-1,2,4,8,12}
# Peak memory is set by the longest utterance in a batch; lower this on a busy GPU.
BATCH_SIZE=${BATCH_SIZE:-16}
SIM_BACKEND=${SIM_BACKEND:-rawnet3}
TAG=${TAG:-}
OUT_ROOT=${OUT_ROOT:-inference_audios}
OUT_CSV=${OUT_CSV:-results/eval_runs.csv}
TEST_ROOT=${TEST_ROOT:-../eval/test_sets}
ASR_MODELS=${ASR_MODELS:-../asr_models}
EVAL_PY=${EVAL_PY:-python}

# test set -> language code. Indian languages use IndicConformer; English
# (LibriSpeech test-clean) uses faster-whisper.
declare -A LANG_CODE=(
  [assamese]=as   [bengali]=bn    [bodo]=brx     [dogri]=doi   [gujarati]=gu
  [hindi]=hi      [kannada]=kn    [kashmiri]=ks  [konkani]=kok [maithili]=mai
  [malayalam]=ml  [manipuri]=mni  [marathi]=mr   [nepali]=ne   [odia]=or
  [punjabi]=pa    [sanskrit]=sa   [santali]=sat  [sindhi]=sd   [tamil]=ta
  [telugu]=te     [urdu]=ur       [test_clean]=en
)
ALL_TESTS="assamese bengali bodo dogri gujarati hindi kannada kashmiri konkani maithili malayalam manipuri marathi nepali odia punjabi sanskrit santali sindhi tamil telugu urdu test_clean"

STAGES=${1:-decode,wer,sim,utmos}
ARMS=${2:-released}
TESTS=${3:-$ALL_TESTS}

# benchmark is per checkpoint, not per test set
if [[ "$STAGES" == "benchmark" ]]; then TESTS="__none__"; fi

for arm in $ARMS; do
  [[ -n "${CONFIG[$arm]:-}" ]] || { echo "unknown arm: $arm (have: ${!CONFIG[*]})" >&2; exit 1; }
  CK=$(pick_ckpt "$arm")
  if [[ -z "$CK" ]]; then
    echo ">>> SKIP $arm -- no checkpoint found"
    continue
  fi
  LABEL=${TAG:-$arm}

  for test in $TESTS; do
    if [[ "$test" == "__none__" ]]; then
      echo ">>> $arm  [benchmark]  <-  $CK"
      "$EVAL_PY" evaluate.py --stages benchmark \
        --config "${CONFIG[$arm]}" --ckpt "$CK/model.safetensors" \
        --benchmark-scp "$TEST_ROOT/test_clean/wav.scp" \
        --out-dir "$OUT_ROOT/$LABEL" --device "$DEVICE" --out-csv "$OUT_CSV"
      continue
    fi
    [[ -n "${LANG_CODE[$test]:-}" ]] || { echo "unknown test set: $test" >&2; exit 1; }
    [[ -f "$TEST_ROOT/$test/wav.scp" ]] || { echo "missing $TEST_ROOT/$test/wav.scp; run ../eval/prepare_test_sets.py first" >&2; exit 1; }
    lang=${LANG_CODE[$test]}
    backend=indicconformer; [[ "$lang" == en ]] && backend=whisper
    OUT="$OUT_ROOT/$LABEL/$test"
    echo ">>> $arm / $test  [$STAGES]  <-  $CK"
    "$EVAL_PY" evaluate.py --stages "$STAGES" \
      --config "${CONFIG[$arm]}" --ckpt "$CK/model.safetensors" \
      --wav-scp "$TEST_ROOT/$test/wav.scp" --out-dir "$OUT" \
      --ref "$TEST_ROOT/$test/text" --gt-dir "$TEST_ROOT/$test/wav" --lang "$lang" \
      --asr-backend "$backend" \
      --indicconformer-path "$ASR_MODELS/indic-conformer-600m-multilingual" \
      --asr-model "$ASR_MODELS/faster-whisper-large-v3" \
      --quantizers "$QUANTIZERS" --sim-backend "$SIM_BACKEND" \
      --batch-size "$BATCH_SIZE" \
      --ngpu "$NGPU" --device "$DEVICE" --out-csv "$OUT_CSV"
  done
done
