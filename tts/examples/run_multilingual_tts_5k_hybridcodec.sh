#!/bin/bash

# Train IN-HC-OmniVoice: OmniVoice initialised from Qwen3-0.6B,
# trained for 100k steps on the 5.1k h multilingual TTS set (26 Indian languages
# + English) tokenized with IN-HC, on the first 8 codebooks (2.1 kbps).
#
#   SRC_DATA=<Kaldi-style data dir> bash examples/run_multilingual_tts_5k_hybridcodec.sh
#
# SRC_DATA holds wav.scp, text and utt2dur, plus utt2lang (<utt> <language id>,
# ids from omnivoice/utils/lang_map.py, e.g. hi, ta, brx, en) if you have it.
# Without utt2lang, stage 0 derives it from the wav paths
# (omnivoice/scripts/make_utt2lang.py; see its docstring for the layout it expects).
#
# Languages are sampled in proportion to their duration: every utterance goes
# into one shuffled pool of shards. No dev set is held out.
# Run from any directory; stage=N stop_stage=M select stages. DATA_DIR, TOKEN_DIR
# and OUTPUT_DIR are relative to tts/; SRC_DATA and the configs to the caller.

set -euo pipefail

stage=${stage:-0}
stop_stage=${stop_stage:-3}

# ====== Modify as needed ======
# The released model used 2 GPUs x 32,768 tokens per step (batch_tokens in the config).
# More GPUs give a larger global batch; scale batch_tokens down to match.
GPU_IDS=${GPU_IDS:-"0,1"}
NUM_GPUS=$(( $(tr -cd , <<< "$GPU_IDS" | wc -c) + 1 ))
# Token extraction encodes one utterance at a time; several processes per GPU
# keep it busy. Keep NUM_GPUS * PROCS_PER_GPU * (EXTRACT_WORKERS + 1) <= CPU cores.
PROCS_PER_GPU=${PROCS_PER_GPU:-1}
EXTRACT_WORKERS=${EXTRACT_WORKERS:-6}

# Interpreters: by default the active environment for both steps. Set them to
# use separate environments for the codec and the TTS model.
CODEC_PY=${CODEC_PY:-python}          # token extraction (needs codec/ installed)
TRAIN_PY=${TRAIN_PY:-python}          # training (needs tts/ installed)
ACCELERATE=${ACCELERATE:-accelerate}  # multi-GPU launcher (same environment as TRAIN_PY)

SRC_DATA=${SRC_DATA:?set SRC_DATA to the Kaldi-style TTS data dir (wav.scp, text, utt2dur[, utt2lang])}
CODEC=${CODEC:-inhc-submission/IN-HC}    # IN-HC codec: Hugging Face id or local dir (e.g. ../checkpoints/IN-HC)

DATA_DIR=${DATA_DIR:-data/multilingual_tts_5k}              # links to SRC_DATA + utt2lang
TOKEN_DIR=${TOKEN_DIR:-data/tokens/multilingual_tts_5k}      # all 12 IN-HC codebooks; the config trains on the first 8
MAX_UTTS=${MAX_UTTS:-}                                       # e.g. "--max_utts 1000" to use a subset
TRAIN_CONFIG=${TRAIN_CONFIG:-examples/config/train_config_multilingual_tts_5k_hybridcodec_8cb.json}
DATA_CONFIG=${DATA_CONFIG:-}                                 # default: written for ${TOKEN_DIR}/data.lst
OUTPUT_DIR=${OUTPUT_DIR:-exp/omnivoice_multilingual_tts_5k_hybridcodec_8cb}
# =================================

# paths given relative to the caller's directory
SRC_DATA=$(realpath "$SRC_DATA")
[ -f "$TRAIN_CONFIG" ] && TRAIN_CONFIG=$(realpath "$TRAIN_CONFIG")
[ -n "$DATA_CONFIG" ] && [ -f "$DATA_CONFIG" ] && DATA_CONFIG=$(realpath "$DATA_CONFIG")
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
IFS=',' read -ra GPUS <<< "$GPU_IDS"

# Stage 0: per-utterance language ids
if [ $stage -le 0 ] && [ $stop_stage -ge 0 ]; then
    mkdir -p ${DATA_DIR}
    if [ -f ${SRC_DATA}/utt2lang ]; then
        echo "Stage 0: using ${SRC_DATA}/utt2lang"
        for f in wav.scp text utt2dur utt2lang; do
            [ -f ${SRC_DATA}/$f ] && ln -sfn $(realpath ${SRC_DATA}/$f) ${DATA_DIR}/$f
        done
    else
        echo "Stage 0: deriving utt2lang from the wav paths"
        ${CODEC_PY} -m omnivoice.scripts.make_utt2lang \
            --data_dir ${SRC_DATA} --out_dir ${DATA_DIR} \
            --corpus_lang LibriTTS=English
    fi
fi

# Stage 1: IN-HC tokens (all 12 codebooks), PROCS_PER_GPU ranks per GPU.
# Finished ranks are skipped on re-launch; keep --shuffle_seed, the GPU count
# and PROCS_PER_GPU fixed across re-launches so the rank split stays the same.
if [ $stage -le 1 ] && [ $stop_stage -ge 1 ]; then
    echo "Stage 1: extracting IN-HC tokens into ${TOKEN_DIR}"
    mkdir -p ${TOKEN_DIR}/logs
    WORLD=$(( ${#GPUS[@]} * PROCS_PER_GPU ))
    for (( r = 0; r < WORLD; r++ )); do
        CUDA_VISIBLE_DEVICES=${GPUS[$(( r % ${#GPUS[@]} ))]} ${CODEC_PY} \
            omnivoice/scripts/extract_hybridcodec_tokens.py \
            --data_dir ${DATA_DIR} --out_dir ${TOKEN_DIR} \
            --codec ${CODEC} \
            --text_case keep --shuffle_seed 0 ${MAX_UTTS} \
            --rank $r --world_size ${WORLD} --num_workers ${EXTRACT_WORKERS} \
            > ${TOKEN_DIR}/logs/rank$r.log 2>&1 &
    done
    wait
    ${CODEC_PY} omnivoice/scripts/extract_hybridcodec_tokens.py \
        --out_dir ${TOKEN_DIR} --merge
fi

# Stage 2: sanity check -- language mix of the extracted shards
if [ $stage -le 2 ] && [ $stop_stage -ge 2 ]; then
    echo "Stage 2: language mix of ${TOKEN_DIR}"
    cat ${TOKEN_DIR}/txts/*.jsonl | ${CODEC_PY} -c '
import collections, json, sys
h = collections.Counter()
for line in sys.stdin:
    d = json.loads(line); h[d["language_id"]] += d["audio_duration"] / 3600
tot = sum(h.values())
for k, v in h.most_common(): print(f"{k:<5} {v:8.1f} h {100*v/tot:5.1f}%")
print(f"total {tot:8.1f} h")'
fi

# Stage 3: train. Qwen/Qwen3-0.6B is downloaded on first use (set
# HF_HUB_OFFLINE=1 on machines without internet once it is cached).
if [ $stage -le 3 ] && [ $stop_stage -ge 3 ]; then
    echo "Stage 3: training -> ${OUTPUT_DIR}"
    if [ -z "${DATA_CONFIG}" ]; then
        # same as examples/config/data_config_multilingual_tts_5k_hybridcodec.json
        DATA_CONFIG=${TOKEN_DIR}/data_config.json
        printf '{"train": [{"language_id": "multi", "manifest_path": ["%s"]}]}\n' \
            "$(realpath ${TOKEN_DIR})/data.lst" > ${DATA_CONFIG}
    fi
    # explicit launch settings, independent of any local accelerate config
    if [ ${NUM_GPUS} -gt 1 ]; then
        ${ACCELERATE} launch --multi_gpu --num_machines 1 --num_processes ${NUM_GPUS} \
            --gpu_ids "${GPU_IDS}" --main_process_port ${MAIN_PORT:-29500} --dynamo_backend no \
            -m omnivoice.cli.train \
            --train_config ${TRAIN_CONFIG} --data_config ${DATA_CONFIG} --output_dir ${OUTPUT_DIR}
    else
        CUDA_VISIBLE_DEVICES=${GPU_IDS} ${TRAIN_PY} -m omnivoice.cli.train \
            --train_config ${TRAIN_CONFIG} --data_config ${DATA_CONFIG} --output_dir ${OUTPUT_DIR}
    fi
fi
