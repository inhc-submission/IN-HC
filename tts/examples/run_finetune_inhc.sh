#!/bin/bash

# Fine-tune IN-HC-OmniVoice on your own data (e.g. a new speaker or language).
#
#   TRAIN_JSONL=data/my_train.jsonl DEV_JSONL=data/my_dev.jsonl \
#       bash examples/run_finetune_inhc.sh
#
# Each JSONL line describes one utterance (language_id is optional but
# recommended; ids are listed in omnivoice/utils/lang_map.py):
#   {"id": "utt1", "audio_path": "/data/utt1.wav", "text": "...", "language_id": "hi"}
#
# Stage 0 encodes the audio with IN-HC into token shards; stage 1 fine-tunes,
# starting from inhc-submission/IN-HC-OmniVoice (init_from_checkpoint in the
# config). Every checkpoint is written with hybridcodec.json, so it loads
# directly with OmniVoice.from_pretrained(<checkpoint dir>).
# LORA=1 trains LoRA adapters instead of the full model; merge them afterwards:
#   omnivoice-merge-lora --base_model inhc-submission/IN-HC-OmniVoice \
#       --lora_adapter exp/omnivoice_finetune_inhc_lora/checkpoint-5000 --output_dir exp/merged

set -euo pipefail

stage=${stage:-0}
stop_stage=${stop_stage:-1}

# ====== Modify as needed ======
GPU_IDS=${GPU_IDS:-"0"}
NUM_GPUS=$(( $(tr -cd , <<< "$GPU_IDS" | wc -c) + 1 ))
TRAIN_JSONL=${TRAIN_JSONL:?set TRAIN_JSONL}
DEV_JSONL=${DEV_JSONL:-}                      # empty: no dev set
CODEC=${CODEC:-inhc-submission/IN-HC}           # IN-HC codec: Hugging Face id or local dir (e.g. ../checkpoints/IN-HC)
TOKEN_DIR=data/finetune_inhc/tokens
# Copy and edit a config to change the learning rate, steps, batch or the
# starting checkpoint (init_from_checkpoint), then pass it as TRAIN_CONFIG.
if [ -n "${LORA:-}" ]; then
    TRAIN_CONFIG=${TRAIN_CONFIG:-examples/config/train_config_finetune_inhc_lora.json}
    OUTPUT_DIR=${OUTPUT_DIR:-exp/omnivoice_finetune_inhc_lora}
else
    TRAIN_CONFIG=${TRAIN_CONFIG:-examples/config/train_config_finetune_inhc.json}
    OUTPUT_DIR=${OUTPUT_DIR:-exp/omnivoice_finetune_inhc}
fi
DATA_CONFIG=${DATA_CONFIG:-examples/config/data_config_finetune_inhc.json}
CODEC_PY=${CODEC_PY:-python}          # token extraction (needs codec/ installed)
TRAIN_PY=${TRAIN_PY:-python}          # training (needs tts/ installed)
ACCELERATE=${ACCELERATE:-accelerate}  # multi-GPU launcher
# =================================

TRAIN_JSONL=$(realpath "$TRAIN_JSONL")
[ -n "$DEV_JSONL" ] && DEV_JSONL=$(realpath "$DEV_JSONL")
# configs given relative to the caller's directory (defaults are relative to tts/)
[ -f "$TRAIN_CONFIG" ] && TRAIN_CONFIG=$(realpath "$TRAIN_CONFIG")
[ -f "$DATA_CONFIG" ] && DATA_CONFIG=$(realpath "$DATA_CONFIG")
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

# Stage 0: IN-HC tokens. --language_id is the fallback for lines without one.
if [ $stage -le 0 ] && [ $stop_stage -ge 0 ]; then
    for split in train dev; do
        jsonl=$([ $split = train ] && echo "$TRAIN_JSONL" || echo "$DEV_JSONL")
        [ -z "$jsonl" ] && continue
        echo "Stage 0: tokenizing ${split} from ${jsonl}"
        rm -rf ${TOKEN_DIR}/${split}
        CUDA_VISIBLE_DEVICES=${GPU_IDS%%,*} ${CODEC_PY} \
            omnivoice/scripts/extract_hybridcodec_tokens.py \
            --input_jsonl "$jsonl" --out_dir ${TOKEN_DIR}/${split} \
            --codec ${CODEC} --text_case keep --shuffle_seed 0 \
            --samples_per_shard ${SAMPLES_PER_SHARD:-200} \
            --language_id ${LANGUAGE_ID:-en}
        ${CODEC_PY} omnivoice/scripts/extract_hybridcodec_tokens.py \
            --out_dir ${TOKEN_DIR}/${split} --merge
    done
fi

# Stage 1: fine-tune
if [ $stage -le 1 ] && [ $stop_stage -ge 1 ]; then
    if [ -z "$DEV_JSONL" ]; then
        # no dev set: drop the "dev" entry from the data config
        DATA_CONFIG_RUN=${TOKEN_DIR}/data_config_train_only.json
        ${CODEC_PY} -c "import json,sys; c=json.load(open(sys.argv[1])); c.pop('dev',None); json.dump(c,open(sys.argv[2],'w'),indent=2)" \
            ${DATA_CONFIG} ${DATA_CONFIG_RUN}
    else
        DATA_CONFIG_RUN=${DATA_CONFIG}
    fi
    echo "Stage 1: fine-tuning -> ${OUTPUT_DIR}"
    # explicit launch settings, independent of any local accelerate config
    if [ ${NUM_GPUS} -gt 1 ]; then
        ${ACCELERATE} launch --multi_gpu --num_machines 1 --num_processes ${NUM_GPUS} \
            --gpu_ids "${GPU_IDS}" --main_process_port ${MAIN_PORT:-29500} --dynamo_backend no \
            -m omnivoice.cli.train \
            --train_config ${TRAIN_CONFIG} --data_config ${DATA_CONFIG_RUN} --output_dir ${OUTPUT_DIR}
    else
        CUDA_VISIBLE_DEVICES=${GPU_IDS} ${TRAIN_PY} -m omnivoice.cli.train \
            --train_config ${TRAIN_CONFIG} --data_config ${DATA_CONFIG_RUN} --output_dir ${OUTPUT_DIR}
    fi
fi
