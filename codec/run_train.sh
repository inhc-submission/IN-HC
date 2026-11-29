#!/bin/bash
# Train or fine-tune the IN-HC codec.
#
#   DATA_DIR=<kaldi dir> D2VAQC_PATH=<teacher> GPUS=0,1,2 bash run_train.sh train      # from scratch
#   DATA_DIR=<kaldi dir> D2VAQC_PATH=<teacher> GPUS=0 bash run_train.sh finetune       # from ../checkpoints/IN-HC
#
# The arm -> config map is in arms.sh. Settings come from environment variables
# read by the configs: DATA_DIR (data), D2VAQC_PATH (teacher), LOG_DIR (outputs,
# default ./output_checkpoints), EXP_NAME, BATCH_SIZE, MAX_STEPS, and INHC_CKPT
# (weights to fine-tune). Extra arguments are passed to hydra, e.g.
# `trainer.args.resume=true` to resume from the newest checkpoint.
set -euo pipefail
cd "$(dirname "$0")"
source ./arms.sh

ARM=${1:?usage: bash run_train.sh <train|finetune> [hydra overrides]}
shift
[[ -n "${TRAINCFG[$ARM]:-}" ]] || { echo "unknown arm: $ARM (have: ${!TRAINCFG[*]})" >&2; exit 1; }

# accelerate from the active environment, unless ACCEL points elsewhere.
ACCEL=${ACCEL:-$(command -v accelerate || true)}
[[ -n "$ACCEL" && -x "$ACCEL" ]] || { echo "accelerate not found; activate the codec environment or set ACCEL=<env>/bin/accelerate" >&2; exit 1; }

GPUS=${GPUS:-0}
NPROC=$(awk -F, '{print NF}' <<< "$GPUS")
PORT=${PORT:-$(( 29500 + RANDOM % 1000 ))}
PY=${PY:-$(dirname "$ACCEL")/python}

export HYDRA_FULL_ERROR=${HYDRA_FULL_ERROR:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# wandb logs offline by default (no login or network needed); upload later with
# `wandb sync wandb/offline-run-*`. Set WANDB_MODE=online to log live. To
# continue a run's curves after resuming, pass its id:
#   WANDB_RUN_ID=<id> WANDB_RESUME=allow bash run_train.sh train trainer.args.resume=true
export WANDB_MODE=${WANDB_MODE:-offline}

# Optional: copy long recordings to node-local disk first (resumable; see
# stage_local_audio.py). Only when LOCAL_AUDIO_MIRROR names a directory.
if [[ -n "${STAGE_DATA[$ARM]:-}" && -n "${LOCAL_AUDIO_MIRROR:-}" && "${LOCAL_AUDIO_MIRROR}" != none ]]; then
  echo ">>> STAGE $ARM -> $LOCAL_AUDIO_MIRROR"
  set +e
  "$PY" stage_local_audio.py --data-config "hybridcodec/conf/data/${STAGE_DATA[$ARM]}.yaml" --mirror "$LOCAL_AUDIO_MIRROR"
  rc=$?
  set -e
  if [[ $rc -eq 3 ]]; then
    echo ">>> WARNING: some recordings failed to stage; they will be read from their source paths" >&2
  elif [[ $rc -ne 0 ]]; then
    echo ">>> staging failed (exit $rc); not launching. Unset LOCAL_AUDIO_MIRROR to read audio in place." >&2
    exit $rc
  fi
fi

echo ">>> TRAIN $ARM  <-  ${TRAINCFG[$ARM]}  on GPUs $GPUS"
# Launch settings are given explicitly, so a local accelerate config file does
# not change them.
if [[ $NPROC -gt 1 ]]; then
  "$ACCEL" launch --multi_gpu --num_machines 1 --num_processes "$NPROC" --gpu_ids "$GPUS" \
    --main_process_port "$PORT" --mixed_precision no --dynamo_backend no \
    train.py --config-name="${TRAINCFG[$ARM]}" "$@"
else
  CUDA_VISIBLE_DEVICES="$GPUS" "$PY" train.py --config-name="${TRAINCFG[$ARM]}" "$@"
fi
