#!/bin/bash
# Arm -> config -> checkpoint map, sourced by run_train.sh and run_eval.sh.
#   train     train IN-HC from scratch (hybridcodec/conf/inhc_train.yaml)
#   finetune  fine-tune the released checkpoint (hybridcodec/conf/inhc_finetune.yaml)
#   released  evaluation only: the released checkpoint in ../checkpoints/IN-HC

# Where train.py writes checkpoints (machine.log_dir).
CKPT_ROOT=${CKPT_ROOT:-${LOG_DIR:-output_checkpoints}}
# The released checkpoint (a directory with config.yaml and model.safetensors).
INHC_CKPT=${INHC_CKPT:-../checkpoints/IN-HC}

# arm -> model config under hybridcodec/conf/model/
declare -A CONFIG=(
  [train]=hybridcodec_25hz_16384_1024_12vq_SED_AED.yaml
  [finetune]=hybridcodec_25hz_16384_1024_12vq_SED_AED.yaml
  [released]=hybridcodec_25hz_16384_1024_12vq_SED_AED.yaml
)

# arm -> training config under hybridcodec/conf/ (train.py --config-name)
declare -A TRAINCFG=(
  [train]=inhc_train
  [finetune]=inhc_finetune
)

# arm -> experiment directory under $CKPT_ROOT (exp_name; EXP_NAME overrides)
declare -A EXPDIR=(
  [train]=${EXP_NAME:-inhc_train}
  [finetune]=${EXP_NAME:-inhc_finetune}
)

# arm -> data config whose long recordings run_train.sh copies to node-local
# disk when LOCAL_AUDIO_MIRROR is set (see stage_local_audio.py).
declare -A STAGE_DATA=(
  [train]=segments
  [finetune]=segments
)

# Checkpoint directory (holding model.safetensors) for an arm, or empty if the
# arm has none. $STEP pins a training step; otherwise the newest is taken.
pick_ckpt() {
  if [[ "$1" == released ]]; then
    [[ -f "$INHC_CKPT/model.safetensors" ]] && echo "$INHC_CKPT"
    return 0
  fi
  local pat="epoch-*"
  [[ -n "${STEP:-}" ]] && pat="epoch-*step-$(printf '%07d' "$STEP")*"
  ls -d "$CKPT_ROOT/${EXPDIR[$1]}/checkpoint/"$pat 2>/dev/null | sort -t_ -k2 | tail -1 || true
  return 0
}
