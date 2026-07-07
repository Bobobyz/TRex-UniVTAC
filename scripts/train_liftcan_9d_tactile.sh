#!/usr/bin/env bash
# Local post-train launcher for UniVTAC LiftCan -> T-Rex JSON.
#
# This script intentionally lives beside the upstream train.sh instead of
# editing it. It assumes the conda env is /data/bobo/miniconda3/envs/trex and
# that the Qwen3-VL base model plus T-Rex midtrain checkpoint are already local.
#
# Usage:
#   bash scripts/train_liftcan_9d_tactile.sh
#
# Useful overrides:
#   CUDA_VISIBLE_DEVICES=0,1 NUM_PROCESSES=2 TRAIN_BSZ=1 bash scripts/train_liftcan_9d_tactile.sh
#   DRY_RUN=1 bash scripts/train_liftcan_9d_tactile.sh

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/data/bobo/T-Rex}"
CONDA_ENV="${CONDA_ENV:-/data/bobo/miniconda3/envs/trex}"

MODEL_PATH="${MODEL_PATH:-/data/bobo/Qwen3-VL-2B-Instruct}"
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-/data/bobo/T-Rex_midtrain_mecka23k_ucb100_vqvae_epoch6}"
DATA_JSON="${DATA_JSON:-/data/bobo/T-Rex/data/liftcan_trex_tactile/json/liftcan_30_trex_9d_tactile_train.json}"

OUTPUT_ROOT="${OUTPUT_ROOT:-/data/bobo/T-Rex/outputs}"
LOG_ROOT="${LOG_ROOT:-/data/bobo/T-Rex/logs}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-liftcan_9d_tactile}"
RUN_NAME="${RUN_NAME:-${EXPERIMENT_NAME}_$(date +%m%d_%H%M)}"

ACTION_DIM="${ACTION_DIM:-9}"
ACTION_CHUNK="${ACTION_CHUNK:-16}"
TRAIN_BSZ="${TRAIN_BSZ:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
N_EPOCHS="${N_EPOCHS:-20}"
SAVE_FREQ="${SAVE_FREQ:-5}"
LR="${LR:-5e-5}"
MAX_CKPTS="${MAX_CKPTS:-3}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-0}"
SKIP_SAVE="${SKIP_SAVE:-0}"

MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29501}"
NUM_MACHINES="${NUM_MACHINES:-1}"
MACHINE_RANK="${MACHINE_RANK:-0}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"

export PATH="${CONDA_ENV}/bin:${PATH}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export TMPDIR="${TMPDIR:-/data/bobo/tmp}"
export TEMP="${TEMP:-/data/bobo/tmp}"
export TMP="${TMP:-/data/bobo/tmp}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/data/bobo/.cache/pip}"
export HF_HOME="${HF_HOME:-/data/bobo/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-/data/bobo/.cache/torch}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/data/bobo/.cache/xdg}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

mkdir -p "${OUTPUT_ROOT}" "${LOG_ROOT}" "${TMPDIR}" "${HF_HOME}" "${TORCH_HOME}" "${XDG_CACHE_HOME}"

cd "${PROJECT_ROOT}/scripts"

for p in "${MODEL_PATH}/config.json" "${MODEL_PATH}/model.safetensors" \
         "${RESUME_CHECKPOINT}/model.pt" "${DATA_JSON}"; do
    if [[ ! -e "${p}" ]]; then
        echo "Missing required path: ${p}" >&2
        exit 1
    fi
done

cmd=(
    accelerate launch
    --config_file ../config/sft_qwen.yaml
    --num_processes "${NUM_PROCESSES}"
    --num_machines "${NUM_MACHINES}"
    --machine_rank "${MACHINE_RANK}"
    --main_process_ip "${MASTER_ADDR}"
    --main_process_port "${MASTER_PORT}"
    train_liftcan_9d_tactile.py
    --model_path "${MODEL_PATH}"
    --data_format json
    --data_path "${DATA_JSON}"
    --n_epochs "${N_EPOCHS}"
    --save_freq "${SAVE_FREQ}"
    --max_ckpts "${MAX_CKPTS}"
    --action_dim "${ACTION_DIM}"
    --action_chunk "${ACTION_CHUNK}"
    --train_bsz_per_gpu "${TRAIN_BSZ}"
    --learning_rate "${LR}"
    --min_lr_ratio 0
    --weight_decay 0
    --gradient_accumulation_steps "${GRAD_ACCUM}"
    --output_dir "${OUTPUT_ROOT}"
    --log_dir "${LOG_ROOT}"
    --experiment_name "${EXPERIMENT_NAME}"
    --run_name "${RUN_NAME}"
    --use_robot_state 0
    --use_tactile_vec 0
    --use_tactile_deform 1
    --train_deform_encoder 1
    --train_tactile_vqvae 0
    --use_tactile_vqvae 0
    --auto_resume_vqvae 0
    --tactile_intermediate_size 1536
    --training_stage 2
    --tactile_loss_weight 1.0
    --cascaded_total_steps 10
    --cascaded_split_step 6
    --cascaded_tactile_dropout 0.1
    --cascaded_loss_weight 1.0
    --resume_checkpoint "${RESUME_CHECKPOINT}"
    --resume_source midtrain
    --use_flare 0
    --image_size 384 288
    --val_ratio 0
    --val_freq 0
    --max_train_steps "${MAX_TRAIN_STEPS}"
    --skip_save "${SKIP_SAVE}"
)

echo "Project: ${PROJECT_ROOT}"
echo "Model: ${MODEL_PATH}"
echo "Resume: ${RESUME_CHECKPOINT}"
echo "Data: ${DATA_JSON}"
echo "Output: ${OUTPUT_ROOT}/${EXPERIMENT_NAME}/${RUN_NAME}"
echo "NUM_PROCESSES=${NUM_PROCESSES} TRAIN_BSZ=${TRAIN_BSZ} ACTION_DIM=${ACTION_DIM}"
if [[ -n "${WANDB_API_KEY:-}" ]]; then
    echo "W&B: WANDB_MODE=${WANDB_MODE:-unset}, WANDB_API_KEY=SET"
else
    echo "W&B: WANDB_MODE=${WANDB_MODE:-unset}, WANDB_API_KEY=NOT_SET"
fi
printf 'Command:'
printf ' %q' "${cmd[@]}"
printf '\n'

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY_RUN=1, not launching training."
    exit 0
fi

exec "${cmd[@]}"
