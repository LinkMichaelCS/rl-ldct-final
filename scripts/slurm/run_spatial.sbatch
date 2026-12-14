#!/bin/bash
#SBATCH --partition=batch,dgx
#SBATCH --account=undergrad_research
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --job-name=rl_spatial
#SBATCH --output=/home/ad.msoe.edu/linkm/UGR/paper_implementations/ReinforcementLearning/logs/%x_%j.out
#SBATCH --error=/home/ad.msoe.edu/linkm/UGR/paper_implementations/ReinforcementLearning/logs/%x_%j.err

set -euo pipefail

cd /home/ad.msoe.edu/linkm/UGR/paper_implementations/ReinforcementLearning

GRID_SIZE="${GRID_SIZE:-4}"
EXP_NAME="${EXP_NAME:-spatial_${GRID_SIZE}x${GRID_SIZE}_ppo_2p5d}"
TOTAL_STEPS="${TOTAL_STEPS:-102400}"
ACTION_SET="${ACTION_SET:-v1}"
EDGE_STRUCT_THRESH="${EDGE_STRUCT_THRESH:-0.0}"
CLEAN_2P5D="${CLEAN_2P5D:-0}"

mkdir -p runs

PYTHON=/home/ad.msoe.edu/linkm/.conda/envs/py_gym/bin/python

echo "=== Job ${SLURM_JOB_NAME} (${SLURM_JOB_ID}) [grid=${GRID_SIZE}x${GRID_SIZE}, action_set=${ACTION_SET}, struct_thresh=${EDGE_STRUCT_THRESH}, clean_2p5d=${CLEAN_2P5D}] on $(hostname) ==="
nvidia-smi

EXTRA_FLAGS=()
if [[ "${CLEAN_2P5D}" == "1" || "${CLEAN_2P5D}" == "true" ]]; then
  EXTRA_FLAGS+=(--clean_2p5d_context)
fi

$PYTHON -u scripts/train_spatial.py \
  --exp_name "${EXP_NAME}" \
  --grid_size "${GRID_SIZE}" \
  --total_steps "${TOTAL_STEPS}" \
  --rollout_steps 1024 \
  --max_steps 12 \
  --eval_freq_updates 10 \
  --action_set "${ACTION_SET}" \
  --edge_struct_thresh "${EDGE_STRUCT_THRESH}" \
  "${EXTRA_FLAGS[@]}"

$PYTHON -u scripts/evaluate_spatial.py \
  --run_dir "runs/${EXP_NAME}" \
  --checkpoint best_model.pt \
  --split_key test_35 \
  --preload_context

echo "=== Completed ${EXP_NAME} ==="
