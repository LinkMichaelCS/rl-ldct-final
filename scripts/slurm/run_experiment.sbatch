#!/bin/bash
#SBATCH --partition=teaching
#SBATCH --account=undergrad_research
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/home/ad.msoe.edu/linkm/UGR/paper_implementations/ReinforcementLearning/logs/%x_%j.out
#SBATCH --error=/home/ad.msoe.edu/linkm/UGR/paper_implementations/ReinforcementLearning/logs/%x_%j.err

set -euo pipefail

cd /home/ad.msoe.edu/linkm/UGR/paper_implementations/ReinforcementLearning
mkdir -p logs runs

PYTHON=/home/ad.msoe.edu/linkm/.conda/envs/py_gym/bin/python

echo "=== Job ${SLURM_JOB_NAME} (${SLURM_JOB_ID}) on $(hostname) ==="
nvidia-smi

$PYTHON -u scripts/train.py --exp_name "${EXP_NAME}" "$@"
$PYTHON -u scripts/evaluate.py --run_dir "runs/${EXP_NAME}" --checkpoint best_model.pt --split_key test_35 --preload
echo "=== Completed ${EXP_NAME} ==="
