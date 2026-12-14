#!/bin/bash
set -euo pipefail

cd /home/ad.msoe.edu/linkm/UGR/paper_implementations/ReinforcementLearning
mkdir -p logs/spatial_8x8 logs/spatial_16x16 runs

echo "Submitting 8x8 and 16x16 spatial 2.5D PPO training + test_35 evaluation jobs to SLURM..."

sbatch --job-name=rl_spatial_8x8 \
  -o logs/spatial_8x8/%x_%j.out \
  -e logs/spatial_8x8/%x_%j.err \
  --export=ALL,GRID_SIZE=8,EXP_NAME=spatial_8x8_ppo_2p5d,TOTAL_STEPS=102400 \
  scripts/slurm/run_spatial.sbatch

sbatch --job-name=rl_spatial_16x16 \
  -o logs/spatial_16x16/%x_%j.out \
  -e logs/spatial_16x16/%x_%j.err \
  --export=ALL,GRID_SIZE=16,EXP_NAME=spatial_16x16_ppo_2p5d,TOTAL_STEPS=102400 \
  scripts/slurm/run_spatial.sbatch

squeue -u "$USER"
