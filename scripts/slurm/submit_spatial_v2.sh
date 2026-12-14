#!/bin/bash
set -euo pipefail

cd /home/ad.msoe.edu/linkm/UGR/paper_implementations/ReinforcementLearning
mkdir -p logs/spatial_4x4_v2 logs/spatial_8x8_v2 logs/spatial_16x16_v2 runs

echo "Submitting 4x4, 8x8, and 16x16 v2 (structure-masked edge + clean 2.5D context + NLM_2p5D_Strong) runs to SLURM..."

for G in 4 8 16; do
  LOGDIR="logs/spatial_${G}x${G}_v2"
  sbatch --job-name="rl_sp${G}_v2" \
    -o "${LOGDIR}/%x_%j.out" \
    -e "${LOGDIR}/%x_%j.err" \
    --export=ALL,GRID_SIZE="${G}",EXP_NAME="spatial_${G}x${G}_ppo_2p5d_v2",TOTAL_STEPS=102400,ACTION_SET=v2,EDGE_STRUCT_THRESH=0.045,CLEAN_2P5D=1 \
    scripts/slurm/run_spatial.sbatch
done

squeue -u "$USER"
