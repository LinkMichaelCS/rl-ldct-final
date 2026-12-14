#!/bin/bash
set -euo pipefail

cd /home/ad.msoe.edu/linkm/UGR/paper_implementations/ReinforcementLearning
mkdir -p logs/base_dqn logs/eng_dqn logs/eng_ppo logs/eng_ppo_w75 logs/no_edge logs/fixed4 runs

echo "Submitting RL training + test_35 evaluation jobs to SLURM..."

sbatch --job-name=rl_base_dqn -o logs/base_dqn/%x_%j.out -e logs/base_dqn/%x_%j.err --export=ALL,EXP_NAME=baseline_dqn scripts/slurm/run_experiment.sbatch \
  --algo dqn --state_mode raw --reward_mode basic --max_steps 20 --total_steps 80000 --eval_freq 5000

sbatch --job-name=rl_eng_dqn -o logs/eng_dqn/%x_%j.out -e logs/eng_dqn/%x_%j.err --export=ALL,EXP_NAME=engineered_dqn scripts/slurm/run_experiment.sbatch \
  --algo dqn --state_mode engineered --reward_mode edge_aware --double_dqn --dueling --max_steps 20 --total_steps 80000 --eval_freq 5000

sbatch --job-name=rl_eng_ppo -o logs/eng_ppo/%x_%j.out -e logs/eng_ppo/%x_%j.err --export=ALL,EXP_NAME=engineered_ppo scripts/slurm/run_experiment.sbatch \
  --algo ppo --state_mode engineered --reward_mode edge_aware --max_steps 20 --total_steps 81920 --rollout_steps 1024 --eval_freq 5000

sbatch --job-name=rl_ppo_w75 -o logs/eng_ppo_w75/%x_%j.out -e logs/eng_ppo_w75/%x_%j.err --export=ALL,EXP_NAME=engineered_ppo_balanced scripts/slurm/run_experiment.sbatch \
  --algo ppo --state_mode engineered --reward_mode edge_aware --w_edge 75.0 --ent_coef 0.025 --max_steps 20 --total_steps 81920 --rollout_steps 1024 --eval_freq 5000

sbatch --job-name=rl_no_edge -o logs/no_edge/%x_%j.out -e logs/no_edge/%x_%j.err --export=ALL,EXP_NAME=ablation_no_edge_ppo scripts/slurm/run_experiment.sbatch \
  --algo ppo --state_mode engineered --reward_mode basic --max_steps 20 --total_steps 81920 --rollout_steps 1024 --eval_freq 5000

sbatch --job-name=rl_fixed4 -o logs/fixed4/%x_%j.out -e logs/fixed4/%x_%j.err --export=ALL,EXP_NAME=ablation_fixed4_ppo scripts/slurm/run_experiment.sbatch \
  --algo ppo --state_mode engineered --reward_mode edge_aware --max_steps 4 --total_steps 81920 --rollout_steps 1024 --eval_freq 5000

squeue -u "$USER"
