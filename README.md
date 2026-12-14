# Sequential Filter-Selection RL for Low-Dose CT Denoising

Reinforcement learning pipeline for interpretable sequential classical filtering of low-dose CT (LDCT) slices, evaluated on the exact `train_30 / val_35 / test_35` patient cohorts and `[-1000, 1000]` HU $\rightarrow [0, 255]$ metric protocol shared with the supervised **U-Net** and **CoreDiff** baselines.

## Repository Layout

```text
ReinforcementLearning/
├── fair_comparison_patients.json   # Held-out patient split (train_30 / val_35 / test_35)
├── src/                            # Core environments, GPU filters, metrics, and RL agents
│   ├── data_loader.py              # Patient loader, [-1024, 3072] HU window, 2.5D [z-1, z, z+1] context
│   ├── filters.py                  # Vectorized float32 GPU filter bank (2D + 2.5D Bilateral & NLM v1/v2)
│   ├── metrics.py                  # Harmonized PSNR/SSIM/RMSE, Sobel edge-loss, masked patch metrics
│   ├── env.py                      # Global MDP (raw & engineered states, basic & edge_aware rewards)
│   ├── env_spatial.py              # GxG (4x4, 8x8, 16x16) 2.5D MDP with cosine feathering & v2 masking
│   └── agents/                     # CTPolicyBackbone, QNetwork, ActorCriticNetwork, SpatialActorCriticNetwork, trainers
├── scripts/                        # Runnable CLI & SLURM launch scripts
│   ├── verify_phase1_filters.py    # GPU filter parity & latency checks
│   ├── train.py / evaluate.py      # Global DQN / Double-Dueling DQN / PPO train & test_35 evaluation
│   ├── train_spatial.py / evaluate_spatial.py
│   ├── analyze_and_plot.py / analyze_spatial.py
│   └── slurm/                      # .sbatch and submit_*.sh cluster launchers
├── logs/                           # Labeled SLURM training/eval logs per run
├── runs/                           # Run configs, learning curves, and test_35 summary JSON/CSV
└── results/                        # Master table, paired statistical tests, and fig1–fig7 PNGs
```

*(Note: model checkpoints `*.pt`, trajectory caches `*.npz`, and large per-slice `slice_results.csv` files are excluded via `.gitignore`.)*

## Reproducing Results

> **External Requirements**: Re-running training or evaluation expects the parent research tree (`../../LDCT_reconstruction_data`, `../CoreDiff/utils/measure.py`, and optionally `../U-Net/checkpoints/unet_epoch50.pth`). All trained configs, learning curves, `test_35` summaries, statistical tests, and figures are included directly in this repository.

Run all commands from the repository root (`ReinforcementLearning/`):

```bash
# Verify filter parity and GPU timings
python scripts/verify_phase1_filters.py

# Submit baseline, engineered DQN/PPO, and ablation runs to SLURM
bash scripts/slurm/submit_experiments.sh

# Submit 4x4, 8x8, and 16x16 spatial 2.5D PPO runs (v1 and improved v2)
bash scripts/slurm/submit_spatial.sh
bash scripts/slurm/submit_spatial_v2.sh

# Regenerate comparison tables, paired statistical tests, and figures (fig1-fig7) in results/
python scripts/analyze_spatial.py --spatial_run spatial_16x16_ppo_2p5d_v2 --out_dir results
```
