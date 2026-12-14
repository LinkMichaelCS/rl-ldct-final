# Sequential Filter-Selection RL for Low-Dose CT Denoising

Reinforcement learning pipeline for interpretable sequential classical filtering of low-dose CT (LDCT) slices, evaluated on the exact `train_30 / val_35 / test_35` patient cohorts and `[-1000, 1000]` HU $\rightarrow [0, 255]$ metric protocol shared with the supervised **U-Net** and **CoreDiff** baselines.

## Directory Layout

- `fair_comparison_patients.json` — Held-out patient split (`train_30`: 30 patients / 7,690 slices; `val_35`: 35 patients / 8,927 slices; `test_35`: 35 patients / 8,655 slices).
- `data_loader.py` — Patient-level slice loader with `[-1024, 3072]` HU normalization and 2.5D `[z-1, z, z+1]` adjacent-slice context loading.
- `filters.py` — Vectorized `float32` PyTorch GPU filter bank (`STOP`, Gaussian, Median, Bilateral, Non-Local Means, Unsharp Mask, plus 2.5D Bilateral, `NLM_2p5D`, and `v2` `NLM_2p5D_Strong`).
- `metrics.py` — Harmonized `[-1000, 1000]` HU $\rightarrow [0, 255]$ PSNR, SSIM, and RMSE metrics (wrapping `CoreDiff/utils/measure.py`), Sobel gradient edge-loss, edge-retention ratio, and structure-masked batched patch metrics.
- `env.py` — `LDCTDenoiseEnv(gymnasium.Env)` supporting `raw` vs. `engineered` observations, `basic` vs. `edge_aware` rewards, and learned `STOP` termination (`max_steps = 20` safety truncation).
- `env_spatial.py` — `LDCTSpatialDenoiseEnv(gymnasium.Env)` implementing a `GxG` (`4x4`, `8x8`, `16x16`) patch-wise 2.5D MDP with `16 px` cosine feathered blending, per-patch reward/action masking, optional structure-masked training edge loss (`--edge_struct_thresh`), and progressive clean `z±1` context (`--clean_2p5d_context`).
- `agents/` — Standalone PyTorch `CTPolicyBackbone`, `QNetwork` (standard & Dueling), `ActorCriticNetwork`, `SpatialActorCriticNetwork`, `dqn.py`, `ppo.py`, and `spatial_ppo.py` (per-patch GAE).
- `train.py` / `train_spatial.py` — Training CLIs with periodic validation checkpointing.
- `evaluate.py` / `evaluate_spatial.py` — Full `test_35` slice-level and per-scan (`n=35`) evaluators with paired t-tests and Wilcoxon signed-rank tests.
- `analyze_and_plot.py` / `analyze_spatial.py` — Generates `results/master_comparison_table.csv`, `results/statistical_tests.json`, and figures (`fig1`–`fig7`, including `U-Net` + `CoreDiff` zoomed comparisons).
- `run_experiment.sbatch` / `submit_experiments.sh` / `run_spatial.sbatch` / `submit_spatial.sh` / `submit_spatial_v2.sh` — SLURM submission scripts writing logs under labeled `logs/<run_type>/` folders.
- `logs/`, `runs/`, `results/` — Tracked SLURM logs, run configs/learning curves/summaries (`*.pt`, `*.npz`, and large per-slice `slice_results.csv` files are excluded via `.gitignore`), comparison tables, and figures.

## Reproducing Results

> **External Requirements**: Re-running training or evaluation assumes the parent research tree layout (`../../LDCT_reconstruction_data`, `../CoreDiff/utils/measure.py`, and optionally `../U-Net/checkpoints/unet_epoch50.pth`). All trained configs, `train_log.csv`/`val_log.csv`, `test_35` summaries, statistical tests, and generated plots are already included here.

```bash
# Verify filter parity and GPU timings
python verify_phase1_filters.py

# Submit baseline, engineered DQN/PPO, and ablation runs to SLURM
./submit_experiments.sh

# Submit 4x4, 8x8, and 16x16 spatial 2.5D PPO runs (v1 and improved v2)
./submit_spatial.sh
./submit_spatial_v2.sh

# Regenerate comparison tables, paired statistical tests, and figures in results/
python analyze_spatial.py --spatial_run spatial_16x16_ppo_2p5d_v2 --out_dir results
```
