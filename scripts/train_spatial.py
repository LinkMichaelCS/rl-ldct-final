"""Training CLI for 4x4 spatially adaptive 2.5D PPO denoising."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

import _paths  # noqa: F401
from agents.spatial_ppo import SpatialPPOConfig, train_spatial_ppo
from data_loader import LDCTSliceStore
from env import RewardConfig
from env_spatial import LDCTSpatialDenoiseEnv
from filters import get_context_action_specs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 4x4 Spatial 2.5D PPO for LDCT denoising")
    parser.add_argument("--exp_name", type=str, default="spatial_4x4_ppo_2p5d")
    parser.add_argument("--grid_size", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=12)
    parser.add_argument("--overlap", type=int, default=16)
    parser.add_argument("--total_steps", type=int, default=102400)
    parser.add_argument("--rollout_steps", type=int, default=1024)
    parser.add_argument("--eval_freq_updates", type=int, default=10)
    parser.add_argument("--val_slices_per_patient", type=int, default=6)
    parser.add_argument("--no_preload", action="store_true")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--ent_coef", type=float, default=0.025)
    parser.add_argument("--ent_coef_end", type=float, default=0.008)

    # Match balanced reward weights from engineered_ppo_balanced
    parser.add_argument("--w_psnr", type=float, default=0.25)
    parser.add_argument("--w_ssim", type=float, default=10.0)
    parser.add_argument("--w_edge", type=float, default=75.0)
    parser.add_argument("--step_cost", type=float, default=0.05)
    parser.add_argument("--stop_bonus_psnr", type=float, default=0.05)
    parser.add_argument("--stop_bonus_ssim", type=float, default=1.5)
    parser.add_argument("--stop_clean_bonus", type=float, default=0.10)
    parser.add_argument("--action_set", type=str, default="v1", choices=["v1", "v2"])
    parser.add_argument("--edge_struct_thresh", type=float, default=0.0)
    parser.add_argument("--clean_2p5d_context", action="store_true")

    parser.add_argument("--output_root", type=str, default="runs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Training {args.exp_name} (Spatial {args.grid_size}x{args.grid_size} 2.5D PPO) on {device} ===", flush=True)

    preload_ctx = not args.no_preload
    train_store = LDCTSliceStore(split_key="train_30", preload_context=preload_ctx)
    val_store = LDCTSliceStore(
        split_key="val_35",
        preload_context=True,
        max_slices_per_patient=args.val_slices_per_patient,
    )
    print(f"Train store: {train_store.summary()} | preload_context={preload_ctx} ({time.perf_counter()-t0:.1f}s)", flush=True)
    print(f"Val store:   {val_store.summary()}", flush=True)

    reward_cfg = RewardConfig(
        w_psnr=args.w_psnr,
        w_ssim=args.w_ssim,
        w_edge=args.w_edge,
        step_cost=args.step_cost,
        stop_bonus_psnr=args.stop_bonus_psnr,
        stop_bonus_ssim=args.stop_bonus_ssim,
        stop_clean_bonus=args.stop_clean_bonus,
    )

    action_specs = get_context_action_specs(args.action_set)
    train_env = LDCTSpatialDenoiseEnv(
        train_store,
        grid_size=args.grid_size,
        max_steps=args.max_steps,
        overlap=args.overlap,
        device=device,
        action_specs=action_specs,
        reward_config=reward_cfg,
        deterministic_cycle=False,
        edge_struct_thresh=args.edge_struct_thresh,
        clean_2p5d_context=args.clean_2p5d_context,
    )
    val_env = LDCTSpatialDenoiseEnv(
        val_store,
        grid_size=args.grid_size,
        max_steps=args.max_steps,
        overlap=args.overlap,
        device=device,
        action_specs=action_specs,
        reward_config=reward_cfg,
        deterministic_cycle=True,
        edge_struct_thresh=args.edge_struct_thresh,
        clean_2p5d_context=args.clean_2p5d_context,
    )

    cfg = SpatialPPOConfig(
        total_steps=args.total_steps,
        rollout_steps=args.rollout_steps,
        lr=args.lr,
        ent_coef=args.ent_coef,
        ent_coef_end=args.ent_coef_end,
        eval_freq_updates=args.eval_freq_updates,
        eval_episodes=len(val_store),
        seed=args.seed,
    )
    best_ckpt = train_spatial_ppo(train_env, val_env, Path(args.output_root) / args.exp_name, cfg, device)
    print(f"Finished {args.exp_name} in {(time.perf_counter()-t0)/60.0:.2f} min. Best ckpt: {best_ckpt}", flush=True)


if __name__ == "__main__":
    main()
