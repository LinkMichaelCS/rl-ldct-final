"""Unified training CLI for Baseline DQN, Engineered Double-Dueling DQN, PPO, and ablations."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

import _paths  # noqa: F401
from agents.dqn import DQNConfig, train_dqn
from agents.ppo import PPOConfig, train_ppo
from data_loader import LDCTSliceStore
from env import LDCTDenoiseEnv, RewardConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RL filter-selection agents for LDCT denoising")
    parser.add_argument("--exp_name", type=str, required=True)
    parser.add_argument("--algo", choices=["dqn", "ppo"], required=True)
    parser.add_argument("--state_mode", choices=["raw", "engineered"], default="engineered")
    parser.add_argument("--reward_mode", choices=["basic", "edge_aware"], default="edge_aware")
    parser.add_argument("--max_steps", type=int, default=20)
    parser.add_argument("--total_steps", type=int, default=80000)
    parser.add_argument("--eval_freq", type=int, default=5000)
    parser.add_argument("--val_slices_per_patient", type=int, default=6)
    parser.add_argument("--train_slices_per_patient", type=int, default=0, help="0 means all slices")
    parser.add_argument("--no_preload", action="store_true")
    parser.add_argument("--seed", type=int, default=42)

    # DQN flags
    parser.add_argument("--double_dqn", action="store_true")
    parser.add_argument("--dueling", action="store_true")
    parser.add_argument("--buffer_size", type=int, default=40000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--eps_decay_frac", type=float, default=0.5)

    # PPO flags
    parser.add_argument("--rollout_steps", type=int, default=1024)
    parser.add_argument("--ent_coef", type=float, default=0.015)

    # Reward flags
    parser.add_argument("--w_psnr", type=float, default=0.25)
    parser.add_argument("--w_ssim", type=float, default=10.0)
    parser.add_argument("--w_edge", type=float, default=250.0)
    parser.add_argument("--step_cost", type=float, default=0.05)
    parser.add_argument("--stop_bonus_psnr", type=float, default=0.05)
    parser.add_argument("--stop_bonus_ssim", type=float, default=1.5)
    parser.add_argument("--stop_clean_bonus", type=float, default=0.10)

    parser.add_argument("--output_root", type=str, default="runs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Training {args.exp_name} ({args.algo}) on {device} ===", flush=True)

    preload = not args.no_preload
    train_store = LDCTSliceStore(
        split_key="train_30",
        preload=preload,
        max_slices_per_patient=args.train_slices_per_patient,
    )
    val_store = LDCTSliceStore(
        split_key="val_35",
        preload=True,
        max_slices_per_patient=args.val_slices_per_patient,
    )
    print(f"Train store: {train_store.summary()} | preload={preload} ({time.perf_counter()-t0:.1f}s)", flush=True)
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

    train_env = LDCTDenoiseEnv(
        train_store,
        state_mode=args.state_mode,
        reward_mode=args.reward_mode,
        max_steps=args.max_steps,
        device=device,
        reward_config=reward_cfg,
        deterministic_cycle=False,
    )
    val_env = LDCTDenoiseEnv(
        val_store,
        state_mode=args.state_mode,
        reward_mode=args.reward_mode,
        max_steps=args.max_steps,
        device=device,
        reward_config=reward_cfg,
        deterministic_cycle=True,
    )

    out_dir = Path(args.output_root) / args.exp_name
    eval_episodes = len(val_store)

    if args.algo == "dqn":
        cfg = DQNConfig(
            total_steps=args.total_steps,
            buffer_size=args.buffer_size,
            batch_size=args.batch_size,
            lr=args.lr if args.lr is not None else 1e-4,
            eps_decay_frac=args.eps_decay_frac,
            double_dqn=args.double_dqn,
            dueling=args.dueling,
            eval_freq=args.eval_freq,
            eval_episodes=eval_episodes,
            seed=args.seed,
        )
        best_ckpt = train_dqn(train_env, val_env, out_dir, cfg, device)
    else:
        eval_freq_updates = max(1, round(args.eval_freq / args.rollout_steps))
        cfg = PPOConfig(
            total_steps=args.total_steps,
            rollout_steps=args.rollout_steps,
            lr=args.lr if args.lr is not None else 2.5e-4,
            ent_coef=args.ent_coef,
            eval_freq_updates=eval_freq_updates,
            eval_episodes=eval_episodes,
            seed=args.seed,
        )
        best_ckpt = train_ppo(train_env, val_env, out_dir, cfg, device)

    print(f"Finished {args.exp_name} in {(time.perf_counter()-t0)/60.0:.2f} min. Best ckpt: {best_ckpt}", flush=True)


if __name__ == "__main__":
    main()
