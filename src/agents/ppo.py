"""Standalone PyTorch PPO (Actor-Critic + GAE) trainer and evaluator."""

from __future__ import annotations

import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from agents.networks import ActorCriticNetwork
from env import LDCTDenoiseEnv


@dataclass
class PPOConfig:
    total_steps: int = 61440  # 60 updates x 1024 steps
    rollout_steps: int = 1024
    minibatch_size: int = 128
    update_epochs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.015
    vf_coef: float = 0.5
    lr: float = 2.5e-4
    anneal_lr: bool = True
    max_grad_norm: float = 0.5
    eval_freq_updates: int = 5
    eval_episodes: int = 140
    seed: int = 42


def obs_to_tensors(obs: Dict[str, np.ndarray], device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        "image": torch.from_numpy(obs["image"]).unsqueeze(0).to(device),
        "stats": torch.from_numpy(obs["stats"]).unsqueeze(0).to(device),
    }


@torch.no_grad()
def evaluate_ppo(
    ac_net: ActorCriticNetwork,
    eval_env: LDCTDenoiseEnv,
    device: torch.device,
    num_episodes: Optional[int] = None,
) -> Dict[str, float]:
    """Run deterministic greedy evaluation (argmax logits) across val/test slices."""
    ac_net.eval()
    eval_env._cycle_cursor = 0
    total_eps = num_episodes if num_episodes is not None else len(eval_env.slice_store)

    ep_rewards: List[float] = []
    ep_steps: List[int] = []
    init_psnr, final_psnr = [], []
    init_ssim, final_ssim = [], []
    init_rmse, final_rmse = [], []
    final_edge_ret = []
    stop_count = 0

    for ep in range(total_eps):
        obs, _ = eval_env.reset(options={"slice_idx": ep})
        done = False
        ep_rew = 0.0
        while not done:
            logits, _ = ac_net(obs_to_tensors(obs, device))
            action = int(torch.argmax(logits, dim=-1).item())
            obs, reward, terminated, truncated, info = eval_env.step(action)
            ep_rew += reward
            done = terminated or truncated

        ep_rewards.append(ep_rew)
        ep_steps.append(int(info["steps_taken"]))
        if info["stopped_by_agent"]:
            stop_count += 1
        im = info["initial_metrics"]
        fm = info["final_metrics"]
        init_psnr.append(im["psnr"])
        final_psnr.append(fm["psnr"])
        init_ssim.append(im["ssim"])
        final_ssim.append(fm["ssim"])
        init_rmse.append(im["rmse_hu"])
        final_rmse.append(fm["rmse_hu"])
        final_edge_ret.append(fm["edge_retention"])

    ac_net.train()
    return {
        "mean_reward": float(np.mean(ep_rewards)),
        "mean_steps": float(np.mean(ep_steps)),
        "stop_rate": float(stop_count / max(total_eps, 1)),
        "init_psnr": float(np.mean(init_psnr)),
        "final_psnr": float(np.mean(final_psnr)),
        "delta_psnr": float(np.mean(final_psnr) - np.mean(init_psnr)),
        "init_ssim": float(np.mean(init_ssim)),
        "final_ssim": float(np.mean(final_ssim)),
        "delta_ssim": float(np.mean(final_ssim) - np.mean(init_ssim)),
        "init_rmse_hu": float(np.mean(init_rmse)),
        "final_rmse_hu": float(np.mean(final_rmse)),
        "edge_retention": float(np.mean(final_edge_ret)),
    }


def train_ppo(
    train_env: LDCTDenoiseEnv,
    val_env: LDCTDenoiseEnv,
    output_dir: str | Path,
    config: PPOConfig,
    device: torch.device,
) -> Path:
    """Train PPO Actor-Critic and save best validation checkpoint + logs."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    img_shape = train_env.observation_space["image"].shape
    stats_dim = train_env.observation_space["stats"].shape[0]
    num_actions = train_env.action_space.n

    ac_net = ActorCriticNetwork(
        in_channels=img_shape[0],
        stats_dim=stats_dim,
        num_actions=num_actions,
    ).to(device)
    optimizer = optim.Adam(ac_net.parameters(), lr=config.lr, eps=1e-5)

    with open(out_path / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "algorithm": "ppo",
                "state_mode": train_env.state_mode,
                "reward_mode": train_env.reward_mode,
                "max_steps": train_env.max_steps,
                "reward_config": asdict(train_env.reward_config),
                "ppo_config": asdict(config),
                "action_names": train_env.get_action_names(),
            },
            f,
            indent=2,
        )

    train_csv = open(out_path / "train_log.csv", "w", newline="", encoding="utf-8")
    train_writer = csv.DictWriter(
        train_csv,
        fieldnames=[
            "step",
            "update",
            "episode",
            "lr",
            "mean_ep_reward",
            "mean_ep_steps",
            "stop_rate",
            "mean_delta_psnr",
            "mean_delta_ssim",
            "policy_loss",
            "value_loss",
            "entropy",
            "approx_kl",
        ],
    )
    train_writer.writeheader()

    val_csv = open(out_path / "val_log.csv", "w", newline="", encoding="utf-8")
    val_writer = csv.DictWriter(
        val_csv,
        fieldnames=[
            "step",
            "episode",
            "mean_reward",
            "mean_steps",
            "stop_rate",
            "init_psnr",
            "final_psnr",
            "delta_psnr",
            "init_ssim",
            "final_ssim",
            "delta_ssim",
            "init_rmse_hu",
            "final_rmse_hu",
            "edge_retention",
        ],
    )
    val_writer.writeheader()

    n_steps = config.rollout_steps
    num_updates = max(1, config.total_steps // n_steps)

    # Pre-allocated rollout storage
    buf_images = torch.zeros((n_steps, *img_shape), dtype=torch.float32, device=device)
    buf_stats = torch.zeros((n_steps, stats_dim), dtype=torch.float32, device=device)
    buf_actions = torch.zeros((n_steps,), dtype=torch.long, device=device)
    buf_logprobs = torch.zeros((n_steps,), dtype=torch.float32, device=device)
    buf_rewards = torch.zeros((n_steps,), dtype=torch.float32, device=device)
    buf_values = torch.zeros((n_steps,), dtype=torch.float32, device=device)
    buf_terminated = torch.zeros((n_steps,), dtype=torch.float32, device=device)
    buf_truncated = torch.zeros((n_steps,), dtype=torch.bool, device=device)
    buf_trunc_bootstrap = torch.zeros((n_steps,), dtype=torch.float32, device=device)

    obs, _ = train_env.reset(seed=config.seed)
    ep_reward = 0.0
    ep_count = 0
    global_step = 0
    best_val_reward = float("-inf")
    best_ckpt = out_path / "best_model.pt"

    for update in range(1, num_updates + 1):
        if config.anneal_lr:
            frac = 1.0 - (update - 1.0) / num_updates
            optimizer.param_groups[0]["lr"] = frac * config.lr

        roll_ep_rewards: List[float] = []
        roll_ep_steps: List[int] = []
        roll_ep_stops: List[int] = []
        roll_d_psnr: List[float] = []
        roll_d_ssim: List[float] = []

        for t in range(n_steps):
            global_step += 1
            obs_t = obs_to_tensors(obs, device)
            buf_images[t] = obs_t["image"][0]
            buf_stats[t] = obs_t["stats"][0]

            with torch.no_grad():
                action, logprob, _, value = ac_net.get_action_and_value(obs_t)

            buf_actions[t] = action[0]
            buf_logprobs[t] = logprob[0]
            buf_values[t] = value[0]

            next_obs, reward, terminated, truncated, info = train_env.step(int(action.item()))
            ep_reward += reward
            buf_rewards[t] = reward
            buf_terminated[t] = 1.0 if terminated else 0.0

            # Preserve value bootstrapping if truncated at max_steps
            is_trunc = bool(truncated and not terminated)
            buf_truncated[t] = is_trunc
            if is_trunc:
                with torch.no_grad():
                    trunc_val = ac_net.get_value(obs_to_tensors(next_obs, device))[0]
                buf_trunc_bootstrap[t] = config.gamma * trunc_val
            else:
                buf_trunc_bootstrap[t] = 0.0

            if terminated or truncated:
                ep_count += 1
                im = info["initial_metrics"]
                fm = info["final_metrics"]
                roll_ep_rewards.append(ep_reward)
                roll_ep_steps.append(int(info["steps_taken"]))
                roll_ep_stops.append(1 if info["stopped_by_agent"] else 0)
                roll_d_psnr.append(fm["psnr"] - im["psnr"])
                roll_d_ssim.append(fm["ssim"] - im["ssim"])
                obs, _ = train_env.reset()
                ep_reward = 0.0
            else:
                obs = next_obs

        # Compute GAE advantages
        with torch.no_grad():
            next_value = ac_net.get_value(obs_to_tensors(obs, device))[0]
            advantages = torch.zeros_like(buf_rewards)
            last_gae = 0.0
            for t in reversed(range(n_steps)):
                if t == n_steps - 1:
                    next_nonterm = 1.0 - buf_terminated[t]
                    next_v = next_value
                else:
                    next_nonterm = 1.0 - buf_terminated[t]
                    next_v = buf_values[t + 1]
                # If truncated at t, next step in buffer belongs to a fresh episode; use trunc_bootstrap directly.
                if buf_truncated[t]:
                    delta = buf_rewards[t] + buf_trunc_bootstrap[t] - buf_values[t]
                    last_gae = delta
                else:
                    delta = buf_rewards[t] + config.gamma * next_v * next_nonterm - buf_values[t]
                    last_gae = delta + config.gamma * config.gae_lambda * next_nonterm * last_gae
                advantages[t] = last_gae
            returns = advantages + buf_values

        # PPO policy & value epochs
        b_inds = np.arange(n_steps)
        pg_losses, vf_losses, entropies, kls = [], [], [], []
        for _ in range(config.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, n_steps, config.minibatch_size):
                mb = b_inds[start : start + config.minibatch_size]
                mb_obs = {"image": buf_images[mb], "stats": buf_stats[mb]}
                _, new_logprob, entropy, new_value = ac_net.get_action_and_value(
                    mb_obs, action=buf_actions[mb]
                )
                log_ratio = new_logprob - buf_logprobs[mb]
                ratio = log_ratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    kls.append(approx_kl)

                mb_adv = advantages[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - config.clip_coef, 1.0 + config.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_loss = 0.5 * ((new_value - returns[mb]) ** 2).mean()
                ent_loss = entropy.mean()
                loss = pg_loss - config.ent_coef * ent_loss + config.vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac_net.parameters(), config.max_grad_norm)
                optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(v_loss.item()))
                entropies.append(float(ent_loss.item()))

        train_writer.writerow(
            {
                "step": global_step,
                "update": update,
                "episode": ep_count,
                "lr": round(optimizer.param_groups[0]["lr"], 7),
                "mean_ep_reward": round(float(np.mean(roll_ep_rewards)) if roll_ep_rewards else 0.0, 5),
                "mean_ep_steps": round(float(np.mean(roll_ep_steps)) if roll_ep_steps else 0.0, 3),
                "stop_rate": round(float(np.mean(roll_ep_stops)) if roll_ep_stops else 0.0, 4),
                "mean_delta_psnr": round(float(np.mean(roll_d_psnr)) if roll_d_psnr else 0.0, 4),
                "mean_delta_ssim": round(float(np.mean(roll_d_ssim)) if roll_d_ssim else 0.0, 5),
                "policy_loss": round(float(np.mean(pg_losses)), 6),
                "value_loss": round(float(np.mean(vf_losses)), 6),
                "entropy": round(float(np.mean(entropies)), 5),
                "approx_kl": round(float(np.mean(kls)), 6),
            }
        )

        if update % config.eval_freq_updates == 0 or update == num_updates:
            val_metrics = evaluate_ppo(ac_net, val_env, device, num_episodes=config.eval_episodes)
            val_writer.writerow({"step": global_step, "episode": ep_count, **val_metrics})
            val_csv.flush()
            train_csv.flush()

            print(
                f"[PPO upd={update}/{num_updates} step={global_step} ep={ep_count}] "
                f"val_rew={val_metrics['mean_reward']:.3f} | "
                f"PSNR={val_metrics['final_psnr']:.3f} ({val_metrics['delta_psnr']:+.3f}) | "
                f"SSIM={val_metrics['final_ssim']:.4f} ({val_metrics['delta_ssim']:+.4f}) | "
                f"steps={val_metrics['mean_steps']:.2f} | stop_rate={val_metrics['stop_rate']:.2%}",
                flush=True,
            )

            if val_metrics["mean_reward"] > best_val_reward:
                best_val_reward = val_metrics["mean_reward"]
                torch.save(
                    {
                        "model_state_dict": ac_net.state_dict(),
                        "step": global_step,
                        "episode": ep_count,
                        "val_metrics": val_metrics,
                        "config": asdict(config),
                    },
                    best_ckpt,
                )

    torch.save(
        {
            "model_state_dict": ac_net.state_dict(),
            "step": global_step,
            "episode": ep_count,
            "config": asdict(config),
        },
        out_path / "final_model.pt",
    )
    train_csv.close()
    val_csv.close()
    return best_ckpt
