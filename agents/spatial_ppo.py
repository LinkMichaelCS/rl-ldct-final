"""Spatially factorized PPO trainer with per-patch GAE and STOP action masking."""

from __future__ import annotations

import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from agents.networks import SpatialActorCriticNetwork
from env_spatial import LDCTSpatialDenoiseEnv


@dataclass
class SpatialPPOConfig:
    total_steps: int = 102400  # 100 updates x 1024 env steps (~16,000 patch decisions per update)
    rollout_steps: int = 1024
    minibatch_size: int = 128
    update_epochs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.025
    ent_coef_end: float = 0.008
    vf_coef: float = 0.5
    lr: float = 2.5e-4
    anneal_lr: bool = True
    max_grad_norm: float = 0.5
    eval_freq_updates: int = 10
    eval_episodes: int = 140
    seed: int = 42


def spatial_obs_to_tensors(obs: Dict[str, np.ndarray], device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        "image": torch.from_numpy(obs["image"]).unsqueeze(0).to(device),
        "patch_stats": torch.from_numpy(obs["patch_stats"]).unsqueeze(0).to(device),
        "action_mask": torch.from_numpy(obs["action_mask"]).unsqueeze(0).to(device),
    }


@torch.no_grad()
def evaluate_spatial_ppo(
    ac_net: SpatialActorCriticNetwork,
    eval_env: LDCTSpatialDenoiseEnv,
    device: torch.device,
    num_episodes: Optional[int] = None,
) -> Dict[str, float]:
    """Run deterministic greedy evaluation across validation/test slices."""
    ac_net.eval()
    eval_env._cycle_cursor = 0
    total_eps = num_episodes if num_episodes is not None else len(eval_env.slice_store)

    ep_rewards: List[float] = []
    ep_steps: List[float] = []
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
            logits, _ = ac_net(spatial_obs_to_tensors(obs, device))
            action = torch.argmax(logits, dim=-1)[0].cpu().numpy()
            obs, reward, terminated, truncated, info = eval_env.step(action)
            ep_rew += reward
            done = terminated or truncated

        ep_rewards.append(ep_rew)
        ep_steps.append(float(info["mean_patch_steps"]))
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


def train_spatial_ppo(
    train_env: LDCTSpatialDenoiseEnv,
    val_env: LDCTSpatialDenoiseEnv,
    output_dir: str | Path,
    config: SpatialPPOConfig,
    device: torch.device,
) -> Path:
    """Train 4x4 spatial PPO with localized per-patch GAE and action masking."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    img_shape = train_env.observation_space["image"].shape
    stats_shape = train_env.observation_space["patch_stats"].shape
    mask_shape = train_env.observation_space["action_mask"].shape
    grid_size = train_env.grid_size
    num_patches = train_env.num_patches
    num_actions = train_env.num_actions

    ac_net = SpatialActorCriticNetwork(
        in_channels=img_shape[0],
        stats_channels=stats_shape[0],
        num_actions=num_actions,
        grid_size=grid_size,
    ).to(device)
    optimizer = optim.Adam(ac_net.parameters(), lr=config.lr, eps=1e-5)

    with open(out_path / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "algorithm": f"spatial_ppo_{grid_size}x{grid_size}_2p5d",
                "grid_size": grid_size,
                "overlap": int(getattr(train_env, "overlap", 16)),
                "action_set": "v2" if num_actions >= 14 else "v1",
                "edge_struct_thresh": float(getattr(train_env, "edge_struct_thresh", 0.0)),
                "clean_2p5d_context": bool(getattr(train_env, "clean_2p5d_context", False)),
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
            "ent_coef",
            "mean_ep_reward",
            "mean_patch_steps",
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

    buf_images = torch.zeros((n_steps, *img_shape), dtype=torch.float32, device=device)
    buf_stats = torch.zeros((n_steps, *stats_shape), dtype=torch.float32, device=device)
    buf_masks = torch.zeros((n_steps, *mask_shape), dtype=torch.bool, device=device)
    buf_actions = torch.zeros((n_steps, num_patches), dtype=torch.long, device=device)
    buf_logprobs = torch.zeros((n_steps, grid_size, grid_size), dtype=torch.float32, device=device)
    buf_rewards = torch.zeros((n_steps, grid_size, grid_size), dtype=torch.float32, device=device)
    buf_values = torch.zeros((n_steps, grid_size, grid_size), dtype=torch.float32, device=device)
    buf_active = torch.zeros((n_steps, grid_size, grid_size), dtype=torch.float32, device=device)
    buf_patch_done = torch.zeros((n_steps, grid_size, grid_size), dtype=torch.bool, device=device)
    buf_patch_trunc = torch.zeros((n_steps, grid_size, grid_size), dtype=torch.bool, device=device)
    buf_trunc_boot = torch.zeros((n_steps, grid_size, grid_size), dtype=torch.float32, device=device)

    obs, _ = train_env.reset(seed=config.seed)
    ep_reward = 0.0
    ep_count = 0
    global_step = 0
    best_val_reward = float("-inf")
    best_ckpt = out_path / "best_model.pt"

    for update in range(1, num_updates + 1):
        frac = (update - 1.0) / max(1, num_updates - 1)
        if config.anneal_lr:
            optimizer.param_groups[0]["lr"] = max(1e-5, (1.0 - frac * 0.9) * config.lr)
        cur_ent_coef = config.ent_coef + frac * (config.ent_coef_end - config.ent_coef)

        roll_ep_rewards: List[float] = []
        roll_ep_steps: List[float] = []
        roll_ep_stops: List[int] = []
        roll_d_psnr: List[float] = []
        roll_d_ssim: List[float] = []

        for t in range(n_steps):
            global_step += 1
            obs_t = spatial_obs_to_tensors(obs, device)
            buf_images[t] = obs_t["image"][0]
            buf_stats[t] = obs_t["patch_stats"][0]
            buf_masks[t] = obs_t["action_mask"][0].bool()
            active_before = obs_t["patch_stats"][0, 1] > 0.5
            buf_active[t] = active_before.float()

            with torch.no_grad():
                action, logprob, _, value = ac_net.get_action_and_value(obs_t)

            buf_actions[t] = action[0]
            buf_logprobs[t] = logprob[0]
            buf_values[t] = value[0]

            next_obs, reward, terminated, truncated, info = train_env.step(action[0].cpu().numpy())
            ep_reward += reward
            buf_rewards[t] = torch.from_numpy(info["patch_rewards"]).to(device)

            active_after = torch.from_numpy(info["active_mask"]).to(device=device, dtype=torch.bool)
            buf_patch_done[t] = ~active_after

            is_trunc_ep = bool(truncated and not terminated)
            patch_trunc = is_trunc_ep & active_after
            buf_patch_trunc[t] = patch_trunc
            if is_trunc_ep and bool(patch_trunc.any().item()):
                with torch.no_grad():
                    trunc_v = ac_net.get_value(spatial_obs_to_tensors(next_obs, device))[0]
                buf_trunc_boot[t] = torch.where(patch_trunc, config.gamma * trunc_v, torch.zeros_like(trunc_v))
            else:
                buf_trunc_boot[t].zero_()

            if terminated or truncated:
                ep_count += 1
                im = info["initial_metrics"]
                fm = info["final_metrics"]
                roll_ep_rewards.append(ep_reward)
                roll_ep_steps.append(float(info["mean_patch_steps"]))
                roll_ep_stops.append(1 if info["stopped_by_agent"] else 0)
                roll_d_psnr.append(fm["psnr"] - im["psnr"])
                roll_d_ssim.append(fm["ssim"] - im["ssim"])
                obs, _ = train_env.reset()
                ep_reward = 0.0
            else:
                obs = next_obs

        # Vectorized per-patch (4x4) GAE
        with torch.no_grad():
            next_value = ac_net.get_value(spatial_obs_to_tensors(obs, device))[0]
            advantages = torch.zeros_like(buf_rewards)
            last_gae = torch.zeros((grid_size, grid_size), dtype=torch.float32, device=device)

            for t in reversed(range(n_steps)):
                next_v = next_value if t == n_steps - 1 else buf_values[t + 1]
                nonterm = (~buf_patch_done[t]).float()
                trunc_m = buf_patch_trunc[t].float()

                # Standard bootstrap if nonterm and not truncated; trunc_boot if truncated
                delta_std = buf_rewards[t] + config.gamma * next_v * nonterm - buf_values[t]
                delta_trunc = buf_rewards[t] + buf_trunc_boot[t] - buf_values[t]
                delta = trunc_m * delta_trunc + (1.0 - trunc_m) * delta_std

                cont = nonterm * (1.0 - trunc_m)
                last_gae = delta + config.gamma * config.gae_lambda * cont * last_gae
                advantages[t] = last_gae

            returns = advantages + buf_values

        # Normalize advantages strictly across active patch decisions
        act_mask_bool = buf_active > 0.5
        active_advs = advantages[act_mask_bool]
        adv_mean = active_advs.mean()
        adv_std = active_advs.std().clamp_min(1e-8)
        norm_adv = (advantages - adv_mean) / adv_std

        b_inds = np.arange(n_steps)
        pg_losses, vf_losses, entropies, kls = [], [], [], []
        for _ in range(config.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, n_steps, config.minibatch_size):
                mb = b_inds[start : start + config.minibatch_size]
                mb_obs = {
                    "image": buf_images[mb],
                    "patch_stats": buf_stats[mb],
                    "action_mask": buf_masks[mb],
                }
                _, new_logprob, entropy, new_value = ac_net.get_action_and_value(
                    mb_obs, action=buf_actions[mb]
                )
                mb_act = buf_active[mb]
                denom = mb_act.sum().clamp_min(1.0)

                log_ratio = new_logprob - buf_logprobs[mb]
                ratio = log_ratio.exp()

                with torch.no_grad():
                    approx_kl = (((ratio - 1.0) - log_ratio) * mb_act).sum() / denom
                    kls.append(float(approx_kl.item()))

                mb_adv = norm_adv[mb]
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - config.clip_coef, 1.0 + config.clip_coef)
                pg_loss = (torch.max(pg_loss1, pg_loss2) * mb_act).sum() / denom

                v_loss = 0.5 * (((new_value - returns[mb]) ** 2) * mb_act).sum() / denom
                ent_loss = (entropy * mb_act).sum() / denom

                loss = pg_loss - cur_ent_coef * ent_loss + config.vf_coef * v_loss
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
                "ent_coef": round(cur_ent_coef, 5),
                "mean_ep_reward": round(float(np.mean(roll_ep_rewards)) if roll_ep_rewards else 0.0, 5),
                "mean_patch_steps": round(float(np.mean(roll_ep_steps)) if roll_ep_steps else 0.0, 3),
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
            val_metrics = evaluate_spatial_ppo(ac_net, val_env, device, num_episodes=config.eval_episodes)
            val_writer.writerow({"step": global_step, "episode": ep_count, **val_metrics})
            val_csv.flush()
            train_csv.flush()

            print(
                f"[SpatialPPO upd={update}/{num_updates} step={global_step} ep={ep_count}] "
                f"val_rew={val_metrics['mean_reward']:.3f} | "
                f"PSNR={val_metrics['final_psnr']:.3f} ({val_metrics['delta_psnr']:+.3f}) | "
                f"SSIM={val_metrics['final_ssim']:.4f} ({val_metrics['delta_ssim']:+.4f}) | "
                f"patch_steps={val_metrics['mean_steps']:.2f} | stop_rate={val_metrics['stop_rate']:.2%}",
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
