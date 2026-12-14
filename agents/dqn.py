"""Standalone PyTorch DQN / Double-Dueling DQN trainer and evaluator."""

from __future__ import annotations

import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from agents.networks import QNetwork
from env import LDCTDenoiseEnv


@dataclass
class DQNConfig:
    total_steps: int = 60000
    buffer_size: int = 40000
    batch_size: int = 64
    gamma: float = 0.99
    lr: float = 1e-4
    learning_starts: int = 2000
    train_freq: int = 4
    target_update_freq: int = 1000
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_frac: float = 0.5
    max_grad_norm: float = 10.0
    double_dqn: bool = False
    dueling: bool = False
    eval_freq: int = 5000
    eval_episodes: int = 140
    seed: int = 42


class DictReplayBuffer:
    """Memory-efficient replay buffer storing image observations in float16."""

    def __init__(
        self,
        capacity: int,
        image_shape: Tuple[int, int, int],
        stats_dim: int,
    ):
        self.capacity = int(capacity)
        self.ptr = 0
        self.size = 0

        self.images = np.empty((self.capacity, *image_shape), dtype=np.float16)
        self.next_images = np.empty((self.capacity, *image_shape), dtype=np.float16)
        self.stats = np.empty((self.capacity, stats_dim), dtype=np.float32)
        self.next_stats = np.empty((self.capacity, stats_dim), dtype=np.float32)
        self.actions = np.empty((self.capacity,), dtype=np.int64)
        self.rewards = np.empty((self.capacity,), dtype=np.float32)
        self.terminateds = np.empty((self.capacity,), dtype=np.float32)

    def add(
        self,
        obs: Dict[str, np.ndarray],
        action: int,
        reward: float,
        next_obs: Dict[str, np.ndarray],
        terminated: bool,
    ) -> None:
        i = self.ptr
        self.images[i] = obs["image"].astype(np.float16)
        self.next_images[i] = next_obs["image"].astype(np.float16)
        self.stats[i] = obs["stats"]
        self.next_stats[i] = next_obs["stats"]
        self.actions[i] = action
        self.rewards[i] = reward
        self.terminateds[i] = 1.0 if terminated else 0.0

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device, rng: np.random.Generator) -> Dict[str, Any]:
        idxs = rng.integers(0, self.size, size=batch_size)
        return {
            "obs": {
                "image": torch.from_numpy(self.images[idxs].astype(np.float32)).to(device),
                "stats": torch.from_numpy(self.stats[idxs]).to(device),
            },
            "next_obs": {
                "image": torch.from_numpy(self.next_images[idxs].astype(np.float32)).to(device),
                "stats": torch.from_numpy(self.next_stats[idxs]).to(device),
            },
            "actions": torch.from_numpy(self.actions[idxs]).to(device),
            "rewards": torch.from_numpy(self.rewards[idxs]).to(device),
            "terminateds": torch.from_numpy(self.terminateds[idxs]).to(device),
        }


def obs_to_tensors(obs: Dict[str, np.ndarray], device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        "image": torch.from_numpy(obs["image"]).unsqueeze(0).to(device),
        "stats": torch.from_numpy(obs["stats"]).unsqueeze(0).to(device),
    }


@torch.no_grad()
def evaluate_dqn(
    q_net: QNetwork,
    eval_env: LDCTDenoiseEnv,
    device: torch.device,
    num_episodes: Optional[int] = None,
) -> Dict[str, float]:
    """Run greedy evaluation across deterministic validation/test slices."""
    q_net.eval()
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
            q_vals = q_net(obs_to_tensors(obs, device))
            action = int(torch.argmax(q_vals, dim=-1).item())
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

    q_net.train()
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


def train_dqn(
    train_env: LDCTDenoiseEnv,
    val_env: LDCTDenoiseEnv,
    output_dir: str | Path,
    config: DQNConfig,
    device: torch.device,
) -> Path:
    """Train DQN (or Double/Dueling DQN) and save best validation checkpoint + logs."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    rng = np.random.default_rng(config.seed)

    img_shape = train_env.observation_space["image"].shape
    stats_dim = train_env.observation_space["stats"].shape[0]
    num_actions = train_env.action_space.n

    q_net = QNetwork(
        in_channels=img_shape[0],
        stats_dim=stats_dim,
        num_actions=num_actions,
        dueling=config.dueling,
    ).to(device)
    target_net = QNetwork(
        in_channels=img_shape[0],
        stats_dim=stats_dim,
        num_actions=num_actions,
        dueling=config.dueling,
    ).to(device)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(q_net.parameters(), lr=config.lr)
    loss_fn = nn.SmoothL1Loss()
    buffer = DictReplayBuffer(config.buffer_size, img_shape, stats_dim)

    with open(out_path / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "algorithm": "dqn",
                "state_mode": train_env.state_mode,
                "reward_mode": train_env.reward_mode,
                "max_steps": train_env.max_steps,
                "reward_config": asdict(train_env.reward_config),
                "dqn_config": asdict(config),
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
            "episode",
            "epsilon",
            "ep_reward",
            "ep_steps",
            "stopped_by_agent",
            "delta_psnr",
            "delta_ssim",
            "loss",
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

    decay_steps = max(1, int(config.total_steps * config.eps_decay_frac))
    obs, _ = train_env.reset(seed=config.seed)
    ep_reward = 0.0
    ep_count = 0
    recent_losses: List[float] = []
    best_val_reward = float("-inf")
    best_ckpt = out_path / "best_model.pt"

    for step in range(1, config.total_steps + 1):
        frac = min(1.0, step / decay_steps)
        epsilon = config.eps_start + frac * (config.eps_end - config.eps_start)

        if step < config.learning_starts or rng.random() < epsilon:
            action = int(rng.integers(0, num_actions))
        else:
            with torch.no_grad():
                q_vals = q_net(obs_to_tensors(obs, device))
                action = int(torch.argmax(q_vals, dim=-1).item())

        next_obs, reward, terminated, truncated, info = train_env.step(action)
        buffer.add(obs, action, reward, next_obs, terminated)
        ep_reward += reward
        obs = next_obs

        if step >= config.learning_starts and step % config.train_freq == 0 and buffer.size >= config.batch_size:
            batch = buffer.sample(config.batch_size, device, rng)
            q_pred = q_net(batch["obs"]).gather(1, batch["actions"].unsqueeze(1)).squeeze(1)

            with torch.no_grad():
                if config.double_dqn:
                    next_actions = torch.argmax(q_net(batch["next_obs"]), dim=1, keepdim=True)
                    next_q = target_net(batch["next_obs"]).gather(1, next_actions).squeeze(1)
                else:
                    next_q = target_net(batch["next_obs"]).max(dim=1).values
                target = batch["rewards"] + config.gamma * (1.0 - batch["terminateds"]) * next_q

            loss = loss_fn(q_pred, target)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q_net.parameters(), config.max_grad_norm)
            optimizer.step()
            recent_losses.append(float(loss.item()))

        if step % config.target_update_freq == 0:
            target_net.load_state_dict(q_net.state_dict())

        if terminated or truncated:
            ep_count += 1
            im = info["initial_metrics"]
            fm = info["final_metrics"]
            mean_loss = float(np.mean(recent_losses)) if recent_losses else 0.0
            recent_losses.clear()
            train_writer.writerow(
                {
                    "step": step,
                    "episode": ep_count,
                    "epsilon": round(epsilon, 4),
                    "ep_reward": round(ep_reward, 5),
                    "ep_steps": info["steps_taken"],
                    "stopped_by_agent": int(info["stopped_by_agent"]),
                    "delta_psnr": round(fm["psnr"] - im["psnr"], 4),
                    "delta_ssim": round(fm["ssim"] - im["ssim"], 5),
                    "loss": round(mean_loss, 6),
                }
            )
            obs, _ = train_env.reset()
            ep_reward = 0.0

        if step % config.eval_freq == 0 or step == config.total_steps:
            val_metrics = evaluate_dqn(q_net, val_env, device, num_episodes=config.eval_episodes)
            val_writer.writerow({"step": step, "episode": ep_count, **val_metrics})
            val_csv.flush()
            train_csv.flush()

            print(
                f"[DQN step={step}/{config.total_steps} ep={ep_count} eps={epsilon:.3f}] "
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
                        "model_state_dict": q_net.state_dict(),
                        "step": step,
                        "episode": ep_count,
                        "val_metrics": val_metrics,
                        "config": asdict(config),
                    },
                    best_ckpt,
                )

    torch.save(
        {
            "model_state_dict": q_net.state_dict(),
            "step": config.total_steps,
            "episode": ep_count,
            "config": asdict(config),
        },
        out_path / "final_model.pt",
    )
    train_csv.close()
    val_csv.close()
    return best_ckpt
