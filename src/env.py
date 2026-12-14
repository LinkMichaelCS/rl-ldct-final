"""Gymnasium environment for sequential classical-filter LDCT denoising."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from gymnasium import spaces

from data_loader import HU_MAX, HU_MIN, HU_RANGE, LDCTSliceStore, SliceEntry
from filters import DEFAULT_ACTION_SPECS, FilterActionSpec, apply_filter_action, estimate_noise_mad
from metrics import (
    compute_slice_metrics,
    sobel_gradient_magnitude,
    transfer_calculate_window,
    transfer_display_window,
)


@dataclass
class RewardConfig:
    """Hyperparameters governing step and terminal stopping rewards."""

    w_psnr: float = 0.25
    w_ssim: float = 10.0
    w_edge: float = 250.0
    step_cost: float = 0.05
    stop_bonus_psnr: float = 0.05
    stop_bonus_ssim: float = 1.5
    stop_clean_bonus: float = 0.10


class LDCTDenoiseEnv(gym.Env):
    """
    Sequential filter-selection MDP for 512x512 Low-Dose CT denoising.

    Raw state: full-resolution partially denoised slice I_t (512x512) and step count t.
    Engineered state (when state_mode='engineered'): 4x128x128 spatial tensor
    [soft_window, metric_window, residual (I_t - I_0), sobel_grad] + 10-dim diagnostic vector.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        slice_store: LDCTSliceStore,
        state_mode: str = "engineered",
        reward_mode: str = "edge_aware",
        max_steps: int = 20,
        obs_size: int = 128,
        device: str | torch.device = "cpu",
        action_specs: List[FilterActionSpec] = DEFAULT_ACTION_SPECS,
        reward_config: Optional[RewardConfig] = None,
        deterministic_cycle: bool = False,
    ):
        super().__init__()
        if state_mode not in {"raw", "engineered"}:
            raise ValueError(f"Unsupported state_mode: {state_mode}")
        if reward_mode not in {"basic", "edge_aware"}:
            raise ValueError(f"Unsupported reward_mode: {reward_mode}")

        self.slice_store = slice_store
        self.state_mode = state_mode
        self.reward_mode = reward_mode
        self.max_steps = int(max_steps)
        self.obs_size = int(obs_size)
        self.device = torch.device(device)
        self.action_specs = list(action_specs)
        self.reward_config = reward_config or RewardConfig()
        self.deterministic_cycle = deterministic_cycle
        self._cycle_cursor = 0

        self.action_space = spaces.Discrete(len(self.action_specs))
        if self.state_mode == "raw":
            self.observation_space = spaces.Dict(
                {
                    "image": spaces.Box(0.0, 1.0, shape=(1, self.obs_size, self.obs_size), dtype=np.float32),
                    "stats": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
                }
            )
        else:
            self.observation_space = spaces.Dict(
                {
                    "image": spaces.Box(0.0, 1.0, shape=(4, self.obs_size, self.obs_size), dtype=np.float32),
                    "stats": spaces.Box(0.0, 5.0, shape=(10,), dtype=np.float32),
                }
            )

        # Episode state holders
        self.cur_entry: Optional[SliceEntry] = None
        self.cur_slice_idx: int = -1
        self.init_img: Optional[torch.Tensor] = None
        self.cur_img: Optional[torch.Tensor] = None
        self.target_img: Optional[torch.Tensor] = None
        self.target_metric_255: Optional[torch.Tensor] = None
        self.target_grad: Optional[torch.Tensor] = None
        self.init_metrics: Dict[str, float] = {}
        self.cur_metrics: Dict[str, float] = {}
        self.init_noise_mad: float = 0.0
        self.lung_frac: float = 0.0
        self.soft_frac: float = 0.0
        self.step_count: int = 0
        self.action_history: List[int] = []
        self.step_trace: List[Dict[str, Any]] = []

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        super().reset(seed=seed)

        if options is not None and "slice_idx" in options:
            idx = int(options["slice_idx"]) % len(self.slice_store)
        elif self.deterministic_cycle:
            idx = self._cycle_cursor % len(self.slice_store)
            self._cycle_cursor += 1
        else:
            idx = int(self.np_random.integers(0, len(self.slice_store)))

        ldct, ndct, entry = self.slice_store.get_pair(idx)
        self.cur_slice_idx = idx
        self.cur_entry = entry

        self.init_img = ldct.unsqueeze(0).to(self.device)
        self.cur_img = self.init_img.clone()
        self.target_img = ndct.unsqueeze(0).to(self.device)

        self.target_metric_255 = transfer_calculate_window(self.target_img, HU_MIN, HU_MAX)
        target_m01 = self.target_metric_255 / 255.0
        self.target_grad = sobel_gradient_magnitude(target_m01)

        self.init_metrics = compute_slice_metrics(
            self.init_img,
            self.target_img,
            target_metric_255=self.target_metric_255,
            target_grad=self.target_grad,
        )
        self.cur_metrics = dict(self.init_metrics)

        init_m01 = transfer_calculate_window(self.init_img, HU_MIN, HU_MAX) / 255.0
        self.init_noise_mad = max(estimate_noise_mad(init_m01), 1e-6)

        init_hu = self.init_img * HU_RANGE + HU_MIN
        self.lung_frac = float(((init_hu >= -950.0) & (init_hu <= -400.0)).float().mean().item())
        self.soft_frac = float(((init_hu >= -160.0) & (init_hu <= 240.0)).float().mean().item())

        self.step_count = 0
        self.action_history = []
        self.step_trace = [
            {
                "step": 0,
                "action_id": None,
                "action_name": "INPUT",
                **self.init_metrics,
            }
        ]

        obs = self._build_observation()
        info = {
            "slice_idx": self.cur_slice_idx,
            "patient_id": entry.patient_id,
            "patient_type": entry.patient_type,
            "dose_pct": entry.dose_pct,
            "slice_name": entry.slice_name,
            "initial_metrics": dict(self.init_metrics),
        }
        return obs, info

    def step(self, action: int) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        assert self.cur_img is not None and self.target_img is not None and self.cur_entry is not None
        action_id = int(action)
        if not (0 <= action_id < len(self.action_specs)):
            raise ValueError(f"Invalid action {action_id}")

        spec = self.action_specs[action_id]
        prev_metrics = self.cur_metrics
        cfg = self.reward_config

        self.action_history.append(action_id)

        if spec.family == "stop":
            terminated = True
            truncated = False
            next_metrics = prev_metrics
            net_psnr = next_metrics["psnr"] - self.init_metrics["psnr"]
            net_ssim = next_metrics["ssim"] - self.init_metrics["ssim"]
            net_quality = cfg.w_psnr * net_psnr + cfg.w_ssim * net_ssim
            reward = (
                cfg.stop_bonus_psnr * max(0.0, net_psnr)
                + cfg.stop_bonus_ssim * max(0.0, net_ssim)
                + (cfg.stop_clean_bonus if (self.step_count > 0 and net_quality > 0.0) else 0.0)
            )
            self.step_trace.append(
                {
                    "step": self.step_count + 1,
                    "action_id": action_id,
                    "action_name": spec.name,
                    **next_metrics,
                }
            )
            self.step_count += 1
        else:
            self.cur_img = apply_filter_action(self.cur_img, action_id, self.action_specs)
            next_metrics = compute_slice_metrics(
                self.cur_img,
                self.target_img,
                target_metric_255=self.target_metric_255,
                target_grad=self.target_grad,
            )
            self.cur_metrics = next_metrics
            self.step_count += 1

            d_psnr = next_metrics["psnr"] - prev_metrics["psnr"]
            d_ssim = next_metrics["ssim"] - prev_metrics["ssim"]
            d_edge_loss = next_metrics["edge_loss"] - prev_metrics["edge_loss"]

            edge_term = cfg.w_edge * d_edge_loss if self.reward_mode == "edge_aware" else 0.0
            reward = cfg.w_psnr * d_psnr + cfg.w_ssim * d_ssim - edge_term - cfg.step_cost

            terminated = False
            truncated = self.step_count >= self.max_steps
            self.step_trace.append(
                {
                    "step": self.step_count,
                    "action_id": action_id,
                    "action_name": spec.name,
                    **next_metrics,
                }
            )

        obs = self._build_observation()
        info = {
            "slice_idx": self.cur_slice_idx,
            "patient_id": self.cur_entry.patient_id,
            "patient_type": self.cur_entry.patient_type,
            "dose_pct": self.cur_entry.dose_pct,
            "slice_name": self.cur_entry.slice_name,
            "steps_taken": len([a for a in self.action_history if a != 0]),
            "stopped_by_agent": terminated,
            "initial_metrics": dict(self.init_metrics),
            "final_metrics": dict(self.cur_metrics),
            "action_history": list(self.action_history),
        }
        if terminated or truncated:
            info["step_trace"] = list(self.step_trace)
        return obs, float(reward), terminated, truncated, info

    def _build_observation(self) -> Dict[str, np.ndarray]:
        assert self.cur_img is not None and self.init_img is not None

        if self.state_mode == "raw":
            img_ds = F.interpolate(
                self.cur_img,
                size=(self.obs_size, self.obs_size),
                mode="bilinear",
                align_corners=False,
            )
            img_np = np.clip(img_ds[0].detach().cpu().numpy(), 0.0, 1.0).astype(np.float32)
            step_feat = np.array([min(self.step_count / max(self.max_steps, 1), 1.0)], dtype=np.float32)
            return {"image": img_np, "stats": step_feat}

        # Engineered observation: 4 spatial channels + 10 diagnostic features
        soft_win = transfer_display_window(self.cur_img, HU_MIN, HU_MAX)
        metric_win = transfer_calculate_window(self.cur_img, HU_MIN, HU_MAX) / 255.0
        init_metric_win = transfer_calculate_window(self.init_img, HU_MIN, HU_MAX) / 255.0
        residual = torch.clamp(0.5 + (self.cur_img - self.init_img) / 0.15, 0.0, 1.0)
        grad_map = sobel_gradient_magnitude(metric_win)
        grad_vis = torch.clamp(grad_map / 0.15, 0.0, 1.0)

        stacked = torch.cat([soft_win, metric_win, residual, grad_vis], dim=1)  # (1, 4, 512, 512)
        img_ds = F.interpolate(
            stacked,
            size=(self.obs_size, self.obs_size),
            mode="bilinear",
            align_corners=False,
        )
        img_np = np.clip(img_ds[0].detach().cpu().numpy(), 0.0, 1.0).astype(np.float32)

        noise_t = estimate_noise_mad(metric_win)
        noise_ratio = noise_t / self.init_noise_mad
        soft_std = float(soft_win.std().item())
        mean_grad = float(grad_map.mean().item())
        # Downsampled quantile avoids sorting all 262k values on CPU
        p90_grad = float(torch.quantile(img_ds[0, 3].flatten(), 0.90).item() * 0.15)
        rmse_from_in = float(torch.sqrt(torch.mean((metric_win - init_metric_win) ** 2)).item())

        stats = np.array(
            [
                min(self.step_count / 10.0, 1.0),
                1.0 if self.step_count == 0 else 0.0,
                min(noise_t * 10.0, 5.0),
                min(noise_ratio, 5.0),
                min(soft_std * 5.0, 5.0),
                min(mean_grad * 20.0, 5.0),
                min(p90_grad * 10.0, 5.0),
                self.lung_frac,
                self.soft_frac,
                min(rmse_from_in * 10.0, 5.0),
            ],
            dtype=np.float32,
        )
        stats = np.clip(stats, 0.0, 5.0)
        return {"image": img_np, "stats": stats}

    def get_action_names(self) -> List[str]:
        return [s.name for s in self.action_specs]
