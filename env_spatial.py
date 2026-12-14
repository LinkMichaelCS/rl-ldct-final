"""Spatially adaptive 4x4 patch-wise 2.5D CT denoising Gymnasium environment."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from gymnasium import spaces

from data_loader import HU_MAX, HU_MIN, HU_RANGE, LDCTSliceStore, SliceEntry
from env import RewardConfig
from filters import CONTEXT_ACTION_SPECS, FilterActionSpec, apply_filter_action, gaussian_filter
from metrics import (
    compute_patch_metrics_batch,
    compute_slice_metrics,
    sobel_gradient_magnitude,
    transfer_calculate_window,
    transfer_display_window,
)


def build_feathered_grid_weights(
    height: int = 512,
    width: int = 512,
    grid_size: int = 4,
    overlap: int = 16,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """
    Build a smooth partition-of-unity blending tensor of shape (G*G, 1, H, W).

    Cosine ramps across `overlap` pixels around each cell boundary eliminate tile seam artifacts.
    """
    def _weights_1d(length: int) -> torch.Tensor:
        cell = length // grid_size
        half = overlap // 2
        w1d = torch.zeros((grid_size, length), dtype=torch.float32)
        for idx in range(grid_size):
            start = idx * cell
            end = (idx + 1) * cell
            w1d[idx, start:end] = 1.0

        # Apply cosine transitions across internal borders b = 1..G-1
        for b in range(1, grid_size):
            border = b * cell
            lo = max(0, border - half)
            hi = min(length, border + half)
            span = hi - lo
            if span > 0:
                t = torch.linspace(0.0, math.pi, span)
                fade_out = 0.5 * (1.0 + torch.cos(t))
                fade_in = 1.0 - fade_out
                w1d[b - 1, lo:hi] = fade_out
                w1d[b, lo:hi] = fade_in
        return w1d

    wy = _weights_1d(height)  # (G, H)
    wx = _weights_1d(width)   # (G, W)
    weights = []
    for r in range(grid_size):
        for c in range(grid_size):
            w2d = wy[r].unsqueeze(1) * wx[c].unsqueeze(0)
            weights.append(w2d)
    stacked = torch.stack(weights, dim=0).unsqueeze(1).to(device)  # (G*G, 1, H, W)
    # Normalize strictly to 1.0 everywhere
    return stacked / stacked.sum(dim=0, keepdim=True).clamp_min(1e-8)


class LDCTSpatialDenoiseEnv(gym.Env):
    """
    4x4 grid patch-wise sequential classical filtering MDP with 2.5D [z-1, z, z+1] context.

    Each of the 16 spatial regions independently selects from the filter bank or STOP.
    Selected filters execute on the full 512x512 slice (with 2.5D context when chosen) and
    composite smoothly via feathered cosine blending to prevent tile boundary artifacts.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        slice_store: LDCTSliceStore,
        grid_size: int = 4,
        max_steps: int = 12,
        obs_size: int = 128,
        overlap: int = 16,
        device: str | torch.device = "cpu",
        action_specs: List[FilterActionSpec] = CONTEXT_ACTION_SPECS,
        reward_config: Optional[RewardConfig] = None,
        deterministic_cycle: bool = False,
        edge_struct_thresh: float = 0.0,
        clean_2p5d_context: bool = False,
    ):
        super().__init__()
        self.slice_store = slice_store
        self.grid_size = int(grid_size)
        self.num_patches = self.grid_size * self.grid_size
        self.max_steps = int(max_steps)
        self.obs_size = int(obs_size)
        self.overlap = int(overlap)
        self.device = torch.device(device)
        self.action_specs = list(action_specs)
        self.num_actions = len(self.action_specs)
        self.reward_config = reward_config or RewardConfig(w_edge=75.0)
        self.deterministic_cycle = deterministic_cycle
        self.edge_struct_thresh = float(edge_struct_thresh)
        self.clean_2p5d_context = bool(clean_2p5d_context)
        self._cycle_cursor = 0

        self.blend_weights = build_feathered_grid_weights(
            512, 512, grid_size=self.grid_size, overlap=overlap, device=self.device
        )  # (16, 1, 512, 512)

        self._lap_kernel = (
            torch.tensor(
                [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]],
                device=self.device,
                dtype=torch.float32,
            ).view(1, 1, 3, 3)
            / 6.0
        )

        self.action_space = spaces.MultiDiscrete([self.num_actions] * self.num_patches)
        self.observation_space = spaces.Dict(
            {
                # [soft_win, metric_win, residual, sobel_grad, prev_z, next_z, active_mask]
                "image": spaces.Box(0.0, 1.0, shape=(7, self.obs_size, self.obs_size), dtype=np.float32),
                # 10 diagnostic features per 4x4 patch
                "patch_stats": spaces.Box(
                    0.0, 5.0, shape=(10, self.grid_size, self.grid_size), dtype=np.float32
                ),
                "action_mask": spaces.Box(
                    0, 1, shape=(self.num_patches, self.num_actions), dtype=np.int8
                ),
            }
        )

        # Episode state holders
        self.cur_entry: Optional[SliceEntry] = None
        self.cur_slice_idx: int = -1
        self.context_neighbors: Optional[torch.Tensor] = None  # (1, 2, 512, 512) [z-1, z+1]
        self.prev_metric_ds: Optional[torch.Tensor] = None
        self.next_metric_ds: Optional[torch.Tensor] = None
        self.init_img: Optional[torch.Tensor] = None
        self.cur_img: Optional[torch.Tensor] = None
        self.target_img: Optional[torch.Tensor] = None
        self.target_metric_255: Optional[torch.Tensor] = None
        self.target_grad: Optional[torch.Tensor] = None

        self.init_global_metrics: Dict[str, float] = {}
        self.cur_global_metrics: Dict[str, float] = {}
        self.init_patch_psnr: Optional[torch.Tensor] = None
        self.init_patch_ssim: Optional[torch.Tensor] = None
        self.cur_patch_psnr: Optional[torch.Tensor] = None
        self.cur_patch_ssim: Optional[torch.Tensor] = None
        self.cur_patch_edge: Optional[torch.Tensor] = None
        self.init_patch_noise: Optional[torch.Tensor] = None
        self.patch_lung_frac: Optional[torch.Tensor] = None
        self.patch_soft_frac: Optional[torch.Tensor] = None

        self.active_mask: Optional[torch.Tensor] = None  # (G, G) bool
        self.patch_steps: Optional[torch.Tensor] = None  # (G, G) int32
        self.step_count: int = 0
        self.action_grid_history: List[np.ndarray] = []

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

        ctx, ndct, entry = self.slice_store.get_context_pair(idx)
        self.cur_slice_idx = idx
        self.cur_entry = entry

        ctx_d = ctx.to(self.device)  # (3, 512, 512)
        self.init_img = ctx_d[1:2].unsqueeze(0)
        self.cur_img = self.init_img.clone()
        self.context_neighbors = torch.stack([ctx_d[0], ctx_d[2]], dim=0).unsqueeze(0)  # (1, 2, 512, 512)
        self.target_img = ndct.unsqueeze(0).to(self.device)

        self.target_metric_255 = transfer_calculate_window(self.target_img, HU_MIN, HU_MAX)
        target_m01 = self.target_metric_255 / 255.0
        self.target_grad = sobel_gradient_magnitude(target_m01)

        prev_m01 = transfer_calculate_window(self.context_neighbors[:, 0:1], HU_MIN, HU_MAX) / 255.0
        next_m01 = transfer_calculate_window(self.context_neighbors[:, 1:2], HU_MIN, HU_MAX) / 255.0
        self.prev_metric_ds = F.interpolate(prev_m01, size=(self.obs_size, self.obs_size), mode="bilinear", align_corners=False)
        self.next_metric_ds = F.interpolate(next_m01, size=(self.obs_size, self.obs_size), mode="bilinear", align_corners=False)

        self.init_global_metrics = compute_slice_metrics(
            self.init_img,
            self.target_img,
            target_metric_255=self.target_metric_255,
            target_grad=self.target_grad,
        )
        self.cur_global_metrics = dict(self.init_global_metrics)

        p_psnr, p_ssim, p_edge = compute_patch_metrics_batch(
            self.init_img,
            self.target_metric_255,
            self.target_grad,
            grid_size=self.grid_size,
            struct_thresh=self.edge_struct_thresh,
        )
        self.init_patch_psnr = p_psnr
        self.init_patch_ssim = p_ssim
        self.cur_patch_psnr = p_psnr.clone()
        self.cur_patch_ssim = p_ssim.clone()
        self.cur_patch_edge = p_edge.clone()

        init_m01 = transfer_calculate_window(self.init_img, HU_MIN, HU_MAX) / 255.0
        self.init_patch_noise = self._compute_patch_noise(init_m01).clamp_min(1e-6)

        init_hu = self.init_img * HU_RANGE + HU_MIN
        cell = 512 // self.grid_size
        self.patch_lung_frac = F.avg_pool2d(
            ((init_hu >= -950.0) & (init_hu <= -400.0)).float(), kernel_size=cell, stride=cell
        ).view(self.grid_size, self.grid_size)
        self.patch_soft_frac = F.avg_pool2d(
            ((init_hu >= -160.0) & (init_hu <= 240.0)).float(), kernel_size=cell, stride=cell
        ).view(self.grid_size, self.grid_size)

        self.active_mask = torch.ones((self.grid_size, self.grid_size), dtype=torch.bool, device=self.device)
        self.patch_steps = torch.zeros((self.grid_size, self.grid_size), dtype=torch.int32, device=self.device)
        self.step_count = 0
        self.action_grid_history = []

        obs = self._build_observation()
        info = {
            "slice_idx": self.cur_slice_idx,
            "patient_id": entry.patient_id,
            "patient_type": entry.patient_type,
            "dose_pct": entry.dose_pct,
            "slice_name": entry.slice_name,
            "initial_metrics": dict(self.init_global_metrics),
        }
        return obs, info

    def step(self, actions: np.ndarray) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        assert (
            self.cur_img is not None
            and self.target_img is not None
            and self.target_metric_255 is not None
            and self.target_grad is not None
            and self.context_neighbors is not None
            and self.active_mask is not None
            and self.patch_steps is not None
            and self.cur_patch_psnr is not None
            and self.cur_patch_ssim is not None
            and self.cur_patch_edge is not None
            and self.init_patch_psnr is not None
            and self.init_patch_ssim is not None
            and self.cur_entry is not None
        )

        act_arr = np.asarray(actions, dtype=np.int64).reshape(self.grid_size, self.grid_size)
        active_np = self.active_mask.detach().cpu().numpy()
        # Force already-stopped patches to STOP (0)
        effective_arr = np.where(active_np, act_arr, 0)
        self.action_grid_history.append(effective_arr.copy())

        flat_acts = effective_arr.reshape(-1)
        unique_non_stop = sorted({int(a) for a in flat_acts if a != 0})

        if unique_non_stop:
            cand_imgs: Dict[int, torch.Tensor] = {0: self.cur_img}
            for aid in unique_non_stop:
                cand_imgs[aid] = apply_filter_action(
                    self.cur_img, aid, self.action_specs, context_imgs=self.context_neighbors
                )
            # Composite by summing feathered weights per unique action (avoids G*G full-slice allocations).
            flat_acts_t = torch.as_tensor(flat_acts, device=self.device, dtype=torch.long)
            composited = torch.zeros_like(self.cur_img)
            for aid in sorted({int(a) for a in flat_acts}):
                mask_w = self.blend_weights[flat_acts_t == aid].sum(dim=0, keepdim=True)
                composited = composited + cand_imgs[aid] * mask_w
            self.cur_img = composited.clamp(0.0, 1.0)

            next_p_psnr, next_p_ssim, next_p_edge = compute_patch_metrics_batch(
                self.cur_img,
                self.target_metric_255,
                self.target_grad,
                grid_size=self.grid_size,
                struct_thresh=self.edge_struct_thresh,
            )
            # Progressively pre-smooth [z-1, z+1] context (up to 2 Gauss_Light passes) so
            # 2.5D filtering at later steps does not re-inject raw 10%-dose neighbor noise.
            if self.clean_2p5d_context and self.step_count < 2:
                nbr_batch = self.context_neighbors.view(2, 1, 512, 512)
                smoothed_nbr = gaussian_filter(nbr_batch, ksize=3, sigma=0.6)
                self.context_neighbors = smoothed_nbr.view(1, 2, 512, 512)
                prev_m01 = transfer_calculate_window(self.context_neighbors[:, 0:1], HU_MIN, HU_MAX) / 255.0
                next_m01 = transfer_calculate_window(self.context_neighbors[:, 1:2], HU_MIN, HU_MAX) / 255.0
                self.prev_metric_ds = F.interpolate(
                    prev_m01, size=(self.obs_size, self.obs_size), mode="bilinear", align_corners=False
                )
                self.next_metric_ds = F.interpolate(
                    next_m01, size=(self.obs_size, self.obs_size), mode="bilinear", align_corners=False
                )
        else:
            next_p_psnr = self.cur_patch_psnr
            next_p_ssim = self.cur_patch_ssim
            next_p_edge = self.cur_patch_edge

        cfg = self.reward_config
        patch_rewards = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)

        d_psnr = (next_p_psnr - self.cur_patch_psnr).detach().cpu().numpy()
        d_ssim = (next_p_ssim - self.cur_patch_ssim).detach().cpu().numpy()
        d_edge = (next_p_edge - self.cur_patch_edge).detach().cpu().numpy()
        net_psnr = (self.cur_patch_psnr - self.init_patch_psnr).detach().cpu().numpy()
        net_ssim = (self.cur_patch_ssim - self.init_patch_ssim).detach().cpu().numpy()
        steps_np = self.patch_steps.detach().cpu().numpy()

        for r in range(self.grid_size):
            for c in range(self.grid_size):
                if not active_np[r, c]:
                    continue
                aid = int(effective_arr[r, c])
                if aid == 0:
                    net_q = cfg.w_psnr * net_psnr[r, c] + cfg.w_ssim * net_ssim[r, c]
                    rew = (
                        cfg.stop_bonus_psnr * max(0.0, float(net_psnr[r, c]))
                        + cfg.stop_bonus_ssim * max(0.0, float(net_ssim[r, c]))
                        + (cfg.stop_clean_bonus if (steps_np[r, c] > 0 and net_q > 0.0) else 0.0)
                    )
                    patch_rewards[r, c] = float(rew)
                    self.active_mask[r, c] = False
                else:
                    rew = (
                        cfg.w_psnr * float(d_psnr[r, c])
                        + cfg.w_ssim * float(d_ssim[r, c])
                        - cfg.w_edge * float(d_edge[r, c])
                        - cfg.step_cost
                    )
                    patch_rewards[r, c] = float(rew)
                    self.patch_steps[r, c] += 1

        self.cur_patch_psnr = next_p_psnr
        self.cur_patch_ssim = next_p_ssim
        self.cur_patch_edge = next_p_edge
        self.step_count += 1

        terminated = not bool(self.active_mask.any().item())
        truncated = (not terminated) and (self.step_count >= self.max_steps)

        if terminated or truncated:
            self.cur_global_metrics = compute_slice_metrics(
                self.cur_img,
                self.target_img,
                target_metric_255=self.target_metric_255,
                target_grad=self.target_grad,
            )

        obs = self._build_observation()
        scalar_reward = float(patch_rewards.mean())
        info: Dict[str, Any] = {
            "slice_idx": self.cur_slice_idx,
            "patient_id": self.cur_entry.patient_id,
            "patient_type": self.cur_entry.patient_type,
            "dose_pct": self.cur_entry.dose_pct,
            "slice_name": self.cur_entry.slice_name,
            "patch_rewards": patch_rewards,
            "active_mask": self.active_mask.detach().cpu().numpy().copy(),
            "patch_steps": self.patch_steps.detach().cpu().numpy().copy(),
            "mean_patch_steps": float(self.patch_steps.float().mean().item()),
            "stopped_by_agent": terminated,
            "initial_metrics": dict(self.init_global_metrics),
            "final_metrics": dict(self.cur_global_metrics),
        }
        if terminated or truncated:
            info["action_grid_history"] = [g.copy() for g in self.action_grid_history]

        return obs, scalar_reward, terminated, truncated, info

    def _compute_patch_noise(self, metric_01: torch.Tensor) -> torch.Tensor:
        padded = F.pad(metric_01, (1, 1, 1, 1), mode="reflect")
        hp = F.conv2d(padded, self._lap_kernel).abs()
        cell = 512 // self.grid_size
        tiles = hp.unfold(2, cell, cell).unfold(3, cell, cell).contiguous().view(self.num_patches, -1)
        # Use median per 128x128 patch * 1.4826
        return (tiles.median(dim=1).values * 1.4826).view(self.grid_size, self.grid_size)

    def _build_observation(self) -> Dict[str, np.ndarray]:
        assert (
            self.cur_img is not None
            and self.init_img is not None
            and self.prev_metric_ds is not None
            and self.next_metric_ds is not None
            and self.active_mask is not None
            and self.patch_steps is not None
            and self.init_patch_noise is not None
            and self.patch_lung_frac is not None
            and self.patch_soft_frac is not None
        )

        soft_win = transfer_display_window(self.cur_img, HU_MIN, HU_MAX)
        metric_win = transfer_calculate_window(self.cur_img, HU_MIN, HU_MAX) / 255.0
        init_metric_win = transfer_calculate_window(self.init_img, HU_MIN, HU_MAX) / 255.0
        residual = torch.clamp(0.5 + (self.cur_img - self.init_img) / 0.15, 0.0, 1.0)
        grad_map = sobel_gradient_magnitude(metric_win)
        grad_vis = torch.clamp(grad_map / 0.15, 0.0, 1.0)

        ds_4 = F.interpolate(
            torch.cat([soft_win, metric_win, residual, grad_vis], dim=1),
            size=(self.obs_size, self.obs_size),
            mode="bilinear",
            align_corners=False,
        )
        active_map = F.interpolate(
            self.active_mask.float().view(1, 1, self.grid_size, self.grid_size),
            size=(self.obs_size, self.obs_size),
            mode="nearest",
        )
        stacked = torch.cat([ds_4, self.prev_metric_ds, self.next_metric_ds, active_map], dim=1)
        img_np = np.clip(stacked[0].detach().cpu().numpy(), 0.0, 1.0).astype(np.float32)

        # Per-patch 10x4x4 stats
        cell = 512 // self.grid_size
        noise_t = self._compute_patch_noise(metric_win)
        noise_ratio = noise_t / self.init_patch_noise

        soft_tiles = soft_win.unfold(2, cell, cell).unfold(3, cell, cell).contiguous().view(self.num_patches, -1)
        soft_std = soft_tiles.std(dim=1).view(self.grid_size, self.grid_size)

        mean_grad = F.avg_pool2d(grad_map, kernel_size=cell, stride=cell).view(self.grid_size, self.grid_size)
        max_grad = F.max_pool2d(grad_map, kernel_size=cell, stride=cell).view(self.grid_size, self.grid_size)

        rmse_in = torch.sqrt(
            F.avg_pool2d((metric_win - init_metric_win) ** 2, kernel_size=cell, stride=cell).clamp_min(0.0)
        ).view(self.grid_size, self.grid_size)

        stats_t = torch.stack(
            [
                torch.clamp(self.patch_steps.float() / 10.0, 0.0, 1.0),
                self.active_mask.float(),
                torch.clamp(noise_t * 10.0, 0.0, 5.0),
                torch.clamp(noise_ratio, 0.0, 5.0),
                torch.clamp(soft_std * 5.0, 0.0, 5.0),
                torch.clamp(mean_grad * 20.0, 0.0, 5.0),
                torch.clamp(max_grad * 5.0, 0.0, 5.0),
                self.patch_lung_frac,
                self.patch_soft_frac,
                torch.clamp(rmse_in * 10.0, 0.0, 5.0),
            ],
            dim=0,
        )
        stats_np = np.clip(stats_t.detach().cpu().numpy(), 0.0, 5.0).astype(np.float32)

        # Action mask: active patches allow all actions; stopped patches only allow STOP (0)
        active_flat = self.active_mask.view(-1).detach().cpu().numpy()
        mask = np.zeros((self.num_patches, self.num_actions), dtype=np.int8)
        mask[:, 0] = 1
        mask[active_flat, :] = 1

        return {"image": img_np, "patch_stats": stats_np, "action_mask": mask}

    def get_action_names(self) -> List[str]:
        return [s.name for s in self.action_specs]
