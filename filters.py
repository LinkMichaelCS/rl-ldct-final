"""Vectorized float32 classical CT filter bank implemented in PyTorch."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class FilterActionSpec:
    """Definition of one discrete interpretable action."""

    action_id: int
    name: str
    family: str  # "stop", "gaussian", "median", "bilateral", "nlm", "unsharp"
    description: str
    params: Dict[str, float]


# Calibrated in normalized [0, 1] space over [-1024, 3072] HU (range = 4096 HU).
# Note: 0.01 in [0, 1] corresponds to ~41 HU; 0.025 corresponds to ~102 HU.
DEFAULT_ACTION_SPECS: List[FilterActionSpec] = [
    FilterActionSpec(0, "STOP", "stop", "Terminate denoising episode", {}),
    FilterActionSpec(
        1, "Gauss_Light", "gaussian", "Gaussian 3x3 (sigma=0.6)", {"ksize": 3, "sigma": 0.6}
    ),
    FilterActionSpec(
        2, "Gauss_Med", "gaussian", "Gaussian 5x5 (sigma=1.0)", {"ksize": 5, "sigma": 1.0}
    ),
    FilterActionSpec(
        3, "Median_3x3", "median", "Median 3x3", {"ksize": 3}
    ),
    FilterActionSpec(
        4, "Median_5x5", "median", "Median 5x5", {"ksize": 5}
    ),
    FilterActionSpec(
        5,
        "Bilateral_Mild",
        "bilateral",
        "Bilateral d=5 (sigma_c=0.015 [~61 HU], sigma_s=1.5)",
        {"ksize": 5, "sigma_color": 0.015, "sigma_space": 1.5},
    ),
    FilterActionSpec(
        6,
        "Bilateral_Med",
        "bilateral",
        "Bilateral d=7 (sigma_c=0.025 [~102 HU], sigma_s=2.0)",
        {"ksize": 7, "sigma_color": 0.025, "sigma_space": 2.0},
    ),
    FilterActionSpec(
        7,
        "Bilateral_Strong",
        "bilateral",
        "Bilateral d=7 (sigma_c=0.045 [~184 HU], sigma_s=2.5)",
        {"ksize": 7, "sigma_color": 0.045, "sigma_space": 2.5},
    ),
    FilterActionSpec(
        8,
        "NLM_Light",
        "nlm",
        "Float32 NLM (patch=5x5, search=11x11, h=0.015 [~61 HU])",
        {"patch_radius": 2, "search_radius": 5, "h": 0.015},
    ),
    FilterActionSpec(
        9,
        "NLM_Med",
        "nlm",
        "Float32 NLM (patch=5x5, search=11x11, h=0.028 [~115 HU])",
        {"patch_radius": 2, "search_radius": 5, "h": 0.028},
    ),
    FilterActionSpec(
        10,
        "Unsharp_Mild",
        "unsharp",
        "Unsharp mask (sigma=1.0, amount=0.35)",
        {"ksize": 5, "sigma": 1.0, "amount": 0.35},
    ),
]


CONTEXT_ACTION_SPECS: List[FilterActionSpec] = [
    *DEFAULT_ACTION_SPECS[:10],
    FilterActionSpec(
        10,
        "Unsharp_Gentle",
        "unsharp",
        "Gentle unsharp mask (sigma=1.0, amount=0.20)",
        {"ksize": 5, "sigma": 1.0, "amount": 0.20},
    ),
    FilterActionSpec(
        11,
        "Bilateral_2p5D",
        "bilateral_2p5d",
        "2.5D Bilateral across [z-1, z, z+1] (d=5, sigma_c=0.020, sigma_s=1.5, sigma_z=1.0)",
        {"ksize": 5, "sigma_color": 0.020, "sigma_space": 1.5, "sigma_z": 1.0},
    ),
    FilterActionSpec(
        12,
        "NLM_2p5D",
        "nlm_2p5d",
        "2.5D NLM across [z-1, z, z+1] (patch=5x5, search=7x7, h=0.020, z_w=0.75)",
        {"patch_radius": 2, "search_radius": 3, "h": 0.020, "z_weight": 0.75},
    ),
]

CONTEXT_ACTION_SPECS_V2: List[FilterActionSpec] = [
    *CONTEXT_ACTION_SPECS,
    FilterActionSpec(
        13,
        "NLM_2p5D_Strong",
        "nlm_2p5d",
        "Stronger 2.5D NLM across [z-1, z, z+1] (patch=5x5, search=7x7, h=0.030, z_w=0.75)",
        {"patch_radius": 2, "search_radius": 3, "h": 0.030, "z_weight": 0.75},
    ),
]


def get_context_action_specs(action_set: str = "v1") -> List[FilterActionSpec]:
    """Return 2.5D spatial action specifications for 'v1' (13 actions) or 'v2' (14 actions)."""
    if action_set == "v1":
        return list(CONTEXT_ACTION_SPECS)
    if action_set == "v2":
        return list(CONTEXT_ACTION_SPECS_V2)
    raise ValueError(f"Unknown action_set: {action_set}")


_KERNEL_CACHE: Dict[Tuple, torch.Tensor] = {}


def _gaussian_1d(ksize: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = ("gauss1d", ksize, float(sigma), str(device), dtype)
    if key not in _KERNEL_CACHE:
        coords = torch.arange(ksize, device=device, dtype=dtype) - (ksize - 1) / 2.0
        k = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
        k = k / k.sum()
        _KERNEL_CACHE[key] = k
    return _KERNEL_CACHE[key]


def gaussian_filter(img: torch.Tensor, ksize: int = 3, sigma: float = 0.6) -> torch.Tensor:
    """Separable float32 Gaussian blur on (B, 1, H, W) tensor."""
    pad = ksize // 2
    k1d = _gaussian_1d(ksize, sigma, img.device, img.dtype)
    kx = k1d.view(1, 1, 1, ksize)
    ky = k1d.view(1, 1, ksize, 1)
    out = F.pad(img, (pad, pad, 0, 0), mode="reflect")
    out = F.conv2d(out, kx)
    out = F.pad(out, (0, 0, pad, pad), mode="reflect")
    out = F.conv2d(out, ky)
    return out.clamp(0.0, 1.0)


def median_filter(img: torch.Tensor, ksize: int = 3) -> torch.Tensor:
    """Exact float32 2D median filter on (B, 1, H, W) tensor."""
    b, c, h, w = img.shape
    pad = ksize // 2
    padded = F.pad(img, (pad, pad, pad, pad), mode="reflect")
    patches = F.unfold(padded, kernel_size=ksize)  # (B, c*k*k, H*W)
    patches = patches.view(b, c, ksize * ksize, h, w)
    return patches.median(dim=2).values.clamp(0.0, 1.0)


def bilateral_filter(
    img: torch.Tensor,
    ksize: int = 5,
    sigma_color: float = 0.02,
    sigma_space: float = 1.5,
) -> torch.Tensor:
    """Exact float32 bilateral filter on (B, 1, H, W) tensor without 8-bit quantization."""
    b, c, h, w = img.shape
    r = ksize // 2
    padded = F.pad(img, (r, r, r, r), mode="reflect")
    inv_2sc2 = -0.5 / (sigma_color * sigma_color)
    inv_2ss2 = -0.5 / (sigma_space * sigma_space)

    num = torch.zeros_like(img)
    den = torch.zeros_like(img)

    for dy in range(-r, r + 1):
        y0 = r + dy
        for dx in range(-r, r + 1):
            x0 = r + dx
            spatial_w = math.exp((dx * dx + dy * dy) * inv_2ss2)
            shifted = padded[:, :, y0 : y0 + h, x0 : x0 + w]
            diff = shifted - img
            range_w = torch.exp((diff * diff) * inv_2sc2)
            weight = spatial_w * range_w
            num.add_(weight * shifted)
            den.add_(weight)

    return (num / den.clamp_min(1e-12)).clamp(0.0, 1.0)


def nlm_filter(
    img: torch.Tensor,
    patch_radius: int = 2,
    search_radius: int = 5,
    h_param: float = 0.02,
) -> torch.Tensor:
    """
    Fast float32 Non-Local Means on (B, 1, H, W) using Darbon's separable patch-sum trick.

    Exploits offset symmetry (+d and -d) to halve shift passes while remaining exact float32.
    """
    b, c, height, width = img.shape
    psize = 2 * patch_radius + 1
    inv_h2 = -1.0 / (h_param * h_param)

    padded = F.pad(img, (search_radius, search_radius, search_radius, search_radius), mode="reflect")
    num = torch.zeros_like(img)
    den = torch.zeros_like(img)
    max_w = torch.zeros_like(img)

    # Accumulate symmetric offset pairs (dx, dy) and (-dx, -dy)
    for dy in range(0, search_radius + 1):
        dx_start = 1 if dy == 0 else -search_radius
        for dx in range(dx_start, search_radius + 1):
            shifted_pos = padded[
                :,
                :,
                search_radius + dy : search_radius + dy + height,
                search_radius + dx : search_radius + dx + width,
            ]
            sq_diff = (img - shifted_pos) ** 2
            # Mean squared difference over psize x psize patch
            sq_pad = F.pad(sq_diff, (patch_radius, patch_radius, patch_radius, patch_radius), mode="reflect")
            patch_d2 = F.avg_pool2d(sq_pad, kernel_size=psize, stride=1)

            w_pos = torch.exp(patch_d2 * inv_h2)
            num.add_(w_pos * shifted_pos)
            den.add_(w_pos)
            max_w = torch.maximum(max_w, w_pos)

            # Symmetric partner (-dx, -dy): patch distance around p - d equals patch_d2 shifted by (-dx, -dy)
            shifted_neg = padded[
                :,
                :,
                search_radius - dy : search_radius - dy + height,
                search_radius - dx : search_radius - dx + width,
            ]
            d2_pad = F.pad(patch_d2, (search_radius, search_radius, search_radius, search_radius), mode="reflect")
            patch_d2_neg = d2_pad[
                :,
                :,
                search_radius - dy : search_radius - dy + height,
                search_radius - dx : search_radius - dx + width,
            ]
            w_neg = torch.exp(patch_d2_neg * inv_h2)
            num.add_(w_neg * shifted_neg)
            den.add_(w_neg)
            max_w = torch.maximum(max_w, w_neg)

    # Center pixel gets weight = max(other weights) clamped below 1e-4 to match standard NLM
    self_w = max_w.clamp_min(1e-4)
    num.add_(self_w * img)
    den.add_(self_w)
    return (num / den.clamp_min(1e-12)).clamp(0.0, 1.0)


def unsharp_mask_filter(img: torch.Tensor, ksize: int = 5, sigma: float = 1.0, amount: float = 0.35) -> torch.Tensor:
    """Mild float32 unsharp mask detail enhancement."""
    blurred = gaussian_filter(img, ksize=ksize, sigma=sigma)
    return (img + amount * (img - blurred)).clamp(0.0, 1.0)


def bilateral_2p5d_filter(
    cur_img: torch.Tensor,
    prev_img: torch.Tensor,
    next_img: torch.Tensor,
    ksize: int = 5,
    sigma_color: float = 0.020,
    sigma_space: float = 1.5,
    sigma_z: float = 1.0,
) -> torch.Tensor:
    """2.5D float32 bilateral filter combining [z-1, z, z+1] with range edge-gating."""
    _, _, h, w = cur_img.shape
    r = ksize // 2
    inv_2sc2 = -0.5 / (sigma_color * sigma_color)
    inv_2ss2 = -0.5 / (sigma_space * sigma_space)
    inv_2sz2 = -0.5 / (sigma_z * sigma_z)

    num = torch.zeros_like(cur_img)
    den = torch.zeros_like(cur_img)
    slices_z = [(-1, prev_img), (0, cur_img), (1, next_img)]

    for dz, src in slices_z:
        z_w = math.exp((dz * dz) * inv_2sz2)
        padded = F.pad(src, (r, r, r, r), mode="reflect")
        for dy in range(-r, r + 1):
            y0 = r + dy
            for dx in range(-r, r + 1):
                x0 = r + dx
                spatial_w = z_w * math.exp((dx * dx + dy * dy) * inv_2ss2)
                shifted = padded[:, :, y0 : y0 + h, x0 : x0 + w]
                diff = shifted - cur_img
                range_w = torch.exp((diff * diff) * inv_2sc2)
                weight = spatial_w * range_w
                num.add_(weight * shifted)
                den.add_(weight)

    return (num / den.clamp_min(1e-12)).clamp(0.0, 1.0)


def nlm_2p5d_filter(
    cur_img: torch.Tensor,
    prev_img: torch.Tensor,
    next_img: torch.Tensor,
    patch_radius: int = 2,
    search_radius: int = 3,
    h_param: float = 0.020,
    z_weight: float = 0.75,
) -> torch.Tensor:
    """2.5D float32 Non-Local Means pooling similar patches across [z-1, z, z+1]."""
    _, _, height, width = cur_img.shape
    psize = 2 * patch_radius + 1
    inv_h2 = -1.0 / (h_param * h_param)

    padded_cur = F.pad(cur_img, (search_radius, search_radius, search_radius, search_radius), mode="reflect")
    num = torch.zeros_like(cur_img)
    den = torch.zeros_like(cur_img)
    max_w = torch.zeros_like(cur_img)

    # In-plane symmetric search
    for dy in range(0, search_radius + 1):
        dx_start = 1 if dy == 0 else -search_radius
        for dx in range(dx_start, search_radius + 1):
            shifted_pos = padded_cur[
                :,
                :,
                search_radius + dy : search_radius + dy + height,
                search_radius + dx : search_radius + dx + width,
            ]
            sq_diff = (cur_img - shifted_pos) ** 2
            sq_pad = F.pad(sq_diff, (patch_radius, patch_radius, patch_radius, patch_radius), mode="reflect")
            patch_d2 = F.avg_pool2d(sq_pad, kernel_size=psize, stride=1)

            w_pos = torch.exp(patch_d2 * inv_h2)
            num.add_(w_pos * shifted_pos)
            den.add_(w_pos)
            max_w = torch.maximum(max_w, w_pos)

            shifted_neg = padded_cur[
                :,
                :,
                search_radius - dy : search_radius - dy + height,
                search_radius - dx : search_radius - dx + width,
            ]
            d2_pad = F.pad(patch_d2, (search_radius, search_radius, search_radius, search_radius), mode="reflect")
            patch_d2_neg = d2_pad[
                :,
                :,
                search_radius - dy : search_radius - dy + height,
                search_radius - dx : search_radius - dx + width,
            ]
            w_neg = torch.exp(patch_d2_neg * inv_h2)
            num.add_(w_neg * shifted_neg)
            den.add_(w_neg)
            max_w = torch.maximum(max_w, w_neg)

    # Adjacent-slice search (z-1 and z+1)
    for neighbor in (prev_img, next_img):
        padded_nb = F.pad(neighbor, (search_radius, search_radius, search_radius, search_radius), mode="reflect")
        for dy in range(-search_radius, search_radius + 1):
            y0 = search_radius + dy
            for dx in range(-search_radius, search_radius + 1):
                x0 = search_radius + dx
                shifted_nb = padded_nb[:, :, y0 : y0 + height, x0 : x0 + width]
                sq_diff = (cur_img - shifted_nb) ** 2
                sq_pad = F.pad(sq_diff, (patch_radius, patch_radius, patch_radius, patch_radius), mode="reflect")
                patch_d2 = F.avg_pool2d(sq_pad, kernel_size=psize, stride=1)
                w_nb = z_weight * torch.exp(patch_d2 * inv_h2)
                num.add_(w_nb * shifted_nb)
                den.add_(w_nb)
                max_w = torch.maximum(max_w, w_nb)

    self_w = max_w.clamp_min(1e-4)
    num.add_(self_w * cur_img)
    den.add_(self_w)
    return (num / den.clamp_min(1e-12)).clamp(0.0, 1.0)


def apply_filter_action(
    img: torch.Tensor,
    action_id: int,
    action_specs: List[FilterActionSpec] = DEFAULT_ACTION_SPECS,
    context_imgs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply a discrete filter action to a (1, 1, H, W) or (B, 1, H, W) tensor."""
    added_batch = False
    if img.ndim == 3:
        img = img.unsqueeze(0)
        added_batch = True

    spec = action_specs[action_id]
    p = spec.params
    if spec.family == "stop":
        out = img.clone()
    elif spec.family == "gaussian":
        out = gaussian_filter(img, ksize=int(p["ksize"]), sigma=float(p["sigma"]))
    elif spec.family == "median":
        out = median_filter(img, ksize=int(p["ksize"]))
    elif spec.family == "bilateral":
        out = bilateral_filter(
            img,
            ksize=int(p["ksize"]),
            sigma_color=float(p["sigma_color"]),
            sigma_space=float(p["sigma_space"]),
        )
    elif spec.family == "nlm":
        out = nlm_filter(
            img,
            patch_radius=int(p["patch_radius"]),
            search_radius=int(p["search_radius"]),
            h_param=float(p["h"]),
        )
    elif spec.family == "unsharp":
        out = unsharp_mask_filter(
            img,
            ksize=int(p["ksize"]),
            sigma=float(p["sigma"]),
            amount=float(p["amount"]),
        )
    elif spec.family == "bilateral_2p5d":
        if context_imgs is None:
            raise ValueError("context_imgs [prev, next] required for bilateral_2p5d")
        prev_img = context_imgs[:, 0:1] if context_imgs.ndim == 4 else context_imgs[0:1].unsqueeze(0)
        next_img = context_imgs[:, 1:2] if context_imgs.ndim == 4 else context_imgs[1:2].unsqueeze(0)
        out = bilateral_2p5d_filter(
            img,
            prev_img,
            next_img,
            ksize=int(p["ksize"]),
            sigma_color=float(p["sigma_color"]),
            sigma_space=float(p["sigma_space"]),
            sigma_z=float(p["sigma_z"]),
        )
    elif spec.family == "nlm_2p5d":
        if context_imgs is None:
            raise ValueError("context_imgs [prev, next] required for nlm_2p5d")
        prev_img = context_imgs[:, 0:1] if context_imgs.ndim == 4 else context_imgs[0:1].unsqueeze(0)
        next_img = context_imgs[:, 1:2] if context_imgs.ndim == 4 else context_imgs[1:2].unsqueeze(0)
        out = nlm_2p5d_filter(
            img,
            prev_img,
            next_img,
            patch_radius=int(p["patch_radius"]),
            search_radius=int(p["search_radius"]),
            h_param=float(p["h"]),
            z_weight=float(p["z_weight"]),
        )
    else:
        raise ValueError(f"Unknown filter family: {spec.family}")

    return out.squeeze(0) if added_batch else out


def estimate_noise_mad(img: torch.Tensor) -> float:
    """
    Estimate high-frequency noise sigma using a 3x3 Laplacian high-pass MAD estimator.

    Operates on metric-windowed [0, 1] (or normalized [0, 1]) (1, 1, H, W) tensor.
    """
    if img.ndim == 3:
        img = img.unsqueeze(0)
    lap_k = torch.tensor(
        [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]],
        device=img.device,
        dtype=img.dtype,
    ).view(1, 1, 3, 3) / 6.0
    padded = F.pad(img, (1, 1, 1, 1), mode="reflect")
    hp = F.conv2d(padded, lap_k).abs()
    # Focus on body interior (exclude background air near -1024 HU)
    mask = img > 0.05
    if mask.sum() > 256:
        vals = hp[mask]
    else:
        vals = hp.flatten()
    return float(vals.median().item() * 1.4826)
