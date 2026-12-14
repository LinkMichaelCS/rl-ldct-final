"""Harmonized CT image quality metrics matching U-Net and CoreDiff protocol."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from data_loader import HU_MAX, HU_MIN

_PAPER_IMPL = Path(__file__).resolve().parents[1]
_COREDIFF_ROOT = _PAPER_IMPL / "CoreDiff"
if str(_COREDIFF_ROOT) not in sys.path:
    sys.path.insert(0, str(_COREDIFF_ROOT))

from utils.measure import compute_measure as corediff_compute_measure, create_window  # noqa: E402


METRIC_CUT_MIN = -1000.0
METRIC_CUT_MAX = 1000.0
SOFT_CUT_MIN = -160.0
SOFT_CUT_MAX = 240.0

_SOBEL_CACHE: Dict[Tuple[str, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}
_SSIM_WIN_CACHE: Dict[Tuple[str, torch.dtype], torch.Tensor] = {}


def transfer_calculate_window(
    img: torch.Tensor,
    hu_min: float = HU_MIN,
    hu_max: float = HU_MAX,
    metric_cut_min: float = METRIC_CUT_MIN,
    metric_cut_max: float = METRIC_CUT_MAX,
) -> torch.Tensor:
    """Map normalized [0, 1] tensors to CoreDiff-style 0..255 metric space."""
    img_hu = img * (hu_max - hu_min) + hu_min
    img_hu = torch.clamp(img_hu, min=metric_cut_min, max=metric_cut_max)
    return 255.0 * (img_hu - metric_cut_min) / (metric_cut_max - metric_cut_min)


def transfer_display_window(
    img: torch.Tensor,
    hu_min: float = HU_MIN,
    hu_max: float = HU_MAX,
    display_cut_min: float = SOFT_CUT_MIN,
    display_cut_max: float = SOFT_CUT_MAX,
) -> torch.Tensor:
    """Map normalized [0, 1] tensors to soft-tissue display window in [0, 1]."""
    img_hu = img * (hu_max - hu_min) + hu_min
    img_hu = torch.clamp(img_hu, min=display_cut_min, max=display_cut_max)
    return (img_hu - display_cut_min) / (display_cut_max - display_cut_min)


def _get_sobel_kernels(device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (str(device), dtype)
    if key not in _SOBEL_CACHE:
        kx = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            device=device,
            dtype=dtype,
        ).view(1, 1, 3, 3) / 8.0
        ky = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            device=device,
            dtype=dtype,
        ).view(1, 1, 3, 3) / 8.0
        _SOBEL_CACHE[key] = (kx, ky)
    return _SOBEL_CACHE[key]


def sobel_gradient_magnitude(img_4d: torch.Tensor) -> torch.Tensor:
    """Compute Sobel gradient magnitude on a (B, 1, H, W) tensor."""
    kx, ky = _get_sobel_kernels(img_4d.device, img_4d.dtype)
    padded = F.pad(img_4d, (1, 1, 1, 1), mode="reflect")
    gx = F.conv2d(padded, kx)
    gy = F.conv2d(padded, ky)
    return torch.sqrt(gx * gx + gy * gy + 1e-12)


def compute_edge_metrics(
    pred_metric_01: torch.Tensor,
    target_metric_01: torch.Tensor,
    target_grad: torch.Tensor | None = None,
) -> Tuple[float, float, torch.Tensor]:
    """
    Compute gradient-loss penalty (over-smoothing) and gradient retention ratio.

    Inputs are in [0, 1] scaled from [-1000, 1000] HU metric space, shape (1, 1, H, W).
    Returns (edge_loss, edge_retention_ratio, pred_grad_map).
    """
    if target_grad is None:
        target_grad = sobel_gradient_magnitude(target_metric_01)
    pred_grad = sobel_gradient_magnitude(pred_metric_01)
    # Penalize loss of gradient magnitude relative to NDCT (discourages over-smoothing).
    edge_loss = float(torch.clamp(target_grad - pred_grad, min=0.0).mean().item())
    target_mean = float(target_grad.mean().clamp_min(1e-8).item())
    retention = float(pred_grad.mean().item()) / target_mean
    return edge_loss, retention, pred_grad


def compute_slice_metrics(
    pred_norm: torch.Tensor,
    target_norm: torch.Tensor,
    target_metric_255: torch.Tensor | None = None,
    target_grad: torch.Tensor | None = None,
    use_official_corediff: bool = True,
) -> Dict[str, float]:
    """
    Compute PSNR, SSIM, RMSE (HU), and edge-preservation metrics for one (1, 1, H, W) slice.

    Matches U-Net/metrics_utils.py and CoreDiff/utils/measure.py exactly.
    """
    if pred_norm.ndim == 3:
        pred_norm = pred_norm.unsqueeze(0)
    if target_norm.ndim == 3:
        target_norm = target_norm.unsqueeze(0)

    if target_metric_255 is None:
        target_metric_255 = transfer_calculate_window(target_norm, HU_MIN, HU_MAX)
    pred_metric_255 = transfer_calculate_window(pred_norm.clamp(0.0, 1.0), HU_MIN, HU_MAX)

    data_range = (target_metric_255.max() - target_metric_255.min()).clamp_min(1e-8).item()
    if use_official_corediff:
        # Guard against zero-MSE exact equality edge case
        mse_val = float(((pred_metric_255 - target_metric_255) ** 2).mean().item())
        if mse_val < 1e-12:
            psnr = 80.0
            ssim = 1.0
            rmse = 0.0
        else:
            psnr, ssim, rmse = corediff_compute_measure(target_metric_255, pred_metric_255, data_range)
    else:
        raise ValueError("Only CoreDiff metric parity path is supported.")

    pred_m01 = pred_metric_255 / 255.0
    target_m01 = target_metric_255 / 255.0
    edge_loss, edge_retention, _ = compute_edge_metrics(pred_m01, target_m01, target_grad=target_grad)

    mse_norm = float(torch.mean((pred_norm.clamp(0.0, 1.0) - target_norm) ** 2).item())

    return {
        "psnr": float(psnr),
        "ssim": float(ssim),
        "rmse_hu": float(rmse),
        "mse_norm": mse_norm,
        "edge_loss": edge_loss,
        "edge_retention": edge_retention,
    }


def compute_patch_metrics_batch(
    pred_norm: torch.Tensor,
    target_metric_255: torch.Tensor,
    target_grad: torch.Tensor,
    grid_size: int = 4,
    struct_thresh: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute per-patch PSNR (fixed 255 range), SSIM, and Sobel edge_loss on GPU.

    When `struct_thresh > 0`, Sobel edge-loss is masked to strong anatomical structures
    (`target_grad >= struct_thresh`) so flat parenchymal NDCT photon noise is not protected.

    Args:
        pred_norm: (1, 1, 512, 512) tensor in [0, 1].
        target_metric_255: (1, 1, 512, 512) tensor in [0, 255].
        target_grad: (1, 1, 512, 512) Sobel gradient magnitude on [0, 1] metric target.
        grid_size: Grid partitions along height and width.
        struct_thresh: Minimum target Sobel gradient magnitude included in edge loss.
    Returns:
        (psnr_grid, ssim_grid, edge_loss_grid) each of shape (grid_size, grid_size).
    """
    h, w = pred_norm.shape[-2], pred_norm.shape[-1]
    ph, pw = h // grid_size, w // grid_size

    pred_255 = transfer_calculate_window(pred_norm.clamp(0.0, 1.0), HU_MIN, HU_MAX)
    pred_tiles = pred_255.unfold(2, ph, ph).unfold(3, pw, pw).contiguous().view(grid_size * grid_size, 1, ph, pw)
    tgt_tiles = target_metric_255.unfold(2, ph, ph).unfold(3, pw, pw).contiguous().view(grid_size * grid_size, 1, ph, pw)

    # Clamp MSE below 1e-3 (~0.25 HU RMSE) so pure-air background tiles stay bounded and stable.
    mse = ((pred_tiles - tgt_tiles) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-3)
    psnr = 10.0 * torch.log10((255.0 ** 2) / mse)

    # Vectorized 11x11 SSIM with fixed data_range=255.0
    key = (str(pred_tiles.device), pred_tiles.dtype)
    if key not in _SSIM_WIN_CACHE:
        _SSIM_WIN_CACHE[key] = create_window(11, 1).to(device=pred_tiles.device, dtype=pred_tiles.dtype)
    win = _SSIM_WIN_CACHE[key]
    mu1 = F.conv2d(pred_tiles, win, padding=5)
    mu2 = F.conv2d(tgt_tiles, win, padding=5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.conv2d(pred_tiles * pred_tiles, win, padding=5) - mu1_sq
    sigma2_sq = F.conv2d(tgt_tiles * tgt_tiles, win, padding=5) - mu2_sq
    sigma12 = F.conv2d(pred_tiles * tgt_tiles, win, padding=5) - mu1_mu2
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    ssim = ssim_map.mean(dim=(1, 2, 3))

    pred_grad = sobel_gradient_magnitude(pred_255 / 255.0)
    edge_diff = torch.clamp(target_grad - pred_grad, min=0.0)
    if struct_thresh > 0.0:
        edge_diff = edge_diff * (target_grad >= struct_thresh).float()
    edge_loss = F.avg_pool2d(edge_diff, kernel_size=(ph, pw), stride=(ph, pw)).view(-1)

    return (
        psnr.view(grid_size, grid_size),
        ssim.view(grid_size, grid_size),
        edge_loss.view(grid_size, grid_size),
    )
