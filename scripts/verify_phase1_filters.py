"""Verify data_loader, float32 filter parity, and inspect real Chest/Liver filter responses."""

from __future__ import annotations

import time

import cv2
import numpy as np
import torch

import _paths  # noqa: F401
from data_loader import LDCTSliceStore
from filters import DEFAULT_ACTION_SPECS, apply_filter_action, estimate_noise_mad
from metrics import compute_slice_metrics, transfer_calculate_window


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running filter verification on device: {device}")

    # Load 1 chest and 1 liver patient from train_30 for quick calibration
    store = LDCTSliceStore(split_key="train_30", preload=False, max_slices_per_patient=2, patient_subset=["C004", "L049"])
    print("Sample slice store summary:", store.summary())

    # 1. Parity check vs OpenCV float32 (Gaussian & Bilateral)
    ldct0, ndct0, entry0 = store.get_pair(0)
    img_np = ldct0[0].numpy()
    img_t = ldct0.unsqueeze(0).to(device)

    cv_gauss = cv2.GaussianBlur(img_np, (5, 5), 1.0, borderType=cv2.BORDER_REFLECT)
    pt_gauss = apply_filter_action(img_t, 2)[0, 0].cpu().numpy()
    print(f"Gaussian 5x5 max |PyTorch - OpenCV| diff: {np.max(np.abs(cv_gauss - pt_gauss)):.6f}")

    cv_bil = cv2.bilateralFilter(img_np, 5, 0.015, 1.5, borderType=cv2.BORDER_REFLECT)
    pt_bil = apply_filter_action(img_t, 5)[0, 0].cpu().numpy()
    print(f"Bilateral d=5 max |PyTorch - OpenCV| diff: {np.max(np.abs(cv_bil - pt_bil)):.6f}")

    # 2. Measure filter effects & timings on Chest and Liver slices
    for idx in range(len(store)):
        ldct, ndct, entry = store.get_pair(idx)
        ldct_d = ldct.unsqueeze(0).to(device)
        ndct_d = ndct.unsqueeze(0).to(device)
        m0 = compute_slice_metrics(ldct_d, ndct_d)
        noise0 = estimate_noise_mad(transfer_calculate_window(ldct_d) / 255.0)
        print(
            f"\n--- {entry.patient_id} ({entry.patient_type}, {entry.dose_pct}%) {entry.slice_name} | "
            f"Input PSNR={m0['psnr']:.3f}, SSIM={m0['ssim']:.4f}, RMSE={m0['rmse_hu']:.2f} HU, MAD_noise={noise0:.5f} ---"
        )
        for spec in DEFAULT_ACTION_SPECS:
            t0 = time.perf_counter()
            out = apply_filter_action(ldct_d, spec.action_id)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            m = compute_slice_metrics(out, ndct_d)
            d_psnr = m["psnr"] - m0["psnr"]
            d_ssim = m["ssim"] - m0["ssim"]
            d_edge = m["edge_loss"] - m0["edge_loss"]
            print(
                f"  [{spec.action_id:2d}] {spec.name:<16} | PSNR={m['psnr']:.3f} ({d_psnr:+.3f}) | "
                f"SSIM={m['ssim']:.4f} ({d_ssim:+.4f}) | EdgeRet={m['edge_retention']:.3f} | "
                f"dEdgeLoss={d_edge:+.5f} | {dt_ms:.1f} ms"
            )


if __name__ == "__main__":
    main()
