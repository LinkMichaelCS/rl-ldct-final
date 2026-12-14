"""Compare Spatial 4x4 2.5D PPO against Global RL, U-Net, and CoreDiff and plot spatial overlays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

import _paths  # noqa: F401
from analyze_and_plot import (
    _load_run_artifacts,
    _pretty_label,
    build_master_table_and_stats,
    load_or_compute_unet_samples,
    plot_edge_pareto,
    plot_learning_curves,
    plot_method_comparison,
    plot_visual_trajectories,
)
from data_loader import HU_MAX, HU_MIN
from metrics import compute_slice_metrics, sobel_gradient_magnitude, transfer_calculate_window, transfer_display_window


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Spatial GxG 2.5D PPO vs Global RL & DL baselines")
    parser.add_argument("--runs_dir", type=str, default="runs")
    parser.add_argument("--out_dir", type=str, default="results")
    parser.add_argument("--split_key", type=str, default="test_35")
    parser.add_argument("--spatial_run", type=str, default="spatial_4x4_ppo_2p5d")
    parser.add_argument("--global_run", type=str, default="engineered_ppo_balanced")
    return parser.parse_args()


def plot_spatial_policy_overlays(
    spatial_data: Dict[str, Any],
    global_data: Dict[str, Any] | None,
    out_dir: Path,
    save_default_name: bool = True,
) -> None:
    """Plot GxG spatial action selection maps overlaid onto featured Chest & Liver slices."""
    trajs = spatial_data["summary"].get("saved_trajectories", [])
    if not trajs:
        return

    grid_size = int(spatial_data["config"].get("grid_size", 4))
    cell = 512 // grid_size
    action_names = spatial_data["config"]["action_names"]
    short_names = {
        "STOP": "STOP",
        "Gauss_Light": "G_L",
        "Gauss_Med": "G_M",
        "Median_3x3": "M_3",
        "Median_5x5": "M_5",
        "Bilateral_Mild": "B_1",
        "Bilateral_Med": "B_2",
        "Bilateral_Strong": "B_3",
        "NLM_Light": "N_L",
        "NLM_Med": "N_M",
        "Unsharp_Gentle": "U_G",
        "Bilateral_2p5D": "B2.5",
        "NLM_2p5D": "N2.5",
        "NLM_2p5D_Strong": "N2.5+",
    }

    cd_cache_path = out_dir / "corediff_samples.npz"
    cd_cache = np.load(cd_cache_path) if cd_cache_path.exists() else None

    target_set = {("C218", "slice_0066"), ("L273", "slice_0104")}
    featured: List[tuple[Dict[str, Any], Any, str]] = []
    sample_inputs: Dict[str, np.ndarray] = {}
    for tinfo in trajs:
        pid = tinfo["patient_id"]
        sname = tinfo["slice_name"]
        if (pid, sname) not in target_set:
            continue
        npz = np.load(spatial_data["eval_dir"] / tinfo["file"])
        key = f"{pid}_{sname}"
        sample_inputs[key] = npz["steps"][0]
        featured.append((tinfo, npz, key))

    unet_cache = load_or_compute_unet_samples(sample_inputs, out_dir)

    for tinfo, npz, key in featured:
        pid = tinfo["patient_id"]
        sname = tinfo["slice_name"]
        steps_arr = npz["steps"]  # (K+1, 512, 512)
        ndct = npz["ndct"]
        action_grids = npz["action_grids"]  # (K, G, G)
        patch_steps = npz["patch_steps"]    # (G, G)

        init_disp = transfer_display_window(torch.from_numpy(steps_arr[0]), HU_MIN, HU_MAX).numpy()
        final_disp = transfer_display_window(torch.from_numpy(steps_arr[-1]), HU_MIN, HU_MAX).numpy()
        ndct_disp = transfer_display_window(torch.from_numpy(ndct), HU_MIN, HU_MAX).numpy()
        ndct_t = torch.from_numpy(ndct).unsqueeze(0).unsqueeze(0)

        g_npz_path = global_data["eval_dir"] / f"traj_{pid}_{sname}.npz" if global_data is not None else None
        has_global = g_npz_path is not None and g_npz_path.exists()
        has_unet = key in unet_cache
        has_cd = cd_cache is not None and key in cd_cache
        ncols = 3 + int(has_global) + int(has_unet) + int(has_cd)
        fig, axes = plt.subplots(1, ncols, figsize=(3.4 * ncols, 4.0), dpi=180)

        # Panel 0: Input + GxG grid showing Step 0 actions + total steps
        axes[0].imshow(init_disp, cmap="gray", vmin=0.0, vmax=1.0)
        lw = 0.7 if grid_size <= 4 else (0.5 if grid_size <= 8 else 0.35)
        for g_line in range(cell, 512, cell):
            axes[0].axhline(g_line, color="cyan", linewidth=lw, alpha=0.65)
            axes[0].axvline(g_line, color="cyan", linewidth=lw, alpha=0.65)
        if len(action_grids) > 0:
            g0 = action_grids[0]
            for r in range(grid_size):
                for c in range(grid_size):
                    st_v = int(patch_steps[r, c])
                    sh = short_names.get(action_names[int(g0[r, c])], "?")
                    if grid_size <= 4:
                        lbl, fs = f"{sh}\n({st_v})", 7.5
                    elif grid_size <= 8:
                        lbl, fs = f"{sh}\n{st_v}", 5.0
                    else:
                        lbl, fs = f"{st_v}", 4.2
                    axes[0].text(
                        c * cell + cell / 2.0,
                        r * cell + cell / 2.0,
                        lbl,
                        ha="center",
                        va="center",
                        color="yellow",
                        fontsize=fs,
                        fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.08", facecolor="black", alpha=0.45, edgecolor="none"),
                    )
        im_m = tinfo["initial_metrics"]
        axes[0].set_title(
            f"Input + {grid_size}x{grid_size} Step Map\nPSNR {im_m['psnr']:.2f} | SSIM {im_m['ssim']:.3f}",
            fontsize=8.5,
        )
        axes[0].axis("off")

        col_idx = 1
        if has_global and g_npz_path is not None:
            g_npz = np.load(g_npz_path)
            g_final = g_npz["steps"][-1]
            g_disp = transfer_display_window(torch.from_numpy(g_final), HU_MIN, HU_MAX).numpy()
            gm = compute_slice_metrics(torch.from_numpy(g_final).unsqueeze(0).unsqueeze(0), ndct_t)
            axes[col_idx].imshow(g_disp, cmap="gray", vmin=0.0, vmax=1.0)
            axes[col_idx].set_title(f"Global PPO (w_edge=75)\nPSNR {gm['psnr']:.2f} | SSIM {gm['ssim']:.3f}", fontsize=8.5)
            axes[col_idx].axis("off")
            col_idx += 1

        fm_m = tinfo["final_metrics"]
        run_tag = "v2" if str(spatial_data["name"]).endswith("_v2") else "v1"
        axes[col_idx].imshow(final_disp, cmap="gray", vmin=0.0, vmax=1.0)
        axes[col_idx].set_title(
            f"Spatial {grid_size}x{grid_size} 2.5D PPO ({run_tag})\nPSNR {fm_m['psnr']:.2f} | SSIM {fm_m['ssim']:.3f}",
            fontsize=8.5,
        )
        axes[col_idx].axis("off")
        col_idx += 1

        if has_unet:
            uarr = unet_cache[key]
            u_disp = transfer_display_window(torch.from_numpy(uarr), HU_MIN, HU_MAX).numpy()
            um = compute_slice_metrics(torch.from_numpy(uarr).unsqueeze(0).unsqueeze(0), ndct_t)
            axes[col_idx].imshow(u_disp, cmap="gray", vmin=0.0, vmax=1.0)
            axes[col_idx].set_title(f"U-Net (Supervised)\nPSNR {um['psnr']:.2f} | SSIM {um['ssim']:.3f}", fontsize=8.5)
            axes[col_idx].axis("off")
            col_idx += 1

        if has_cd and cd_cache is not None:
            carr = cd_cache[key]
            c_disp = transfer_display_window(torch.from_numpy(carr), HU_MIN, HU_MAX).numpy()
            cm = compute_slice_metrics(torch.from_numpy(carr).unsqueeze(0).unsqueeze(0), ndct_t)
            axes[col_idx].imshow(c_disp, cmap="gray", vmin=0.0, vmax=1.0)
            axes[col_idx].set_title(f"CoreDiff (Diffusion)\nPSNR {cm['psnr']:.2f} | SSIM {cm['ssim']:.3f}", fontsize=8.5)
            axes[col_idx].axis("off")
            col_idx += 1

        axes[col_idx].imshow(ndct_disp, cmap="gray", vmin=0.0, vmax=1.0)
        axes[col_idx].set_title("NDCT (Target)\nReference", fontsize=8.5)
        axes[col_idx].axis("off")

        fig.suptitle(
            f"Spatial {grid_size}x{grid_size} ({run_tag}) Policy Map & Reconstruction: {pid} ({tinfo['patient_type']}) {sname}",
            fontsize=10.5,
            y=1.03,
        )
        plt.tight_layout()
        suffix = "_v2" if run_tag == "v2" else ""
        plt.savefig(out_dir / f"fig5_spatial_{grid_size}x{grid_size}{suffix}_overlay_{pid}_{sname}.png", bbox_inches="tight")
        if save_default_name:
            plt.savefig(out_dir / f"fig5_spatial_overlay_{pid}_{sname}.png", bbox_inches="tight")
        plt.close(fig)


def plot_spatial_zone_breakdown(
    spatial_data: Dict[str, Any],
    out_dir: Path,
    save_default_name: bool = True,
) -> None:
    """Plot action usage across interior vs border patches and Chest vs Liver."""
    zones = spatial_data["summary"].get("action_counts_by_zone", {})
    if not zones:
        return
    grid_size = int(spatial_data["config"].get("grid_size", 4))
    action_names = spatial_data["config"]["action_names"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=180)

    i_dict = zones.get("interior", zones.get("interior_4", {}))
    b_dict = zones.get("border", zones.get("border_12", {}))
    i_tot = max(1, sum(i_dict.values()))
    b_tot = max(1, sum(b_dict.values()))
    i_freq = [i_dict.get(a, 0) / i_tot for a in action_names]
    b_freq = [b_dict.get(a, 0) / b_tot for a in action_names]
    y = np.arange(len(action_names))

    n_int = (grid_size // 2) ** 2
    n_bdr = grid_size * grid_size - n_int
    axes[0].barh(y - 0.18, i_freq, height=0.35, label=f"Interior {n_int} Patches (Body Core)", color="#386cb0")
    axes[0].barh(y + 0.18, b_freq, height=0.35, label=f"Border {n_bdr} Patches (Periphery / Air)", color="#fdc086")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(action_names, fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Action Selection Fraction")
    axes[0].set_title(f"{grid_size}x{grid_size} Spatial Specialization: Interior vs. Border Patches")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="x", alpha=0.3)

    reg = spatial_data["summary"].get("action_counts_by_regime", {})
    c_tot = max(1, sum(reg.get("chest", {}).values()))
    l_tot = max(1, sum(reg.get("liver", {}).values()))
    c_freq = [reg.get("chest", {}).get(a, 0) / c_tot for a in action_names]
    l_freq = [reg.get("liver", {}).get(a, 0) / l_tot for a in action_names]
    axes[1].barh(y - 0.18, c_freq, height=0.35, label="Chest (10% dose)", color="#e41a1c", alpha=0.85)
    axes[1].barh(y + 0.18, l_freq, height=0.35, label="Liver (25% dose)", color="#377eb8", alpha=0.85)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(action_names, fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Action Selection Fraction")
    axes[1].set_title(f"{grid_size}x{grid_size} 2.5D Spatial PPO: Chest (10%) vs. Liver (25%)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    run_tag = "v2" if str(spatial_data["name"]).endswith("_v2") else "v1"
    suffix = "_v2" if run_tag == "v2" else ""
    plt.savefig(out_dir / f"fig6_spatial_{grid_size}x{grid_size}{suffix}_zone_breakdown.png", bbox_inches="tight")
    if save_default_name:
        plt.savefig(out_dir / "fig6_spatial_zone_breakdown.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)

    run_names = [
        "baseline_dqn",
        "engineered_dqn",
        "engineered_ppo",
        "engineered_ppo_balanced",
        "ablation_no_edge_ppo",
        "ablation_fixed4_ppo",
        "spatial_4x4_ppo_2p5d",
        "spatial_8x8_ppo_2p5d",
        "spatial_16x16_ppo_2p5d",
        "spatial_4x4_ppo_2p5d_v2",
        "spatial_8x8_ppo_2p5d_v2",
        "spatial_16x16_ppo_2p5d_v2",
    ]
    if args.spatial_run not in run_names:
        run_names.append(args.spatial_run)

    loaded: Dict[str, Dict[str, Any]] = {}
    for rname in run_names:
        item = _load_run_artifacts(runs_dir, rname, args.split_key)
        if item is not None:
            loaded[rname] = item
        else:
            print(f"[skip] missing {rname}")

    res = build_master_table_and_stats(loaded, out_dir, primary_run=args.spatial_run)
    plot_learning_curves(loaded, out_dir)
    plot_method_comparison(res["table_rows"], out_dir)
    plot_edge_pareto(loaded, out_dir)

    for sname in (
        "spatial_4x4_ppo_2p5d",
        "spatial_8x8_ppo_2p5d",
        "spatial_16x16_ppo_2p5d",
        "spatial_4x4_ppo_2p5d_v2",
        "spatial_8x8_ppo_2p5d_v2",
        "spatial_16x16_ppo_2p5d_v2",
    ):
        if sname in loaded:
            plot_spatial_policy_overlays(
                loaded[sname], loaded.get(args.global_run), out_dir, save_default_name=(sname == args.spatial_run)
            )
            plot_spatial_zone_breakdown(loaded[sname], out_dir, save_default_name=(sname == args.spatial_run))

    if args.global_run in loaded:
        plot_visual_trajectories(loaded[args.global_run], out_dir)
    if args.spatial_run in loaded:
        plot_qualitative_zoom_comparison(loaded[args.spatial_run], loaded.get(args.global_run), out_dir)
        plot_motivation_ldct_ndct_grid(loaded[args.spatial_run], out_dir)
        plot_env_channels_figure(loaded[args.spatial_run], out_dir)
    print(f"Updated master comparison, stats, and spatial figures in {out_dir}")


def plot_qualitative_zoom_comparison(
    spatial_data: Dict[str, Any],
    global_data: Dict[str, Any] | None,
    out_dir: Path,
) -> None:
    """Create dark-background qualitative figures with zoomed ROI crops matching slide style."""
    trajs = spatial_data["summary"].get("saved_trajectories", [])
    if not trajs:
        return

    roi_boxes = {
        ("C218", "slice_0066"): (135, 200, 275, 340),  # x1, y1, x2, y2 (liver parenchyma + pleural/rib edge + spine)
        ("L273", "slice_0104"): (110, 225, 255, 370),  # liver lobe + portal vessels + right kidney
    }
    featured = []
    sample_inputs: Dict[str, np.ndarray] = {}
    for tinfo in trajs:
        pid = tinfo["patient_id"]
        sname = tinfo["slice_name"]
        if (pid, sname) not in roi_boxes:
            continue
        npz = np.load(spatial_data["eval_dir"] / tinfo["file"])
        key = f"{pid}_{sname}"
        sample_inputs[key] = npz["steps"][0]
        featured.append((tinfo, npz, key, roi_boxes[(pid, sname)]))

    if not featured:
        return

    unet_cache = load_or_compute_unet_samples(sample_inputs, out_dir)
    cd_cache_path = out_dir / "corediff_samples.npz"
    cd_cache = np.load(cd_cache_path) if cd_cache_path.exists() else None
    grid_size = int(spatial_data["config"].get("grid_size", 4))
    run_tag = "v2" if str(spatial_data["name"]).endswith("_v2") else "v1"

    for tinfo, npz, key, (x1, y1, x2, y2) in featured:
        pid = tinfo["patient_id"]
        sname = tinfo["slice_name"]
        ndct = npz["ndct"]
        ndct_t = torch.from_numpy(ndct).unsqueeze(0).unsqueeze(0)

        columns: List[tuple[str, str, str, np.ndarray]] = []
        im_m = tinfo["initial_metrics"]
        columns.append(("LDCT (Low Dose)", f"PSNR {im_m['psnr']:.2f} | SSIM {im_m['ssim']:.3f}", "#ff6b6b", npz["steps"][0]))

        if global_data is not None:
            g_npz_path = global_data["eval_dir"] / f"traj_{pid}_{sname}.npz"
            if g_npz_path.exists():
                g_final = np.load(g_npz_path)["steps"][-1]
                gm = compute_slice_metrics(torch.from_numpy(g_final).unsqueeze(0).unsqueeze(0), ndct_t)
                columns.append(("Global PPO (w=75)", f"PSNR {gm['psnr']:.2f} | SSIM {gm['ssim']:.3f}", "#ffd54f", g_final))

        fm_m = tinfo["final_metrics"]
        columns.append((
            f"Spatial {grid_size}x{grid_size} ({run_tag})",
            f"PSNR {fm_m['psnr']:.2f} | SSIM {fm_m['ssim']:.3f}",
            "#00e5ff",
            npz["steps"][-1],
        ))

        if key in unet_cache:
            uarr = unet_cache[key]
            um = compute_slice_metrics(torch.from_numpy(uarr).unsqueeze(0).unsqueeze(0), ndct_t)
            columns.append(("U-Net", f"PSNR {um['psnr']:.2f} | SSIM {um['ssim']:.3f}", "#ff9800", uarr))

        if cd_cache is not None and key in cd_cache:
            carr = cd_cache[key]
            cm = compute_slice_metrics(torch.from_numpy(carr).unsqueeze(0).unsqueeze(0), ndct_t)
            columns.append(("CoreDiff", f"PSNR {cm['psnr']:.2f} | SSIM {cm['ssim']:.3f}", "#4caf50", carr))

        columns.append(("NDCT (Full Dose)", "Reference", "#29b6f6", ndct))

        ncols = len(columns)
        fig, axes = plt.subplots(2, ncols, figsize=(3.1 * ncols, 6.6), dpi=200, facecolor="#000000")
        for ci, (label, sublabel, color, arr) in enumerate(columns):
            disp = transfer_display_window(torch.from_numpy(arr), HU_MIN, HU_MAX).numpy()

            ax_top = axes[0, ci]
            ax_top.set_facecolor("#000000")
            ax_top.imshow(disp, cmap="gray", vmin=0.0, vmax=1.0)
            rect = mpatches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1, linewidth=1.6, edgecolor="#ffc107", facecolor="none"
            )
            ax_top.add_patch(rect)
            ax_top.set_title(f"{label}\n{sublabel}", fontsize=9.0, color=color, fontweight="bold", pad=6)
            ax_top.set_xticks([])
            ax_top.set_yticks([])
            for sp in ax_top.spines.values():
                sp.set_visible(False)

            ax_bot = axes[1, ci]
            ax_bot.set_facecolor("#000000")
            ax_bot.imshow(disp[y1:y2, x1:x2], cmap="gray", vmin=0.0, vmax=1.0)
            ax_bot.set_xticks([])
            ax_bot.set_yticks([])
            for sp in ax_bot.spines.values():
                sp.set_edgecolor("#ffc107")
                sp.set_linewidth(1.8)

        slice_title = sname.replace("_", " ").title()
        fig.suptitle(
            f"Qualitative Comparison: Patient {pid}, {slice_title}",
            fontsize=13,
            color="#ffffff",
            fontweight="bold",
            y=0.99,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(out_dir / f"fig7_qualitative_zoom_{pid}_{sname}.png", bbox_inches="tight", facecolor="#000000")
        plt.close(fig)


def plot_motivation_ldct_ndct_grid(
    spatial_data: Dict[str, Any],
    out_dir: Path,
) -> None:
    """Create a wide, uncropped 2x2 dark-background LDCT vs NDCT grid for Chest (C267) and Liver (L212)."""
    trajs = spatial_data["summary"].get("saved_trajectories", [])
    if not trajs:
        return

    by_key = {(t["patient_id"], t["slice_name"]): t for t in trajs}
    row_specs = [
        ("C218", "slice_0066", "Chest (1/10 Dose)", "Patient C218, Slice 0066"),
        ("L273", "slice_0104", "Liver (1/4 Dose)", "Patient L273, Slice 0104"),
    ]
    if not all((pid, sname) in by_key for pid, sname, _, _ in row_specs):
        return

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(12.2, 7.8),
        dpi=220,
        facecolor="#000000",
        gridspec_kw={"width_ratios": [0.78, 1.0, 1.0], "wspace": 0.08, "hspace": 0.12},
    )
    col_titles = [
        ("LDCT (Low Dose)", "#ff6b6b"),
        ("NDCT (Full Dose)", "#29b6f6"),
    ]

    for ri, (pid, sname, dose_lbl, pat_lbl) in enumerate(row_specs):
        ax_lbl = axes[ri, 0]
        ax_lbl.set_facecolor("#000000")
        ax_lbl.axis("off")
        ax_lbl.text(
            0.92,
            0.54,
            dose_lbl,
            ha="right",
            va="bottom",
            fontsize=14.0,
            color="#ffffff",
            fontweight="bold",
            transform=ax_lbl.transAxes,
        )
        ax_lbl.text(
            0.92,
            0.46,
            pat_lbl,
            ha="right",
            va="top",
            fontsize=11.0,
            color="#cccccc",
            transform=ax_lbl.transAxes,
        )

        npz = np.load(spatial_data["eval_dir"] / by_key[(pid, sname)]["file"])
        imgs = [npz["steps"][0], npz["ndct"]]
        for ci, (arr, (title, color)) in enumerate(zip(imgs, col_titles), start=1):
            ax = axes[ri, ci]
            ax.set_facecolor("#000000")
            disp = transfer_display_window(torch.from_numpy(arr), HU_MIN, HU_MAX).numpy()
            ax.imshow(disp, cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#444444")
                sp.set_linewidth(1.0)
            if ri == 0:
                ax.set_title(title, fontsize=14.0, color=color, fontweight="bold", pad=12)

    fig.savefig(
        out_dir / "fig0_motivation_ldct_ndct_2x2.png",
        bbox_inches="tight",
        pad_inches=0.35,
        facecolor="#000000",
    )
    plt.close(fig)


def plot_env_channels_figure(
    spatial_data: Dict[str, Any],
    out_dir: Path,
) -> None:
    """Visualize Raw vs. Engineered 4-channel state + Spatial 16x16 map on C218_slice_0066."""
    trajs = spatial_data["summary"].get("saved_trajectories", [])
    tinfo = next((t for t in trajs if t["patient_id"] == "C218" and t["slice_name"] == "slice_0066"), None)
    if tinfo is None:
        return

    npz = np.load(spatial_data["eval_dir"] / tinfo["file"])
    steps_arr = npz["steps"]
    i0 = torch.from_numpy(steps_arr[0]).unsqueeze(0).unsqueeze(0).float()
    i1 = torch.from_numpy(steps_arr[min(1, len(steps_arr) - 1)]).unsqueeze(0).unsqueeze(0).float()

    soft_win = transfer_display_window(i1, HU_MIN, HU_MAX)[0, 0].numpy()
    metric_win_t = transfer_calculate_window(i1, HU_MIN, HU_MAX) / 255.0
    metric_win = metric_win_t[0, 0].numpy()
    residual = torch.clamp(0.5 + (i1 - i0) / 0.15, 0.0, 1.0)[0, 0].numpy()
    grad_vis = torch.clamp(sobel_gradient_magnitude(metric_win_t) / 0.15, 0.0, 1.0)[0, 0].numpy()
    raw_disp = np.clip(steps_arr[0], 0.0, 1.0)
    grid_base = transfer_display_window(i0, HU_MIN, HU_MAX)[0, 0].numpy()

    grid_size = int(spatial_data["config"].get("grid_size", 16))
    cell = 512 // grid_size
    patch_steps = npz["patch_steps"]

    panels = [
        ("Raw Input I_0\n[-1024, 3072] HU", raw_disp, "gray", "#f44336", False),
        ("Ch 0: Soft Window\n[-160, 240] HU", soft_win, "gray", "#ffc107", False),
        ("Ch 1: Metric Window\n[-1000, 1000] HU", metric_win, "gray", "#ffc107", False),
        ("Ch 2: Residual\n0.5 + (I_1 - I_0) / 0.15", residual, "coolwarm", "#ffc107", False),
        ("Ch 3: Sobel Edges\n|grad(I_1)| / 0.15", grad_vis, "inferno", "#ffc107", False),
        (f"{grid_size}x{grid_size} Spatial Heads\nSteps Before STOP", grid_base, "gray", "#00bcd4", True),
    ]

    fig, axes = plt.subplots(1, len(panels), figsize=(15.5, 3.0), dpi=200, facecolor="#000000")
    for ax, (title, arr, cmap, color, draw_grid) in zip(axes, panels):
        ax.set_facecolor("#000000")
        ax.imshow(arr, cmap=cmap, vmin=0.0, vmax=1.0)
        if draw_grid:
            for g_line in range(cell, 512, cell):
                ax.axhline(g_line, color="#00bcd4", linewidth=0.4, alpha=0.65)
                ax.axvline(g_line, color="#00bcd4", linewidth=0.4, alpha=0.65)
            for r in range(grid_size):
                for c in range(grid_size):
                    ax.text(
                        c * cell + cell / 2.0,
                        r * cell + cell / 2.0,
                        f"{int(patch_steps[r, c])}",
                        ha="center",
                        va="center",
                        color="yellow",
                        fontsize=3.8,
                        fontweight="bold",
                    )
        ax.set_title(title, fontsize=9.5, color=color, fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#444444")
            sp.set_linewidth(0.8)

    plt.tight_layout()
    fig.savefig(
        out_dir / "fig0b_env_channels_C218_slice_0066.png",
        bbox_inches="tight",
        pad_inches=0.18,
        facecolor="#000000",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
