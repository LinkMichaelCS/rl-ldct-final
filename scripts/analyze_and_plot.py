"""Generate master tables, paired statistical tests, and rubric/interpretability figures."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import _paths  # noqa: F401
from data_loader import HU_MAX, HU_MIN
from evaluate import _paired_ttest, _wilcoxon_signed_rank
from metrics import compute_slice_metrics, transfer_display_window


_PAPER_IMPL = Path(__file__).resolve().parents[2]
_UNET_METRICS = _PAPER_IMPL / "U-Net" / "metrics"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze RL runs and generate plots")
    parser.add_argument("--runs_dir", type=str, default="runs")
    parser.add_argument("--out_dir", type=str, default="results")
    parser.add_argument("--split_key", type=str, default="test_35")
    parser.add_argument(
        "--runs",
        nargs="+",
        default=[
            "baseline_dqn",
            "engineered_dqn",
            "engineered_ppo",
            "engineered_ppo_balanced",
            "ablation_no_edge_ppo",
            "ablation_fixed4_ppo",
        ],
    )
    parser.add_argument("--primary_run", type=str, default="engineered_ppo_balanced")
    parser.add_argument("--include_dl_visuals", action="store_true")
    return parser.parse_args()


def _load_csv_rows(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_run_artifacts(runs_dir: Path, run_name: str, split_key: str) -> Optional[Dict[str, Any]]:
    rdir = runs_dir / run_name
    eval_dir = rdir / f"eval_{split_key}"
    if not (eval_dir / "summary.json").exists():
        return None
    with open(eval_dir / "summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(rdir / "config.json", "r", encoding="utf-8") as f:
        config = json.load(f)
    return {
        "name": run_name,
        "dir": rdir,
        "eval_dir": eval_dir,
        "summary": summary,
        "config": config,
        "val_log": _load_csv_rows(rdir / "val_log.csv") if (rdir / "val_log.csv").exists() else [],
        "train_log": _load_csv_rows(rdir / "train_log.csv") if (rdir / "train_log.csv").exists() else [],
        "patient_rows": _load_csv_rows(eval_dir / "patient_results.csv"),
        "slice_rows": _load_csv_rows(eval_dir / "slice_results.csv"),
    }


def _pretty_label(name: str) -> str:
    mapping = {
        "baseline_dqn": "Baseline DQN (Raw)",
        "engineered_dqn": "Engineered DQN (DDQN+Duel)",
        "engineered_ppo": "Engineered PPO (w_edge=250)",
        "engineered_ppo_balanced": "Engineered PPO (w_edge=75)",
        "ablation_no_edge_ppo": "Ablation: PPO (w_edge=0)",
        "ablation_fixed4_ppo": "Ablation: PPO (Cap=4)",
        "spatial_4x4_ppo_2p5d": "Spatial 4x4 2.5D PPO (v1)",
        "spatial_8x8_ppo_2p5d": "Spatial 8x8 2.5D PPO (v1)",
        "spatial_16x16_ppo_2p5d": "Spatial 16x16 2.5D PPO (v1)",
        "spatial_4x4_ppo_2p5d_v2": "Spatial 4x4 2.5D PPO (v2)",
        "spatial_8x8_ppo_2p5d_v2": "Spatial 8x8 2.5D PPO (v2)",
        "spatial_16x16_ppo_2p5d_v2": "Spatial 16x16 2.5D PPO (v2)",
    }
    return mapping.get(name, name)


def build_master_table_and_stats(
    loaded: Dict[str, Dict[str, Any]],
    out_dir: Path,
    primary_run: str,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    first_run = next(iter(loaded.values()))
    s_in = first_run["summary"]["overall_slice_level"]
    p_in = first_run["summary"]["per_patient_overall"]
    rows.append(
        {
            "method": "Input LDCT (t=0)",
            "slice_psnr": round(s_in["init_psnr_mean"], 4),
            "slice_ssim": round(s_in["init_ssim_mean"], 4),
            "slice_rmse_hu": round(s_in["init_rmse_hu_mean"], 3),
            "scan_psnr_mean": round(p_in["init_psnr_mean"], 4),
            "scan_psnr_std": round(p_in["init_psnr_std"], 4),
            "scan_ssim_mean": round(p_in["init_ssim_mean"], 4),
            "scan_ssim_std": round(p_in["init_ssim_std"], 4),
            "mean_steps": 0.0,
            "stop_rate": 0.0,
            "edge_retention": "-",
        }
    )

    for name, data in loaded.items():
        s = data["summary"]["overall_slice_level"]
        p = data["summary"]["per_patient_overall"]
        rows.append(
            {
                "method": _pretty_label(name),
                "slice_psnr": round(s["final_psnr_mean"], 4),
                "slice_ssim": round(s["final_ssim_mean"], 4),
                "slice_rmse_hu": round(s["final_rmse_hu_mean"], 3),
                "scan_psnr_mean": round(p["final_psnr_mean"], 4),
                "scan_psnr_std": round(p["final_psnr_std"], 4),
                "scan_ssim_mean": round(p["final_ssim_mean"], 4),
                "scan_ssim_std": round(p["final_ssim_std"], 4),
                "mean_steps": round(s["steps_taken_mean"], 3),
                "stop_rate": round(s["stopped_by_agent_mean"], 4),
                "edge_retention": round(s["final_edge_ret_mean"], 4),
            }
        )

    # Append existing U-Net and CoreDiff baselines from disk
    for dl_name, fname in [
        ("U-Net (Supervised Baseline)", "fair_eval_unet_test_35.json"),
        ("CoreDiff (Diffusion Baseline)", "fair_eval_corediff_test_35.json"),
    ]:
        fpath = _UNET_METRICS / fname
        if fpath.exists():
            with open(fpath, "r", encoding="utf-8") as f:
                dl_res = json.load(f)["overall"]
            rows.append(
                {
                    "method": dl_name,
                    "slice_psnr": round(float(dl_res["psnr"]), 4),
                    "slice_ssim": round(float(dl_res["ssim"]), 4),
                    "slice_rmse_hu": round(float(dl_res["rmse_hu"]), 3),
                    "scan_psnr_mean": "-",
                    "scan_psnr_std": "-",
                    "scan_ssim_mean": "-",
                    "scan_ssim_std": "-",
                    "mean_steps": 1 if "U-Net" in dl_name else 10,
                    "stop_rate": "-",
                    "edge_retention": "-",
                }
            )

    with open(out_dir / "master_comparison_table.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Paired per-scan comparisons (n=35)
    stats_out: Dict[str, Any] = {}
    for name, data in loaded.items():
        stats_out[f"{name}_vs_input"] = data["summary"]["paired_tests_vs_input_per_scan"]

    if primary_run in loaded:
        p_rows = {r["patient_id"]: r for r in loaded[primary_run]["patient_rows"]}
        pids = sorted(p_rows.keys())
        p_psnr = np.array([float(p_rows[pid]["final_psnr"]) for pid in pids])
        p_ssim = np.array([float(p_rows[pid]["final_ssim"]) for pid in pids])

        for other_name, other_data in loaded.items():
            if other_name == primary_run:
                continue
            o_rows = {r["patient_id"]: r for r in other_data["patient_rows"]}
            o_psnr = np.array([float(o_rows[pid]["final_psnr"]) for pid in pids])
            o_ssim = np.array([float(o_rows[pid]["final_ssim"]) for pid in pids])
            t_p, pv_p = _paired_ttest(p_psnr, o_psnr)
            w_p, pw_p = _wilcoxon_signed_rank(p_psnr, o_psnr)
            t_s, pv_s = _paired_ttest(p_ssim, o_ssim)
            w_s, pw_s = _wilcoxon_signed_rank(p_ssim, o_ssim)
            stats_out[f"{primary_run}_vs_{other_name}"] = {
                "n_patients": len(pids),
                "psnr_diff_mean": float(np.mean(p_psnr - o_psnr)),
                "psnr_ttest": {"t": t_p, "p": pv_p},
                "psnr_wilcoxon": {"w": w_p, "p": pw_p},
                "ssim_diff_mean": float(np.mean(p_ssim - o_ssim)),
                "ssim_ttest": {"t": t_s, "p": pv_s},
                "ssim_wilcoxon": {"w": w_s, "p": pw_s},
            }

    with open(out_dir / "statistical_tests.json", "w", encoding="utf-8") as f:
        json.dump(stats_out, f, indent=2)

    return {"table_rows": rows, "stats": stats_out}


def plot_learning_curves(loaded: Dict[str, Dict[str, Any]], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=180)
    colors = {
        "baseline_dqn": "#d95f02",
        "engineered_dqn": "#1b9e77",
        "engineered_ppo": "#66a61e",
        "engineered_ppo_balanced": "#386cb0",
        "ablation_no_edge_ppo": "#7570b3",
        "ablation_fixed4_ppo": "#e7298a",
        "spatial_4x4_ppo_2p5d": "#e6ab02",
        "spatial_8x8_ppo_2p5d": "#e31a1c",
        "spatial_16x16_ppo_2p5d": "#17becf",
        "spatial_4x4_ppo_2p5d_v2": "#ff7f00",
        "spatial_8x8_ppo_2p5d_v2": "#b15928",
        "spatial_16x16_ppo_2p5d_v2": "#008080",
    }

    for name, data in loaded.items():
        vlog = data["val_log"]
        if not vlog:
            continue
        steps = [int(r["step"]) for r in vlog]
        rew = [float(r["mean_reward"]) for r in vlog]
        dpsnr = [float(r["delta_psnr"]) for r in vlog]
        mean_steps = [float(r["mean_steps"]) for r in vlog]
        c = colors.get(name, None)
        ls = "--" if name in {"spatial_4x4_ppo_2p5d", "spatial_8x8_ppo_2p5d", "spatial_16x16_ppo_2p5d"} else "-"
        lbl = _pretty_label(name)

        axes[0].plot(steps, rew, marker="o", markersize=2.5, linewidth=1.8, linestyle=ls, label=lbl, color=c)
        axes[1].plot(steps, dpsnr, marker="o", markersize=2.5, linewidth=1.8, linestyle=ls, label=lbl, color=c)
        axes[2].plot(steps, mean_steps, marker="o", markersize=2.5, linewidth=1.8, linestyle=ls, label=lbl, color=c)

    axes[0].set_title("Validation Episode Return")
    axes[0].set_xlabel("Training Steps")
    axes[0].set_ylabel("Mean Return")
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Validation PSNR Gain (ΔPSNR)")
    axes[1].set_xlabel("Training Steps")
    axes[1].set_ylabel("ΔPSNR vs Input (dB)")
    axes[1].grid(alpha=0.3)

    axes[2].set_title("Learned Episode Length (Steps)")
    axes[2].set_xlabel("Training Steps")
    axes[2].set_ylabel("Mean Filters Applied Before STOP")
    axes[2].grid(alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08), fontsize=8.5, frameon=True)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    plt.savefig(out_dir / "fig1_learning_curves.png", bbox_inches="tight")
    plt.close(fig)


def plot_method_comparison(table_rows: List[Dict[str, Any]], out_dir: Path) -> None:
    methods = [r["method"] for r in table_rows]
    psnrs = [float(r["slice_psnr"]) for r in table_rows]
    ssims = [float(r["slice_ssim"]) for r in table_rows]
    rmses = [float(r["slice_rmse_hu"]) for r in table_rows]

    x = np.arange(len(methods))
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.0), dpi=180)
    palette = [
        "#7f7f7f",  # Input
        "#d95f02",  # Baseline DQN
        "#1b9e77",  # Engineered DQN
        "#66a61e",  # Engineered PPO w=250
        "#386cb0",  # Engineered PPO w=75
        "#7570b3",  # Ablation w=0
        "#e7298a",  # Ablation Cap=4
        "#e6ab02",  # Spatial 4x4 v1
        "#e31a1c",  # Spatial 8x8 v1
        "#17becf",  # Spatial 16x16 v1
        "#ff7f00",  # Spatial 4x4 v2
        "#b15928",  # Spatial 8x8 v2
        "#008080",  # Spatial 16x16 v2
        "#a6761d",  # U-Net
        "#1f78b4",  # CoreDiff
    ][: len(methods)]

    for ax, vals, title, fmt in [
        (axes[0], psnrs, "Test PSNR (dB, higher better)", "{:.2f}"),
        (axes[1], ssims, "Test SSIM (higher better)", "{:.3f}"),
        (axes[2], rmses, "Test RMSE (HU, lower better)", "{:.1f}"),
    ]:
        bars = ax.bar(x, vals, color=palette, edgecolor="black", linewidth=0.6)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=28, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        ymin = min(vals) * 0.92 if title.startswith("Test PSNR") or title.startswith("Test SSIM") else 0.0
        ymax = max(vals) * 1.10
        ax.set_ylim(ymin, ymax)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    plt.savefig(out_dir / "fig2_method_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_edge_pareto(loaded: Dict[str, Dict[str, Any]], out_dir: Path) -> None:
    """Plot denoising PSNR vs. edge retention tradeoff across RL models and reward weights."""
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=180)
    colors = {
        "baseline_dqn": "#d95f02",
        "engineered_dqn": "#1b9e77",
        "engineered_ppo": "#66a61e",
        "engineered_ppo_balanced": "#386cb0",
        "ablation_no_edge_ppo": "#7570b3",
        "ablation_fixed4_ppo": "#e7298a",
        "spatial_4x4_ppo_2p5d": "#e6ab02",
        "spatial_8x8_ppo_2p5d": "#e31a1c",
        "spatial_16x16_ppo_2p5d": "#17becf",
        "spatial_4x4_ppo_2p5d_v2": "#ff7f00",
        "spatial_8x8_ppo_2p5d_v2": "#b15928",
        "spatial_16x16_ppo_2p5d_v2": "#008080",
    }
    offsets = {
        "baseline_dqn": (8, 4),
        "engineered_dqn": (-95, 10),
        "engineered_ppo": (-60, -18),
        "engineered_ppo_balanced": (-48, -24),
        "ablation_no_edge_ppo": (-18, -18),
        "ablation_fixed4_ppo": (8, 6),
        "spatial_4x4_ppo_2p5d": (26, -18),
        "spatial_8x8_ppo_2p5d": (26, -3),
        "spatial_16x16_ppo_2p5d": (26, 12),
        "spatial_4x4_ppo_2p5d_v2": (-132, -4),
        "spatial_8x8_ppo_2p5d_v2": (-128, 18),
        "spatial_16x16_ppo_2p5d_v2": (16, 16),
    }
    arrowed = {
        "engineered_ppo_balanced",
        "spatial_4x4_ppo_2p5d",
        "spatial_8x8_ppo_2p5d",
        "spatial_16x16_ppo_2p5d",
        "spatial_4x4_ppo_2p5d_v2",
        "spatial_8x8_ppo_2p5d_v2",
        "spatial_16x16_ppo_2p5d_v2",
    }
    for name, data in loaded.items():
        s = data["summary"]["overall_slice_level"]
        er = float(s["final_edge_ret_mean"])
        psnr = float(s["final_psnr_mean"])
        lbl = _pretty_label(name)
        ax.scatter(er, psnr, s=110, color=colors.get(name, "black"), edgecolor="black", zorder=4, label=lbl)
        dx, dy = offsets.get(name, (6, 4))
        ann_kw = dict(textcoords="offset points", xytext=(dx, dy), fontsize=8)
        if name in arrowed:
            ann_kw["arrowprops"] = dict(arrowstyle="-", color="0.45", lw=0.7, shrinkA=0, shrinkB=4)
        ax.annotate(lbl, (er, psnr), **ann_kw)

    ax.axvline(1.0, color="gray", linestyle="--", linewidth=1.2, label="Ideal Edge Retention (1.00)")
    ax.set_xlim(0.47, 1.24)
    ax.set_ylim(29.5, 35.65)
    ax.set_xlabel("Edge Retention Ratio (Predicted / NDCT Gradient Magnitude)")
    ax.set_ylabel("Test PSNR (dB)")
    ax.set_title("Denoising Fidelity vs. Edge Preservation Tradeoff (test_35)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    plt.tight_layout()
    plt.savefig(out_dir / "fig2b_psnr_vs_edge_tradeoff.png", bbox_inches="tight")
    plt.close(fig)


def plot_interpretability(data: Dict[str, Any], out_dir: Path) -> None:
    slice_rows = data["slice_rows"]
    action_names = data["config"]["action_names"]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.0), dpi=180)

    # Panel A: Action probability by step index
    step_counts = data["summary"]["action_counts_by_step"]
    max_s = min(6, max(int(k) for k in step_counts.keys()) + 1)
    mat_step = np.zeros((len(action_names), max_s), dtype=np.float64)
    for s_idx in range(max_s):
        c_dict = step_counts.get(str(s_idx), {})
        tot = max(1, sum(c_dict.values()))
        for a_i, aname in enumerate(action_names):
            mat_step[a_i, s_idx] = c_dict.get(aname, 0) / tot

    im_a = axes[0, 0].imshow(mat_step, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
    axes[0, 0].set_title(f"{_pretty_label(data['name'])}: Action Probability by Step")
    axes[0, 0].set_xlabel("Decision Step t")
    axes[0, 0].set_xticks(range(max_s))
    axes[0, 0].set_yticks(range(len(action_names)))
    axes[0, 0].set_yticklabels(action_names, fontsize=8.5)
    for i in range(len(action_names)):
        for j in range(max_s):
            if mat_step[i, j] >= 0.02:
                axes[0, 0].text(
                    j,
                    i,
                    f"{mat_step[i, j]:.2f}",
                    ha="center",
                    va="center",
                    color="white" if mat_step[i, j] > 0.5 else "black",
                    fontsize=7,
                )
    plt.colorbar(im_a, ax=axes[0, 0], fraction=0.046)

    # Panel B: Learned episode length distribution Chest (10%) vs Liver (25%)
    chest_steps = [int(r["steps_taken"]) for r in slice_rows if r["patient_type"] == "chest"]
    liver_steps = [int(r["steps_taken"]) for r in slice_rows if r["patient_type"] == "liver"]
    bins = np.arange(-0.5, min(12, max(chest_steps + liver_steps) + 1) + 0.5, 1.0)
    axes[0, 1].hist(chest_steps, bins=bins, density=True, alpha=0.6, label=f"Chest 10% dose (mean={np.mean(chest_steps):.2f})", color="#e41a1c")
    axes[0, 1].hist(liver_steps, bins=bins, density=True, alpha=0.6, label=f"Liver 25% dose (mean={np.mean(liver_steps):.2f})", color="#377eb8")
    axes[0, 1].set_title("Learned Stopping Length by Dose Regime")
    axes[0, 1].set_xlabel("Filters Applied Before STOP")
    axes[0, 1].set_ylabel("Slice Fraction")
    axes[0, 1].legend(fontsize=8.5)
    axes[0, 1].grid(alpha=0.3)

    # Panel C: Action frequency by Chest vs Liver
    reg_counts = data["summary"]["action_counts_by_regime"]
    c_tot = max(1, sum(reg_counts.get("chest", {}).values()))
    l_tot = max(1, sum(reg_counts.get("liver", {}).values()))
    c_freq = [reg_counts.get("chest", {}).get(a, 0) / c_tot for a in action_names]
    l_freq = [reg_counts.get("liver", {}).get(a, 0) / l_tot for a in action_names]
    y = np.arange(len(action_names))
    axes[1, 0].barh(y - 0.18, c_freq, height=0.35, label="Chest (10% dose)", color="#e41a1c", alpha=0.8)
    axes[1, 0].barh(y + 0.18, l_freq, height=0.35, label="Liver (25% dose)", color="#377eb8", alpha=0.8)
    axes[1, 0].set_yticks(y)
    axes[1, 0].set_yticklabels(action_names, fontsize=8.5)
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_xlabel("Action Selection Fraction")
    axes[1, 0].set_title("Filter Choice: Chest (10%) vs. Liver (25%)")
    axes[1, 0].legend(fontsize=8.5)
    axes[1, 0].grid(axis="x", alpha=0.3)

    # Panel D: First-action distribution across input noise quartiles (low noise/flat -> high noise)
    noises = np.array([float(r["init_noise_mad"]) for r in slice_rows])
    q_edges = np.quantile(noises, [0.0, 0.25, 0.50, 0.75, 1.0])
    q_labels = ["Q1 (Lowest Noise)", "Q2", "Q3", "Q4 (Highest Noise)"]
    first_mat = np.zeros((len(action_names), 4), dtype=np.float64)
    for qi in range(4):
        lo, hi = q_edges[qi], q_edges[qi + 1]
        in_q = [
            r for r, nv in zip(slice_rows, noises)
            if (nv >= lo and (nv < hi if qi < 3 else nv <= hi))
        ]
        tot_q = max(1, len(in_q))
        for r in in_q:
            first_act = r["action_sequence"].split(" -> ")[0].strip()
            if first_act in action_names:
                first_mat[action_names.index(first_act), qi] += 1.0 / tot_q

    im_d = axes[1, 1].imshow(first_mat, aspect="auto", cmap="OrRd", vmin=0.0, vmax=max(0.5, float(first_mat.max())))
    axes[1, 1].set_title("First Filter Selected vs. Input Noise Level (MAD)")
    axes[1, 1].set_xticks(range(4))
    axes[1, 1].set_xticklabels(q_labels, fontsize=8.5)
    axes[1, 1].set_yticks(range(len(action_names)))
    axes[1, 1].set_yticklabels(action_names, fontsize=8.5)
    for i in range(len(action_names)):
        for j in range(4):
            if first_mat[i, j] >= 0.02:
                axes[1, 1].text(
                    j,
                    i,
                    f"{first_mat[i, j]:.2f}",
                    ha="center",
                    va="center",
                    color="white" if first_mat[i, j] > 0.45 else "black",
                    fontsize=7,
                )
    plt.colorbar(im_d, ax=axes[1, 1], fraction=0.046)

    plt.tight_layout()
    plt.savefig(out_dir / "fig3_interpretability_policy.png", bbox_inches="tight")
    plt.close(fig)

    # Extra interpretability plot: Flat vs. High-Edge slice stratification (proposal focus)
    grads = np.array([float(r["init_mean_grad"]) for r in slice_rows])
    g_edges = np.quantile(grads, [0.0, 0.25, 0.50, 0.75, 1.0])
    g_labels = ["Q1 (Flattest)", "Q2", "Q3", "Q4 (Most Edge-Rich)"]
    grad_mat = np.zeros((len(action_names), 4), dtype=np.float64)
    grad_steps = []
    for qi in range(4):
        lo, hi = g_edges[qi], g_edges[qi + 1]
        in_q = [
            r for r, gv in zip(slice_rows, grads)
            if (gv >= lo and (gv < hi if qi < 3 else gv <= hi))
        ]
        grad_steps.append(float(np.mean([int(r["steps_taken"]) for r in in_q])) if in_q else 0.0)
        tot_q = max(1, len(in_q))
        for r in in_q:
            first_act = r["action_sequence"].split(" -> ")[0].strip()
            if first_act in action_names:
                grad_mat[action_names.index(first_act), qi] += 1.0 / tot_q

    fig_e, axes_e = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
    im_e = axes_e[0].imshow(grad_mat, aspect="auto", cmap="PuBuGn", vmin=0.0, vmax=max(0.5, float(grad_mat.max())))
    axes_e[0].set_title(f"{_pretty_label(data['name'])}: First Filter vs. Edge Density (Flat -> Edge-Rich)")
    axes_e[0].set_xticks(range(4))
    axes_e[0].set_xticklabels(g_labels, fontsize=8.5)
    axes_e[0].set_yticks(range(len(action_names)))
    axes_e[0].set_yticklabels(action_names, fontsize=8.5)
    for i in range(len(action_names)):
        for j in range(4):
            if grad_mat[i, j] >= 0.02:
                axes_e[0].text(
                    j,
                    i,
                    f"{grad_mat[i, j]:.2f}",
                    ha="center",
                    va="center",
                    color="white" if grad_mat[i, j] > 0.45 else "black",
                    fontsize=7,
                )
    plt.colorbar(im_e, ax=axes_e[0], fraction=0.046)

    axes_e[1].bar(range(4), grad_steps, color=["#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3"], edgecolor="black")
    axes_e[1].set_xticks(range(4))
    axes_e[1].set_xticklabels(g_labels, fontsize=8.5)
    axes_e[1].set_ylabel("Mean Filters Applied Before STOP")
    axes_e[1].set_title("Learned Stopping Steps: Flat vs. Edge-Rich Slices")
    axes_e[1].grid(axis="y", alpha=0.3)
    for j, sv in enumerate(grad_steps):
        axes_e[1].text(j, sv + 0.03, f"{sv:.2f}", ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_dir / "fig3b_edge_content_policy.png", bbox_inches="tight")
    plt.close(fig_e)


def load_or_compute_unet_samples(
    sample_inputs: Dict[str, np.ndarray],
    out_dir: Path,
    device: Optional[torch.device] = None,
) -> Dict[str, np.ndarray]:
    """Load cached U-Net predictions or evaluate unet_epoch50.pth on missing slices."""
    u_cache_path = out_dir / "unet_samples.npz"
    cache: Dict[str, np.ndarray] = {}
    if u_cache_path.exists():
        with np.load(u_cache_path) as zf:
            cache = {k: zf[k].astype(np.float32) for k in zf.files}

    missing = {k: v for k, v in sample_inputs.items() if k not in cache}
    ckpt_path = _PAPER_IMPL / "U-Net" / "checkpoints" / "unet_epoch50.pth"
    if missing and ckpt_path.exists():
        dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        unet_dir = _PAPER_IMPL / "U-Net"
        if str(unet_dir) not in sys.path:
            sys.path.insert(0, str(unet_dir))
        from unet import UNet

        unet_model = UNet().to(dev)
        unet_model.load_state_dict(torch.load(ckpt_path, map_location=dev, weights_only=False))
        unet_model.eval()
        with torch.no_grad():
            for key, inp_arr in missing.items():
                inp = torch.from_numpy(inp_arr).unsqueeze(0).unsqueeze(0).to(dev)
                upred = unet_model(inp).clamp(0.0, 1.0)
                cache[key] = upred[0, 0].cpu().numpy().astype(np.float32)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(u_cache_path, **cache)
    return cache


def plot_visual_trajectories(
    data: Dict[str, Any],
    out_dir: Path,
    include_dl_visuals: bool = False,
) -> None:
    trajs = data["summary"].get("saved_trajectories", [])
    if not trajs:
        return

    # Prefer C218_slice_0066 and L273_slice_0104 if saved
    chosen: List[Dict[str, Any]] = []
    for target_pid, target_sname in [("C218", "slice_0066"), ("L273", "slice_0104")]:
        for t in trajs:
            if t["patient_id"] == target_pid and t["slice_name"] == target_sname:
                chosen.append(t)
                break
    if not chosen:
        chosen = trajs[:2]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded_trajs = []
    sample_inputs: Dict[str, np.ndarray] = {}
    for tinfo in chosen:
        npz = np.load(data["eval_dir"] / tinfo["file"])
        key = f"{tinfo['patient_id']}_{tinfo['slice_name']}"
        steps_arr = npz["steps"]
        sample_inputs[key] = steps_arr[0]
        loaded_trajs.append((tinfo, key, steps_arr, npz["ndct"]))

    unet_samples = load_or_compute_unet_samples(sample_inputs, out_dir, device=device)
    corediff_pred = None
    if include_dl_visuals:
        cd_ckpt = _PAPER_IMPL / "CoreDiff" / "output" / "corediff_mayo2020_custom" / "save_models" / "ema_model-150000"
        if cd_ckpt.exists():
            try:
                corediff_root = _PAPER_IMPL / "CoreDiff"
                if str(corediff_root) not in sys.path:
                    sys.path.insert(0, str(corediff_root))
                from models.corediff.corediff_wrapper import Network
                from models.corediff.diffusion_modules import Diffusion

                denoise_fn = Network(in_channels=3, context=True)
                cd_model = Diffusion(denoise_fn=denoise_fn, image_size=512, timesteps=10, context=True).to(device)
                cd_model.load_state_dict(torch.load(cd_ckpt, map_location=device, weights_only=False), strict=True)
                cd_model.eval()
                corediff_pred = cd_model
            except Exception as exc:
                print(f"[warn] Could not load CoreDiff for visual comparison: {exc}")

    cd_cache_path = out_dir / "corediff_samples.npz"
    cd_cache = np.load(cd_cache_path) if cd_cache_path.exists() else None

    for tinfo, key, steps_arr, ndct in loaded_trajs:
        trace = [s for s in tinfo["step_trace"] if s["action_name"] != "STOP"]

        panels: List[tuple[str, np.ndarray]] = []
        max_show = min(len(steps_arr), 5)
        for i in range(max_show):
            st = trace[i]
            lbl = f"{st['action_name']}\nPSNR {st['psnr']:.2f} | SSIM {st['ssim']:.3f}"
            panels.append((lbl, steps_arr[i]))
        if len(steps_arr) > max_show:
            st = trace[-1]
            panels.append((f"Final ({st['action_name']})\nPSNR {st['psnr']:.2f} | SSIM {st['ssim']:.3f}", steps_arr[-1]))

        ndct_t = torch.from_numpy(ndct).unsqueeze(0).unsqueeze(0).to(device)
        if key in unet_samples:
            uarr = unet_samples[key]
            upred = torch.from_numpy(uarr).unsqueeze(0).unsqueeze(0).to(device)
            um = compute_slice_metrics(upred, ndct_t)
            panels.append((f"U-Net\nPSNR {um['psnr']:.2f} | SSIM {um['ssim']:.3f}", uarr))

        if cd_cache is not None and key in cd_cache:
            cpred = torch.from_numpy(cd_cache[key]).unsqueeze(0).unsqueeze(0).to(device)
            cm = compute_slice_metrics(cpred, ndct_t)
            panels.append((f"CoreDiff\nPSNR {cm['psnr']:.2f} | SSIM {cm['ssim']:.3f}", cd_cache[key]))
        elif corediff_pred is not None:
            try:
                from data_loader import normalize_hu_window
                import os

                pdir = Path(_PAPER_IMPL).parent / "LDCT_reconstruction_data" / tinfo["patient_id"]
                snames = sorted(d for d in os.listdir(pdir) if d.startswith("slice_"))
                sidx = snames.index(tinfo["slice_name"])
                low_prev = normalize_hu_window(np.load(pdir / snames[max(0, sidx - 1)] / "low_dose.npy"))
                low_cur = steps_arr[0]
                low_next = normalize_hu_window(np.load(pdir / snames[min(len(snames) - 1, sidx + 1)] / "low_dose.npy"))
                low_ctx = torch.from_numpy(np.stack([low_prev, low_cur, low_next], axis=0)).unsqueeze(0).to(device)
                with torch.no_grad():
                    cpred, _, _ = corediff_pred.sample(
                        batch_size=1,
                        img=low_ctx,
                        t=10,
                        sampling_routine="ddim",
                        n_iter=150000,
                        start_adjust_iter=1,
                    )
                    cpred = cpred.clamp(0.0, 1.0)
                cm = compute_slice_metrics(cpred, ndct_t)
                panels.append((f"CoreDiff\nPSNR {cm['psnr']:.2f} | SSIM {cm['ssim']:.3f}", cpred[0, 0].cpu().numpy()))
            except Exception as exc:
                print(f"[warn] CoreDiff slice visual failed for {tinfo['patient_id']} {tinfo['slice_name']}: {exc}")

        panels.append(("NDCT (Target)\nReference", ndct))

        ncols = len(panels)
        fig, axes = plt.subplots(2, ncols, figsize=(3.1 * ncols, 6.2), dpi=180)
        ndct_disp = transfer_display_window(torch.from_numpy(ndct), HU_MIN, HU_MAX).numpy()

        for ci, (title, arr) in enumerate(panels):
            disp = transfer_display_window(torch.from_numpy(arr), HU_MIN, HU_MAX).numpy()
            err = np.abs(disp - ndct_disp)
            axes[0, ci].imshow(disp, cmap="gray", vmin=0.0, vmax=1.0)
            axes[0, ci].set_title(title, fontsize=8.5)
            axes[0, ci].axis("off")

            axes[1, ci].imshow(err, cmap="inferno", vmin=0.0, vmax=0.35)
            axes[1, ci].set_title("Reference (Zero Error)" if title.startswith("NDCT") else "|Error| (Soft Window)", fontsize=8)
            axes[1, ci].axis("off")

        fig.suptitle(
            f"{_pretty_label(data['name'])} Trajectory: {tinfo['patient_id']} ({tinfo['patient_type']}) {tinfo['slice_name']}",
            fontsize=11,
            y=1.02,
        )
        plt.tight_layout()
        fname = f"fig4_traj_{tinfo['patient_id']}_{tinfo['slice_name']}.png"
        plt.savefig(out_dir / fname, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    args = parse_args()
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)

    loaded: Dict[str, Dict[str, Any]] = {}
    for rname in args.runs:
        item = _load_run_artifacts(runs_dir, rname, args.split_key)
        if item is not None:
            loaded[rname] = item
        else:
            print(f"[skip] missing eval_{args.split_key}/summary.json for {rname}")

    if not loaded:
        raise RuntimeError("No evaluated runs found to analyze.")

    res = build_master_table_and_stats(loaded, out_dir, args.primary_run)
    plot_learning_curves(loaded, out_dir)
    plot_method_comparison(res["table_rows"], out_dir)
    plot_edge_pareto(loaded, out_dir)

    primary = args.primary_run if args.primary_run in loaded else next(iter(loaded.keys()))
    plot_interpretability(loaded[primary], out_dir)
    plot_visual_trajectories(loaded[primary], out_dir, include_dl_visuals=args.include_dl_visuals)
    print(f"Saved tables, statistical tests, and figures to {out_dir}")


if __name__ == "__main__":
    main()
