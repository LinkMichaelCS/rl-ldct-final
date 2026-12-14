"""Evaluate 4x4 Spatial 2.5D PPO on full test_35 with per-scan stats and spatial traces."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

import _paths  # noqa: F401
from agents.networks import SpatialActorCriticNetwork
from agents.spatial_ppo import spatial_obs_to_tensors
from data_loader import HU_MAX, HU_MIN, LDCTSliceStore
from env import RewardConfig
from env_spatial import LDCTSpatialDenoiseEnv
from evaluate import _paired_ttest, _wilcoxon_signed_rank
from filters import estimate_noise_mad, get_context_action_specs
from metrics import sobel_gradient_magnitude, transfer_calculate_window


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate 4x4 Spatial 2.5D PPO on test_35")
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default="best_model.pt")
    parser.add_argument("--split_key", type=str, default="test_35")
    parser.add_argument("--max_slices_per_patient", type=int, default=0)
    parser.add_argument("--preload_context", action="store_true")
    parser.add_argument("--save_sample_trajectories", type=int, default=4)
    return parser.parse_args()


def evaluate_spatial_run(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    run_dir = Path(args.run_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(run_dir / "config.json", "r", encoding="utf-8") as f:
        run_cfg = json.load(f)

    reward_cfg = RewardConfig(**run_cfg["reward_config"])
    store = LDCTSliceStore(
        split_key=args.split_key,
        preload_context=args.preload_context,
        max_slices_per_patient=args.max_slices_per_patient,
    )
    action_specs = get_context_action_specs(str(run_cfg.get("action_set", "v1")))
    env = LDCTSpatialDenoiseEnv(
        store,
        grid_size=int(run_cfg["grid_size"]),
        max_steps=int(run_cfg["max_steps"]),
        overlap=int(run_cfg.get("overlap", 16)),
        device=device,
        action_specs=action_specs,
        reward_config=reward_cfg,
        deterministic_cycle=True,
        edge_struct_thresh=float(run_cfg.get("edge_struct_thresh", 0.0)),
        clean_2p5d_context=bool(run_cfg.get("clean_2p5d_context", False)),
    )

    img_shape = env.observation_space["image"].shape
    stats_shape = env.observation_space["patch_stats"].shape
    net = SpatialActorCriticNetwork(
        in_channels=img_shape[0],
        stats_channels=stats_shape[0],
        num_actions=env.num_actions,
        grid_size=env.grid_size,
    ).to(device)
    ckpt = torch.load(run_dir / args.checkpoint, map_location=device, weights_only=False)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()

    action_names = env.get_action_names()
    eval_dir = run_dir / f"eval_{args.split_key}"
    eval_dir.mkdir(parents=True, exist_ok=True)

    slice_rows: List[Dict[str, Any]] = []
    per_patient: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    step_action_counts: Dict[int, Counter] = defaultdict(Counter)
    regime_action_counts: Dict[str, Counter] = defaultdict(Counter)
    zone_action_counts: Dict[str, Counter] = defaultdict(Counter)  # interior_4 vs border_12
    saved_trajectories: List[Dict[str, Any]] = []

    featured_targets = {("C218", "slice_0066"), ("L273", "slice_0104")}
    want_chest = max(0, args.save_sample_trajectories // 2 - 1)
    want_liver = max(0, args.save_sample_trajectories - args.save_sample_trajectories // 2 - 1)
    got_chest, got_liver = 0, 0

    g = env.grid_size
    lo, hi = g // 4, 3 * g // 4
    interior_indices = {r * g + c for r in range(lo, hi) for c in range(lo, hi)}

    for idx in range(len(store)):
        obs, _ = env.reset(options={"slice_idx": idx})
        assert env.init_img is not None and env.target_img is not None and env.cur_entry is not None
        init_m01 = transfer_calculate_window(env.init_img, HU_MIN, HU_MAX) / 255.0
        init_noise = estimate_noise_mad(init_m01)
        init_grad = float(sobel_gradient_magnitude(init_m01).mean().item())

        is_featured = (env.cur_entry.patient_id, env.cur_entry.slice_name) in featured_targets
        save_this = is_featured or (
            (env.cur_entry.patient_type == "chest" and got_chest < want_chest and idx % 500 == 120)
            or (env.cur_entry.patient_type == "liver" and got_liver < want_liver and idx % 500 == 120)
        )
        traj_imgs = [env.init_img[0, 0].cpu().numpy()] if save_this else []
        traj_grids: List[np.ndarray] = []

        done = False
        ep_reward = 0.0
        step_i = 0
        while not done:
            active_before = obs["patch_stats"][1].reshape(-1) > 0.5
            with torch.no_grad():
                logits, _ = net(spatial_obs_to_tensors(obs, device))
                act = torch.argmax(logits, dim=-1)[0].cpu().numpy()

            for p_i in range(env.num_patches):
                if active_before[p_i]:
                    aname = action_names[int(act[p_i])]
                    step_action_counts[step_i][aname] += 1
                    regime_action_counts[env.cur_entry.patient_type][aname] += 1
                    zone = "interior" if p_i in interior_indices else "border"
                    zone_action_counts[zone][aname] += 1

            obs, reward, terminated, truncated, info = env.step(act)
            ep_reward += reward
            step_i += 1
            if save_this and env.cur_img is not None:
                traj_imgs.append(env.cur_img[0, 0].cpu().numpy())
                traj_grids.append(act.reshape(env.grid_size, env.grid_size).copy())
            done = terminated or truncated

        if save_this:
            if not is_featured:
                if env.cur_entry.patient_type == "chest":
                    got_chest += 1
                else:
                    got_liver += 1
            traj_file = eval_dir / f"traj_{env.cur_entry.patient_id}_{env.cur_entry.slice_name}.npz"
            np.savez_compressed(
                traj_file,
                steps=np.stack(traj_imgs, axis=0),
                ndct=env.target_img[0, 0].cpu().numpy(),
                action_grids=np.stack(traj_grids, axis=0)
                if traj_grids
                else np.zeros((0, env.grid_size, env.grid_size), dtype=np.int64),
                patch_steps=info["patch_steps"],
            )
            saved_trajectories.append(
                {
                    "file": str(traj_file.name),
                    "patient_id": env.cur_entry.patient_id,
                    "patient_type": env.cur_entry.patient_type,
                    "slice_name": env.cur_entry.slice_name,
                    "initial_metrics": info["initial_metrics"],
                    "final_metrics": info["final_metrics"],
                    "patch_steps": info["patch_steps"].tolist(),
                    "action_grids": [g.tolist() for g in info["action_grid_history"]],
                }
            )

        im = info["initial_metrics"]
        fm = info["final_metrics"]
        psteps = info["patch_steps"]
        interior_mean_steps = float(psteps.reshape(-1)[list(interior_indices)].mean())
        border_mean_steps = float(np.delete(psteps.reshape(-1), list(interior_indices)).mean())

        row = {
            "patient_id": info["patient_id"],
            "patient_type": info["patient_type"],
            "dose_pct": info["dose_pct"],
            "slice_name": info["slice_name"],
            "ep_reward": ep_reward,
            "steps_taken": info["mean_patch_steps"],
            "interior_steps": interior_mean_steps,
            "border_steps": border_mean_steps,
            "stopped_by_agent": int(info["stopped_by_agent"]),
            "init_psnr": im["psnr"],
            "final_psnr": fm["psnr"],
            "delta_psnr": fm["psnr"] - im["psnr"],
            "init_ssim": im["ssim"],
            "final_ssim": fm["ssim"],
            "delta_ssim": fm["ssim"] - im["ssim"],
            "init_rmse_hu": im["rmse_hu"],
            "final_rmse_hu": fm["rmse_hu"],
            "init_edge_loss": im["edge_loss"],
            "final_edge_loss": fm["edge_loss"],
            "init_edge_ret": im["edge_retention"],
            "final_edge_ret": fm["edge_retention"],
            "init_noise_mad": init_noise,
            "init_mean_grad": init_grad,
        }
        slice_rows.append(row)
        per_patient[info["patient_id"]].append(row)

        if (idx + 1) % 1000 == 0 or (idx + 1) == len(store):
            print(f"Evaluated {idx+1}/{len(store)} slices ({time.perf_counter()-t0:.1f}s)", flush=True)

    with open(eval_dir / "slice_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(slice_rows[0].keys()))
        writer.writeheader()
        writer.writerows(slice_rows)

    patient_rows: List[Dict[str, Any]] = []
    num_fields = [
        "ep_reward",
        "steps_taken",
        "interior_steps",
        "border_steps",
        "stopped_by_agent",
        "init_psnr",
        "final_psnr",
        "delta_psnr",
        "init_ssim",
        "final_ssim",
        "delta_ssim",
        "init_rmse_hu",
        "final_rmse_hu",
        "final_edge_ret",
    ]
    for pid in sorted(per_patient.keys()):
        prows = per_patient[pid]
        prow: Dict[str, Any] = {
            "patient_id": pid,
            "patient_type": prows[0]["patient_type"],
            "dose_pct": prows[0]["dose_pct"],
            "num_slices": len(prows),
        }
        for k in num_fields:
            prow[k] = float(np.mean([r[k] for r in prows]))
        patient_rows.append(prow)

    with open(eval_dir / "patient_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(patient_rows[0].keys()))
        writer.writeheader()
        writer.writerows(patient_rows)

    arr_fp = np.array([r["final_psnr"] for r in patient_rows])
    arr_ip = np.array([r["init_psnr"] for r in patient_rows])
    arr_fs = np.array([r["final_ssim"] for r in patient_rows])
    arr_is = np.array([r["init_ssim"] for r in patient_rows])
    arr_fr = np.array([r["final_rmse_hu"] for r in patient_rows])
    arr_ir = np.array([r["init_rmse_hu"] for r in patient_rows])

    t_p, pv_p = _paired_ttest(arr_fp, arr_ip)
    w_p, pw_p = _wilcoxon_signed_rank(arr_fp, arr_ip)
    t_s, pv_s = _paired_ttest(arr_fs, arr_is)
    w_s, pw_s = _wilcoxon_signed_rank(arr_fs, arr_is)
    t_r, pv_r = _paired_ttest(arr_fr, arr_ir)
    w_r, pw_r = _wilcoxon_signed_rank(arr_fr, arr_ir)

    def summarize_subset(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "count": len(rows),
            **{f"{k}_mean": float(np.mean([r[k] for r in rows])) for k in num_fields},
            **{
                f"{k}_std": float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0
                for k in num_fields
            },
        }

    chest_patients = [r for r in patient_rows if r["patient_type"] == "chest"]
    liver_patients = [r for r in patient_rows if r["patient_type"] == "liver"]

    summary = {
        "run_dir": str(run_dir),
        "checkpoint": args.checkpoint,
        "split_key": args.split_key,
        "num_slices": len(slice_rows),
        "num_patients": len(patient_rows),
        "overall_slice_level": summarize_subset(slice_rows),
        "per_patient_overall": summarize_subset(patient_rows),
        "per_patient_chest_10pct": summarize_subset(chest_patients),
        "per_patient_liver_25pct": summarize_subset(liver_patients),
        "paired_tests_vs_input_per_scan": {
            "n_patients": len(patient_rows),
            "psnr_ttest": {"t": t_p, "p": pv_p},
            "psnr_wilcoxon": {"w": w_p, "p": pw_p},
            "ssim_ttest": {"t": t_s, "p": pv_s},
            "ssim_wilcoxon": {"w": w_s, "p": pw_s},
            "rmse_ttest": {"t": t_r, "p": pv_r},
            "rmse_wilcoxon": {"w": w_r, "p": pw_r},
        },
        "action_counts_by_step": {str(k): dict(v) for k, v in sorted(step_action_counts.items())},
        "action_counts_by_regime": {k: dict(v) for k, v in regime_action_counts.items()},
        "action_counts_by_zone": {k: dict(v) for k, v in zone_action_counts.items()},
        "saved_trajectories": saved_trajectories,
    }
    with open(eval_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\n=== {run_dir.name} ({args.split_key}, slices={len(slice_rows)}, patients={len(patient_rows)}) ===\n"
        f"Slice-level : PSNR={summary['overall_slice_level']['final_psnr_mean']:.4f} "
        f"({summary['overall_slice_level']['delta_psnr_mean']:+.4f}), "
        f"SSIM={summary['overall_slice_level']['final_ssim_mean']:.4f} "
        f"({summary['overall_slice_level']['delta_ssim_mean']:+.4f}), "
        f"RMSE={summary['overall_slice_level']['final_rmse_hu_mean']:.2f} HU, "
        f"patch_steps={summary['overall_slice_level']['steps_taken_mean']:.2f} "
        f"(interior={summary['overall_slice_level']['interior_steps_mean']:.2f}, "
        f"border={summary['overall_slice_level']['border_steps_mean']:.2f}), "
        f"stop_rate={summary['overall_slice_level']['stopped_by_agent_mean']:.2%}\n"
        f"Per-scan    : PSNR={summary['per_patient_overall']['final_psnr_mean']:.3f} ± {summary['per_patient_overall']['final_psnr_std']:.3f} (p={pv_p:.2e}), "
        f"SSIM={summary['per_patient_overall']['final_ssim_mean']:.4f} ± {summary['per_patient_overall']['final_ssim_std']:.4f} (p={pv_s:.2e})",
        flush=True,
    )


if __name__ == "__main__":
    evaluate_spatial_run(parse_args())
