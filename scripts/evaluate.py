"""Full test_35 evaluation, per-scan statistics, and policy trace collector."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

import _paths  # noqa: F401
from agents.networks import ActorCriticNetwork, QNetwork
from data_loader import HU_MAX, HU_MIN, LDCTSliceStore
from env import LDCTDenoiseEnv, RewardConfig
from filters import estimate_noise_mad
from metrics import sobel_gradient_magnitude, transfer_calculate_window


def _paired_ttest(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Compute paired two-sided t-statistic and p-value."""
    try:
        from scipy import stats  # type: ignore

        res = stats.ttest_rel(x, y)
        return float(res.statistic), float(res.pvalue)
    except Exception:
        diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
        n = len(diff)
        mean_d = float(np.mean(diff))
        std_d = float(np.std(diff, ddof=1))
        if std_d < 1e-12:
            return 0.0, 1.0
        t_stat = mean_d / (std_d / math.sqrt(n))
        # Exact two-sided p-value via numerical integration of Student-t PDF or normal fallback
        df = n - 1
        # Regularized incomplete beta I_x(df/2, 1/2) via composite Simpson on [0, x]
        # p = I_{df / (df + t^2)}(df/2, 1/2)
        x_lim = df / (df + t_stat * t_stat)
        a, b = df / 2.0, 0.5
        steps = 2000
        ts = np.linspace(1e-12, x_lim, steps + 1)
        vals = (ts ** (a - 1.0)) * ((1.0 - ts) ** (b - 1.0))
        integral = float(np.trapezoid(vals, ts))
        beta_ab = math.exp(math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b))
        p_val = min(1.0, max(0.0, integral / beta_ab))
        return float(t_stat), float(p_val)


def _wilcoxon_signed_rank(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Compute paired Wilcoxon signed-rank statistic and two-sided p-value."""
    try:
        from scipy import stats  # type: ignore

        res = stats.wilcoxon(x, y)
        return float(res.statistic), float(res.pvalue)
    except Exception:
        diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
        nz = diff[np.abs(diff) > 1e-12]
        n = len(nz)
        if n == 0:
            return 0.0, 1.0
        abs_d = np.abs(nz)
        order = np.argsort(abs_d)
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.arange(1, n + 1, dtype=np.float64)
        w_pos = float(np.sum(ranks[nz > 0]))
        w_neg = float(np.sum(ranks[nz < 0]))
        w_stat = min(w_pos, w_neg)
        mean_w = n * (n + 1) / 4.0
        std_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
        z = (w_pos - mean_w) / max(std_w, 1e-12)
        p_val = math.erfc(abs(z) / math.sqrt(2.0))
        return float(w_stat), float(p_val)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained RL agent on full test_35 or val_35")
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default="best_model.pt")
    parser.add_argument("--split_key", type=str, default="test_35")
    parser.add_argument("--max_slices_per_patient", type=int, default=0)
    parser.add_argument("--preload", action="store_true")
    parser.add_argument("--save_sample_trajectories", type=int, default=6)
    return parser.parse_args()


def load_agent_from_run(
    run_dir: Path,
    ckpt_name: str,
    env: LDCTDenoiseEnv,
    device: torch.device,
) -> Tuple[str, torch.nn.Module]:
    with open(run_dir / "config.json", "r", encoding="utf-8") as f:
        run_cfg = json.load(f)

    algo = run_cfg["algorithm"]
    in_channels = env.observation_space["image"].shape[0]
    stats_dim = env.observation_space["stats"].shape[0]
    num_actions = env.action_space.n

    if algo == "dqn":
        dueling = bool(run_cfg["dqn_config"].get("dueling", False))
        net: torch.nn.Module = QNetwork(in_channels, stats_dim, num_actions, dueling=dueling).to(device)
    else:
        net = ActorCriticNetwork(in_channels, stats_dim, num_actions).to(device)

    ckpt = torch.load(run_dir / ckpt_name, map_location=device, weights_only=False)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()
    return algo, net


@torch.no_grad()
def select_greedy_action(
    algo: str,
    net: torch.nn.Module,
    obs: Dict[str, np.ndarray],
    device: torch.device,
) -> int:
    obs_t = {
        "image": torch.from_numpy(obs["image"]).unsqueeze(0).to(device),
        "stats": torch.from_numpy(obs["stats"]).unsqueeze(0).to(device),
    }
    if algo == "dqn":
        out = net(obs_t)
    else:
        out, _ = net(obs_t)
    return int(torch.argmax(out, dim=-1).item())


def evaluate_run(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    run_dir = Path(args.run_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(run_dir / "config.json", "r", encoding="utf-8") as f:
        run_cfg = json.load(f)

    reward_cfg = RewardConfig(**run_cfg["reward_config"])
    store = LDCTSliceStore(
        split_key=args.split_key,
        preload=args.preload,
        max_slices_per_patient=args.max_slices_per_patient,
    )
    env = LDCTDenoiseEnv(
        store,
        state_mode=run_cfg["state_mode"],
        reward_mode=run_cfg["reward_mode"],
        max_steps=int(run_cfg["max_steps"]),
        device=device,
        reward_config=reward_cfg,
        deterministic_cycle=True,
    )
    algo, net = load_agent_from_run(run_dir, args.checkpoint, env, device)
    action_names = env.get_action_names()

    eval_dir = run_dir / f"eval_{args.split_key}"
    eval_dir.mkdir(parents=True, exist_ok=True)

    slice_rows: List[Dict[str, Any]] = []
    per_patient: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    step_action_counts: Dict[int, Counter] = defaultdict(Counter)
    regime_action_counts: Dict[str, Counter] = defaultdict(Counter)
    saved_trajectories: List[Dict[str, Any]] = []

    # Always capture featured paper slices if present, plus diverse mid-scan slices
    featured_targets = {("C267", "slice_0067"), ("L212", "slice_0174")}
    want_chest = max(0, args.save_sample_trajectories // 2 - 1)
    want_liver = max(0, args.save_sample_trajectories - args.save_sample_trajectories // 2 - 1)
    got_chest, got_liver = 0, 0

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

        done = False
        ep_reward = 0.0
        step_i = 0
        while not done:
            action = select_greedy_action(algo, net, obs, device)
            step_action_counts[step_i][action_names[action]] += 1
            regime_action_counts[env.cur_entry.patient_type][action_names[action]] += 1
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            step_i += 1
            if save_this and action != 0 and env.cur_img is not None:
                traj_imgs.append(env.cur_img[0, 0].cpu().numpy())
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
            )
            saved_trajectories.append(
                {
                    "file": str(traj_file.name),
                    "patient_id": env.cur_entry.patient_id,
                    "patient_type": env.cur_entry.patient_type,
                    "slice_name": env.cur_entry.slice_name,
                    "step_trace": info["step_trace"],
                }
            )

        im = info["initial_metrics"]
        fm = info["final_metrics"]
        seq_str = " -> ".join(action_names[a] for a in info["action_history"])

        row = {
            "patient_id": info["patient_id"],
            "patient_type": info["patient_type"],
            "dose_pct": info["dose_pct"],
            "slice_name": info["slice_name"],
            "ep_reward": ep_reward,
            "steps_taken": info["steps_taken"],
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
            "action_sequence": seq_str,
        }
        slice_rows.append(row)
        per_patient[info["patient_id"]].append(row)

        if (idx + 1) % 1000 == 0 or (idx + 1) == len(store):
            print(f"Evaluated {idx+1}/{len(store)} slices ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Write per-slice CSV
    with open(eval_dir / "slice_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(slice_rows[0].keys()))
        writer.writeheader()
        writer.writerows(slice_rows)

    # Aggregate per-patient (n=35)
    patient_rows: List[Dict[str, Any]] = []
    num_fields = [
        "ep_reward",
        "steps_taken",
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

    # Paired statistical tests across patients (n=35)
    arr_final_psnr = np.array([r["final_psnr"] for r in patient_rows])
    arr_init_psnr = np.array([r["init_psnr"] for r in patient_rows])
    arr_final_ssim = np.array([r["final_ssim"] for r in patient_rows])
    arr_init_ssim = np.array([r["init_ssim"] for r in patient_rows])
    arr_final_rmse = np.array([r["final_rmse_hu"] for r in patient_rows])
    arr_init_rmse = np.array([r["init_rmse_hu"] for r in patient_rows])

    t_psnr, p_psnr = _paired_ttest(arr_final_psnr, arr_init_psnr)
    w_psnr, pw_psnr = _wilcoxon_signed_rank(arr_final_psnr, arr_init_psnr)
    t_ssim, p_ssim = _paired_ttest(arr_final_ssim, arr_init_ssim)
    w_ssim, pw_ssim = _wilcoxon_signed_rank(arr_final_ssim, arr_init_ssim)
    t_rmse, p_rmse = _paired_ttest(arr_final_rmse, arr_init_rmse)
    w_rmse, pw_rmse = _wilcoxon_signed_rank(arr_final_rmse, arr_init_rmse)

    def summarize_subset(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "count": len(rows),
            **{
                f"{k}_mean": float(np.mean([r[k] for r in rows]))
                for k in num_fields
            },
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
            "psnr_ttest": {"t": t_psnr, "p": p_psnr},
            "psnr_wilcoxon": {"w": w_psnr, "p": pw_psnr},
            "ssim_ttest": {"t": t_ssim, "p": p_ssim},
            "ssim_wilcoxon": {"w": w_ssim, "p": pw_ssim},
            "rmse_ttest": {"t": t_rmse, "p": p_rmse},
            "rmse_wilcoxon": {"w": w_rmse, "p": pw_rmse},
        },
        "action_counts_by_step": {str(k): dict(v) for k, v in sorted(step_action_counts.items())},
        "action_counts_by_regime": {k: dict(v) for k, v in regime_action_counts.items()},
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
        f"steps={summary['overall_slice_level']['steps_taken_mean']:.2f}, "
        f"stop_rate={summary['overall_slice_level']['stopped_by_agent_mean']:.2%}\n"
        f"Per-scan    : PSNR={summary['per_patient_overall']['final_psnr_mean']:.3f} ± {summary['per_patient_overall']['final_psnr_std']:.3f} "
        f"(p={p_psnr:.2e}), "
        f"SSIM={summary['per_patient_overall']['final_ssim_mean']:.4f} ± {summary['per_patient_overall']['final_ssim_std']:.4f} "
        f"(p={p_ssim:.2e})\n"
        f"Chest (10%) : steps={summary['per_patient_chest_10pct']['steps_taken_mean']:.2f}, "
        f"dPSNR={summary['per_patient_chest_10pct']['delta_psnr_mean']:+.3f}\n"
        f"Liver (25%) : steps={summary['per_patient_liver_25pct']['steps_taken_mean']:.2f}, "
        f"dPSNR={summary['per_patient_liver_25pct']['delta_psnr_mean']:+.3f}",
        flush=True,
    )


if __name__ == "__main__":
    evaluate_run(parse_args())
