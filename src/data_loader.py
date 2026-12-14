"""Dataset and cohort split utilities aligned with U-Net and CoreDiff fair-comparison cohorts."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


# Global HU window matching U-Net/dataset.py and CoreDiff preprocessing
HU_MIN = -1024.0
HU_MAX = 3072.0
HU_RANGE = HU_MAX - HU_MIN  # 4096.0

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_PAPER_IMPL = Path(__file__).resolve().parents[2]
_REPO_ROOT = Path(__file__).resolve().parents[3]
_LOCAL_COHORT = _PROJECT_ROOT / "fair_comparison_patients.json"
DEFAULT_DATA_ROOT = _REPO_ROOT / "LDCT_reconstruction_data"
DEFAULT_COHORT_FILE = (
    _LOCAL_COHORT
    if _LOCAL_COHORT.exists()
    else _PAPER_IMPL / "fair_comparison_patients.json"
)


@dataclass(frozen=True)
class SliceEntry:
    """Metadata for a single axial CT center slice."""

    patient_id: str
    patient_type: str  # "chest" or "liver"
    dose_pct: int  # 10 for chest, 25 for liver
    slice_name: str
    low_path: str
    full_path: str
    seg_path: str
    low_prev_path: str = ""
    low_next_path: str = ""


def to_hu(img: np.ndarray) -> np.ndarray:
    """Convert +1024-offset slices to HU if needed (matches U-Net/dataset.py)."""
    img_min = float(img.min())
    img_max = float(img.max())
    if img_min >= 0.0 and img_max > 3000.0:
        return img - 1024.0
    return img


def normalize_hu_window(img: np.ndarray) -> np.ndarray:
    """Normalize HU image clipped to [-1024, 3072] into [0.0, 1.0] float32."""
    img_hu = to_hu(img.astype(np.float32, copy=False))
    img_hu = np.clip(img_hu, HU_MIN, HU_MAX)
    return ((img_hu - HU_MIN) / HU_RANGE).astype(np.float32, copy=False)


def load_cohort_patients(
    comparison_file: str | Path = DEFAULT_COHORT_FILE,
    split_key: str = "train_30",
) -> Tuple[List[str], List[str], List[str]]:
    """Load patient IDs from fair_comparison_patients.json."""
    with open(comparison_file, "r", encoding="utf-8") as f:
        config = json.load(f)

    if split_key not in config:
        raise KeyError(f"Split key '{split_key}' not found in {comparison_file}")

    cohort = config[split_key]
    if isinstance(cohort, dict) and "patients" in cohort:
        patients = list(cohort["patients"])
        chest = [p for p in patients if str(p).startswith("C")]
        liver = [p for p in patients if str(p).startswith("L")]
    elif isinstance(cohort, dict):
        chest = list(cohort.get("chest", []))
        liver = list(cohort.get("liver", []))
        patients = chest + liver
    elif isinstance(cohort, list):
        patients = list(cohort)
        chest = [p for p in patients if str(p).startswith("C")]
        liver = [p for p in patients if str(p).startswith("L")]
    else:
        raise ValueError(f"Unsupported cohort format for key '{split_key}'")

    return patients, chest, liver


class LDCTSliceStore:
    """Stores paired LDCT/NDCT slices with optional RAM preloading for fast RL episodes."""

    def __init__(
        self,
        root_dir: str | Path = DEFAULT_DATA_ROOT,
        comparison_file: str | Path = DEFAULT_COHORT_FILE,
        split_key: str = "train_30",
        preload: bool = False,
        preload_context: bool = False,
        max_slices_per_patient: int = 0,
        patient_subset: Optional[Sequence[str]] = None,
    ):
        self.root_dir = Path(root_dir)
        self.comparison_file = Path(comparison_file)
        self.split_key = split_key
        self.preload = preload
        self.preload_context = preload_context

        patients, _, _ = load_cohort_patients(self.comparison_file, split_key)
        if patient_subset is not None:
            allowed = set(patient_subset)
            patients = [p for p in patients if p in allowed]

        self.patients = patients
        self.entries: List[SliceEntry] = []

        for pid in patients:
            patient_dir = self.root_dir / pid
            if not patient_dir.is_dir():
                continue

            raw_slices: List[Tuple[str, str, str, str]] = []
            patient_type = "chest" if pid.startswith("C") else "liver"
            dose_pct = 10 if patient_type == "chest" else 25

            for slice_name in sorted(os.listdir(patient_dir)):
                slice_dir = patient_dir / slice_name
                if not slice_dir.is_dir() or not slice_name.startswith("slice_"):
                    continue
                low_path = slice_dir / "low_dose.npy"
                full_path = slice_dir / "full_dose.npy"
                seg_path = slice_dir / "segmentation.npy"
                if low_path.exists() and full_path.exists():
                    raw_slices.append(
                        (
                            slice_name,
                            str(low_path),
                            str(full_path),
                            str(seg_path) if seg_path.exists() else "",
                        )
                    )

            # Match U-Net & CoreDiff protocol: drop first and last slice per patient, keeping neighbor paths.
            if len(raw_slices) > 2:
                center_entries = [
                    SliceEntry(
                        patient_id=pid,
                        patient_type=patient_type,
                        dose_pct=dose_pct,
                        slice_name=raw_slices[i][0],
                        low_path=raw_slices[i][1],
                        full_path=raw_slices[i][2],
                        seg_path=raw_slices[i][3],
                        low_prev_path=raw_slices[i - 1][1],
                        low_next_path=raw_slices[i + 1][1],
                    )
                    for i in range(1, len(raw_slices) - 1)
                ]
                if max_slices_per_patient > 0 and len(center_entries) > max_slices_per_patient:
                    idxs = np.linspace(0, len(center_entries) - 1, max_slices_per_patient, dtype=int)
                    center_entries = [center_entries[i] for i in idxs]
                self.entries.extend(center_entries)

        if not self.entries:
            raise RuntimeError(
                f"No slices found for split '{split_key}' under {self.root_dir}"
            )

        self._low_cache: Optional[torch.Tensor] = None
        self._full_cache: Optional[torch.Tensor] = None
        self._ctx_path_to_idx: Dict[str, int] = {}
        self._ctx_low_pool: Optional[torch.Tensor] = None
        if preload_context:
            self._preload_all_with_context()
        elif preload:
            self._preload_all()

    def _preload_all(self) -> None:
        n = len(self.entries)
        low_buf = torch.empty((n, 1, 512, 512), dtype=torch.float32)
        full_buf = torch.empty((n, 1, 512, 512), dtype=torch.float32)
        for i, e in enumerate(self.entries):
            low_np = normalize_hu_window(np.load(e.low_path))
            full_np = normalize_hu_window(np.load(e.full_path))
            low_buf[i, 0] = torch.from_numpy(low_np)
            full_buf[i, 0] = torch.from_numpy(full_np)
        self._low_cache = low_buf
        self._full_cache = full_buf

    def _preload_all_with_context(self) -> None:
        """Cache unique low-dose slices (including z-1/z+1) once without 3x RAM duplication."""
        unique_low_paths: List[str] = []
        path_to_idx: Dict[str, int] = {}
        for e in self.entries:
            for p in (e.low_prev_path, e.low_path, e.low_next_path):
                if p and p not in path_to_idx:
                    path_to_idx[p] = len(unique_low_paths)
                    unique_low_paths.append(p)

        low_pool = torch.empty((len(unique_low_paths), 512, 512), dtype=torch.float32)
        for j, p in enumerate(unique_low_paths):
            low_pool[j] = torch.from_numpy(normalize_hu_window(np.load(p)))

        full_buf = torch.empty((len(self.entries), 1, 512, 512), dtype=torch.float32)
        for i, e in enumerate(self.entries):
            full_buf[i, 0] = torch.from_numpy(normalize_hu_window(np.load(e.full_path)))

        self._ctx_path_to_idx = path_to_idx
        self._ctx_low_pool = low_pool
        self._full_cache = full_buf

    def __len__(self) -> int:
        return len(self.entries)

    def get_pair(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, SliceEntry]:
        """Return (ldct [1, 512, 512], ndct [1, 512, 512], entry) in [0, 1] float32."""
        entry = self.entries[idx]
        if self._low_cache is not None and self._full_cache is not None:
            return self._low_cache[idx].clone(), self._full_cache[idx].clone(), entry
        if self._ctx_low_pool is not None and self._full_cache is not None:
            c_idx = self._ctx_path_to_idx[entry.low_path]
            return self._ctx_low_pool[c_idx].unsqueeze(0).clone(), self._full_cache[idx].clone(), entry

        low_np = normalize_hu_window(np.load(entry.low_path))
        full_np = normalize_hu_window(np.load(entry.full_path))
        return (
            torch.from_numpy(low_np).unsqueeze(0),
            torch.from_numpy(full_np).unsqueeze(0),
            entry,
        )

    def get_context_pair(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, SliceEntry]:
        """Return (ldct_ctx [3, 512, 512] for [z-1, z, z+1], ndct [1, 512, 512], entry)."""
        entry = self.entries[idx]
        if self._ctx_low_pool is not None and self._full_cache is not None:
            p_idx = self._ctx_path_to_idx[entry.low_prev_path]
            c_idx = self._ctx_path_to_idx[entry.low_path]
            n_idx = self._ctx_path_to_idx[entry.low_next_path]
            ctx = torch.stack(
                [self._ctx_low_pool[p_idx], self._ctx_low_pool[c_idx], self._ctx_low_pool[n_idx]],
                dim=0,
            ).clone()
            return ctx, self._full_cache[idx].clone(), entry

        prev_np = normalize_hu_window(np.load(entry.low_prev_path))
        cur_np = normalize_hu_window(np.load(entry.low_path))
        next_np = normalize_hu_window(np.load(entry.low_next_path))
        full_np = normalize_hu_window(np.load(entry.full_path))
        ctx = torch.stack(
            [torch.from_numpy(prev_np), torch.from_numpy(cur_np), torch.from_numpy(next_np)],
            dim=0,
        )
        return ctx, torch.from_numpy(full_np).unsqueeze(0), entry

    def get_segmentation(self, idx: int) -> Optional[np.ndarray]:
        """Load TotalSegmentator (512, 512) int16 organ mask if available."""
        seg_path = self.entries[idx].seg_path
        if seg_path and os.path.exists(seg_path):
            return np.load(seg_path).astype(np.int16, copy=False)
        return None

    def summary(self) -> Dict[str, int]:
        chest_slices = sum(1 for e in self.entries if e.patient_type == "chest")
        liver_slices = len(self.entries) - chest_slices
        return {
            "patients": len(self.patients),
            "slices": len(self.entries),
            "chest_slices": chest_slices,
            "liver_slices": liver_slices,
        }
