"""Zero-leakage group-based dataset splitters: Temporal, LOSO, and LORO."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import h5py
import numpy as np


@dataclass(frozen=True)
class SplitIndices:
    """Disjoint sample index arrays for train, validation, and test partitions."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    mode: str


def _verify_disjoint_sessions(
    session_ids: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> None:
    s_tr = set(np.unique(session_ids[train_idx]).tolist())
    s_va = set(np.unique(session_ids[val_idx]).tolist())
    s_te = set(np.unique(session_ids[test_idx]).tolist())

    if s_tr & s_va:
        raise AssertionError(f"Session leakage between train and val: {s_tr & s_va}")
    if s_tr & s_te:
        raise AssertionError(f"Session leakage between train and test: {s_tr & s_te}")
    if s_va & s_te:
        raise AssertionError(f"Session leakage between val and test: {s_va & s_te}")


def make_group_splits(
    h5_path: str,
    mode: str = "loro",
    val_fraction: float = 0.15,
    test_fraction: float = 0.20,
    seed: int = 42,
    test_group_id: Optional[int] = None,
) -> SplitIndices:
    """Create leakage-free train/val/test index arrays from an HDF5 dataset.

    Modes:
        - ``temporal``: Splits by chronological ``session_id`` order.
        - ``loso``: Leave-One-Subject-Out (holds out a subject for test, another for val).
        - ``loro``: Leave-One-Room-Out (holds out a room for test, another for val).
    """
    with h5py.File(h5_path, "r") as hf:
        session_id = hf["session_id"][:]
        room_id = hf["room_id"][:]
        subject_id = hf["subject_id"][:]

    rng = np.random.default_rng(seed)
    unique_sessions = np.sort(np.unique(session_id))
    if len(unique_sessions) < 3:
        raise ValueError(
            f"Need at least 3 distinct sessions for train/val/test splits, got {len(unique_sessions)}."
        )

    if mode == "temporal":
        n_sess = len(unique_sessions)
        n_test = max(1, int(round(n_sess * test_fraction)))
        n_val = max(1, int(round(n_sess * val_fraction)))
        if n_test + n_val >= n_sess:
            n_test = 1
            n_val = 1
        train_sess = unique_sessions[: n_sess - n_val - n_test]
        val_sess = unique_sessions[n_sess - n_val - n_test : n_sess - n_test]
        test_sess = unique_sessions[n_sess - n_test :]

        train_idx = np.where(np.isin(session_id, train_sess))[0]
        val_idx = np.where(np.isin(session_id, val_sess))[0]
        test_idx = np.where(np.isin(session_id, test_sess))[0]

    elif mode in ("loso", "loro"):
        group_arr = subject_id if mode == "loso" else room_id
        valid_groups = np.sort(np.unique(group_arr[group_arr >= 0]))
        if len(valid_groups) < 2:
            # Fallback to session-grouped split if only 1 room/subject is present
            return make_group_splits(
                h5_path, mode="temporal", val_fraction=val_fraction, test_fraction=test_fraction, seed=seed
            )

        if test_group_id is not None and test_group_id in valid_groups:
            te_group = int(test_group_id)
        else:
            te_group = int(valid_groups[-1])

        remaining_groups = [int(g) for g in valid_groups if int(g) != te_group]
        if len(remaining_groups) >= 2:
            va_group = remaining_groups[-1]
            tr_groups = remaining_groups[:-1]
            train_mask = np.isin(group_arr, tr_groups)
            val_mask = group_arr == va_group
        else:
            # Only 2 groups: split sessions of the training group into train/val
            rem_sess = np.unique(session_id[group_arr == remaining_groups[0]])
            if len(rem_sess) >= 2:
                rng.shuffle(rem_sess)
                val_sess = rem_sess[:1]
                train_sess = rem_sess[1:]
                train_mask = np.isin(session_id, train_sess)
                val_mask = np.isin(session_id, val_sess)
            else:
                train_mask = group_arr == remaining_groups[0]
                val_mask = group_arr == remaining_groups[0]

        test_mask = group_arr == te_group
        train_idx = np.where(train_mask)[0]
        val_idx = np.where(val_mask)[0]
        test_idx = np.where(test_mask)[0]
    else:
        raise ValueError(f"Unsupported split mode '{mode}'; expected temporal|loso|loro.")

    _verify_disjoint_sessions(session_id, train_idx, val_idx, test_idx)
    return SplitIndices(train=train_idx, val=val_idx, test=test_idx, mode=mode)
