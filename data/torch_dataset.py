"""Indexed HDF5 PyTorch Dataset with RF-specific augmentations and packet-drop simulator."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class CSIPoseHDF5Dataset(Dataset):
    """Lazy-loading PyTorch Dataset reading standardized HDF5 windows.

    Applies optional RF augmentations during training:
        - Random circular time shift along ``T``
        - Additive Gaussian SNR noise
        - Random subcarrier dropout
        - Configurable random packet-drop simulation (0% to 50%)
    """

    def __init__(
        self,
        h5_path: str | Path,
        indices: Optional[Sequence[int] | np.ndarray] = None,
        augment: bool = False,
        time_shift_max: int = 8,
        snr_db_range: Tuple[float, float] = (15.0, 30.0),
        subcarrier_drop_prob: float = 0.10,
        packet_drop_rate: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.h5_path = str(h5_path)
        self.augment = bool(augment)
        self.time_shift_max = int(time_shift_max)
        self.snr_db_range = (float(snr_db_range[0]), float(snr_db_range[1]))
        self.subcarrier_drop_prob = float(subcarrier_drop_prob)
        self.packet_drop_rate = float(np.clip(packet_drop_rate, 0.0, 0.5))
        self.rng = np.random.default_rng(seed)

        with h5py.File(self.h5_path, "r") as hf:
            n_total = int(hf["csi"].shape[0])
        if indices is None:
            self.indices = np.arange(n_total, dtype=np.int64)
        else:
            self.indices = np.asarray(indices, dtype=np.int64)

        self._hf: Optional[h5py.File] = None

    def _get_file(self) -> h5py.File:
        if self._hf is None:
            self._hf = h5py.File(self.h5_path, "r")
        return self._hf

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def _apply_packet_drop(self, csi: np.ndarray, drop_rate: float) -> np.ndarray:
        """Simulate random packet drops along time axis T with zero-order hold."""
        if drop_rate <= 0.0:
            return csi
        out = csi.copy()
        t_len = out.shape[2]
        drop_mask = self.rng.random(t_len) < drop_rate
        drop_mask[0] = False
        for t in range(1, t_len):
            if drop_mask[t]:
                out[:, :, t, :] = out[:, :, t - 1, :]
        return out

    def _apply_augmentations(self, csi: np.ndarray, dfs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # 1. Circular time shift
        if self.time_shift_max > 0:
            shift = int(self.rng.integers(-self.time_shift_max, self.time_shift_max + 1))
            if shift != 0:
                csi = np.roll(csi, shift=shift, axis=2)

        # 2. Additive Gaussian SNR noise
        snr_db = float(self.rng.uniform(self.snr_db_range[0], self.snr_db_range[1]))
        sig_power = float(np.mean(csi ** 2)) + 1e-8
        noise_std = np.sqrt(sig_power / (10.0 ** (snr_db / 10.0)))
        csi = csi + self.rng.normal(0.0, noise_std, size=csi.shape).astype(np.float32)

        # 3. Random subcarrier dropout
        if self.subcarrier_drop_prob > 0.0:
            k_len = csi.shape[3]
            keep_k = (self.rng.random(k_len) >= self.subcarrier_drop_prob).astype(np.float32)
            csi = csi * keep_k[None, None, None, :]

        return csi, dfs

    def __getitem__(self, item: int) -> Dict[str, torch.Tensor]:
        hf = self._get_file()
        idx = int(self.indices[item])

        csi = hf["csi"][idx].astype(np.float32)             # [3, 2, T, K]
        dfs = hf["dfs"][idx].astype(np.float32)             # [3, F, T_spec]
        pose = hf["pose"][idx].astype(np.float32)           # [17, C]
        pose_conf = hf["pose_conf"][idx].astype(np.float32) # [17]
        node_coords = hf["node_coords"][idx].astype(np.float32)  # [3, 3]
        room_id = int(hf["room_id"][idx])
        subject_id = int(hf["subject_id"][idx])
        session_id = int(hf["session_id"][idx])
        activity_id = int(hf["activity_id"][idx])

        if self.packet_drop_rate > 0.0:
            csi = self._apply_packet_drop(csi, self.packet_drop_rate)
        if self.augment:
            csi, dfs = self._apply_augmentations(csi, dfs)

        return {
            "csi": torch.from_numpy(csi),
            "dfs": torch.from_numpy(dfs),
            "pose": torch.from_numpy(pose),
            "pose_conf": torch.from_numpy(pose_conf),
            "node_coords": torch.from_numpy(node_coords),
            "room_id": torch.tensor(room_id, dtype=torch.long),
            "subject_id": torch.tensor(subject_id, dtype=torch.long),
            "session_id": torch.tensor(session_id, dtype=torch.long),
            "activity_id": torch.tensor(activity_id, dtype=torch.long),
        }

    def close(self) -> None:
        if self._hf is not None:
            self._hf.close()
            self._hf = None
