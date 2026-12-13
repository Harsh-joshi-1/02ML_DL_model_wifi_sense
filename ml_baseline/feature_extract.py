"""Statistical, spectral, and cross-node envelope feature extraction for LightGBM."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.stats import skew


def extract_window_features(csi_win: np.ndarray, fs_hz: float = 100.0) -> np.ndarray:
    """Extract tabular RF features from one window ``csi_win [3, 2, T, K]``.

    Features:
        - Per-node, per-channel (amp, phase) time-domain stats: mean, std, IQR, skewness
          aggregated across subcarriers (mean & std of subcarrier stats).
        - Per-node amplitude FFT band energies (0.2-2 Hz, 2-5 Hz, 5-15 Hz).
        - Pairwise cross-node amplitude envelope Pearson correlations (0-1, 0-2, 1-2).
    """
    n_nodes, n_ch, t_len, _ = csi_win.shape
    feats = []

    envelopes = []
    freqs = np.fft.rfftfreq(t_len, d=1.0 / fs_hz)
    bands = ((0.2, 2.0), (2.0, 5.0), (5.0, 15.0))

    for nid in range(n_nodes):
        for ch in range(n_ch):
            x = csi_win[nid, ch]  # [T, K]
            m = np.mean(x, axis=0)
            s = np.std(x, axis=0)
            q75, q25 = np.percentile(x, [75, 25], axis=0)
            iqr = q75 - q25
            sk = np.nan_to_num(skew(x, axis=0, bias=False), nan=0.0)
            for stat in (m, s, iqr, sk):
                feats.extend([float(np.mean(stat)), float(np.std(stat))])

        # Amplitude envelope & FFT band energies
        env = np.mean(np.abs(csi_win[nid, 0]), axis=-1)  # [T]
        envelopes.append(env)
        fft_pow = np.abs(np.fft.rfft(env - np.mean(env))) ** 2
        total_pow = float(np.sum(fft_pow)) + 1e-8
        for f_lo, f_hi in bands:
            mask = (freqs >= f_lo) & (freqs < f_hi)
            feats.append(float(np.sum(fft_pow[mask]) / total_pow))

    # Pairwise cross-node envelope correlations
    for i, j in ((0, 1), (0, 2), (1, 2)):
        ei = envelopes[i] - np.mean(envelopes[i])
        ej = envelopes[j] - np.mean(envelopes[j])
        denom = (np.linalg.norm(ei) * np.linalg.norm(ej)) + 1e-8
        corr = float(np.dot(ei, ej) / denom)
        feats.append(corr)

    return np.asarray(feats, dtype=np.float32)


def extract_batch_features(csi_batch: np.ndarray, fs_hz: float = 100.0) -> np.ndarray:
    """Extract tabular feature matrix ``[N, D_feat]`` from ``csi_batch [N, 3, 2, T, K]``."""
    return np.stack([extract_window_features(csi_batch[i], fs_hz=fs_hz) for i in range(len(csi_batch))], axis=0)
