"""Evaluation metrics: MPJPE, PA-MPJPE, PCK@0.2/0.5, per-limb breakdown, Macro-F1 & latency."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np
import torch
from sklearn.metrics import f1_score

from shared.schema import ACTIVITY_MAP, COCO_LIMB_GROUPS


def _valid_mask(conf: Optional[np.ndarray], shape: tuple[int, int], conf_thresh: float) -> np.ndarray:
    if conf is None:
        return np.ones(shape, dtype=bool)
    return conf >= conf_thresh


def compute_mpjpe(
    pred: np.ndarray,
    target: np.ndarray,
    conf: Optional[np.ndarray] = None,
    conf_thresh: float = 0.3,
) -> float:
    """Mean Per-Joint Position Error (MPJPE) in normalized torso units."""
    dists = np.linalg.norm(pred - target, axis=-1)  # [N, 17]
    mask = _valid_mask(conf, dists.shape, conf_thresh)
    if not np.any(mask):
        return 0.0
    return float(np.mean(dists[mask]))


def _procrustes_align_single(pred_pts: np.ndarray, target_pts: np.ndarray) -> np.ndarray:
    """Similarity alignment (scale, rotation, translation) of ``pred_pts [K, C]`` to ``target_pts``."""
    mu_p = np.mean(pred_pts, axis=0, keepdims=True)
    mu_t = np.mean(target_pts, axis=0, keepdims=True)
    p0 = pred_pts - mu_p
    t0 = target_pts - mu_t

    norm_p = float(np.linalg.norm(p0))
    norm_t = float(np.linalg.norm(t0))
    if norm_p < 1e-8 or norm_t < 1e-8:
        return pred_pts

    p_unit = p0 / norm_p
    t_unit = t0 / norm_t

    cov = p_unit.T @ t_unit
    u, _, vt = np.linalg.svd(cov)
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        vt[-1, :] *= -1.0
        rot = u @ vt

    scale = norm_t / norm_p
    aligned = (p0 @ rot) * scale + mu_t
    return aligned


def compute_pa_mpjpe(
    pred: np.ndarray,
    target: np.ndarray,
    conf: Optional[np.ndarray] = None,
    conf_thresh: float = 0.3,
) -> float:
    """Procrustes-Aligned MPJPE (PA-MPJPE) across samples ``[N, 17, C]``."""
    n = pred.shape[0]
    errs = []
    for i in range(n):
        mask = _valid_mask(conf[i : i + 1] if conf is not None else None, (1, pred.shape[1]), conf_thresh)[0]
        if int(np.sum(mask)) < 3:
            continue
        aligned = _procrustes_align_single(pred[i, mask], target[i, mask])
        errs.append(float(np.mean(np.linalg.norm(aligned - target[i, mask], axis=-1))))
    return float(np.mean(errs)) if errs else 0.0


def compute_pck(
    pred: np.ndarray,
    target: np.ndarray,
    threshold: float = 0.2,
    conf: Optional[np.ndarray] = None,
    conf_thresh: float = 0.3,
) -> float:
    """Percentage of Correct Keypoints (PCK@threshold) in normalized torso units."""
    dists = np.linalg.norm(pred - target, axis=-1)  # [N, 17]
    mask = _valid_mask(conf, dists.shape, conf_thresh)
    if not np.any(mask):
        return 0.0
    return float(np.mean(dists[mask] <= threshold))


def compute_per_limb_mpjpe(
    pred: np.ndarray,
    target: np.ndarray,
    conf: Optional[np.ndarray] = None,
    conf_thresh: float = 0.3,
) -> Dict[str, float]:
    """Per-limb MPJPE breakdown (torso, upper_limbs, wrists, lower_limbs, ankles, head)."""
    dists = np.linalg.norm(pred - target, axis=-1)  # [N, 17]
    mask = _valid_mask(conf, dists.shape, conf_thresh)
    breakdown: Dict[str, float] = {}
    for limb_name, joint_indices in COCO_LIMB_GROUPS.items():
        sub_d = dists[:, joint_indices]
        sub_m = mask[:, joint_indices]
        breakdown[limb_name] = float(np.mean(sub_d[sub_m])) if np.any(sub_m) else 0.0
    return breakdown


def compute_activity_and_false_alarm_metrics(
    pred_act: np.ndarray,
    true_act: np.ndarray,
) -> Dict[str, float]:
    """Compute activity Macro-F1 and negative-control / empty-room false alarm rate."""
    macro_f1 = float(f1_score(true_act, pred_act, average="macro", zero_division=0))

    neg_id = ACTIVITY_MAP["negative_control"]
    empty_id = ACTIVITY_MAP["empty"]
    neg_mask = (true_act == neg_id) | (true_act == empty_id)
    if np.any(neg_mask):
        # False alarm: predicting an active human class (standing/sitting/walking/fall) on empty/neg_ctrl
        false_alarm_rate = float(np.mean((pred_act[neg_mask] != empty_id) & (pred_act[neg_mask] != neg_id)))
    else:
        false_alarm_rate = 0.0

    return {
        "activity_macro_f1": macro_f1,
        "neg_ctrl_false_alarm_rate": false_alarm_rate,
    }


def measure_inference_latency_ms(
    model: torch.nn.Module,
    sample_csi: torch.Tensor,
    sample_dfs: Optional[torch.Tensor],
    sample_coords: torch.Tensor,
    n_warmup: int = 5,
    n_iters: int = 30,
) -> float:
    """Measure single-window forward-pass latency in milliseconds."""
    model.eval()
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(sample_csi, sample_dfs, sample_coords)
        if sample_csi.is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = model(sample_csi, sample_dfs, sample_coords)
        if sample_csi.is_cuda:
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return float(elapsed_ms / max(n_iters, 1))


def evaluate_pose_predictions(
    pred_pose: np.ndarray,
    target_pose: np.ndarray,
    pose_conf: Optional[np.ndarray] = None,
    pred_act: Optional[np.ndarray] = None,
    true_act: Optional[np.ndarray] = None,
    conf_thresh: float = 0.3,
) -> Dict[str, Any]:
    """Compute all pose and activity evaluation metrics in one dictionary."""
    res: Dict[str, Any] = {
        "mpjpe": compute_mpjpe(pred_pose, target_pose, pose_conf, conf_thresh),
        "pa_mpjpe": compute_pa_mpjpe(pred_pose, target_pose, pose_conf, conf_thresh),
        "pck@0.2": compute_pck(pred_pose, target_pose, 0.2, pose_conf, conf_thresh),
        "pck@0.5": compute_pck(pred_pose, target_pose, 0.5, pose_conf, conf_thresh),
        "per_limb_mpjpe": compute_per_limb_mpjpe(pred_pose, target_pose, pose_conf, conf_thresh),
    }
    if pred_act is not None and true_act is not None:
        res.update(compute_activity_and_false_alarm_metrics(pred_act, true_act))
    return res


# ---------------------------------------------------------------------------
# 3D Pose Metrics in Millimeters (H36M-17 Upgrade v2)
# ---------------------------------------------------------------------------

def mpjpe_mm(
    pred: np.ndarray,
    gt: np.ndarray,
    conf: Optional[np.ndarray] = None,
    conf_thresh: float = 0.3,
) -> float:
    """Root-relative 3D MPJPE in millimeters (assumes ``pred`` and ``gt`` in meters)."""
    return compute_mpjpe(pred, gt, conf=conf, conf_thresh=conf_thresh) * 1000.0


def pa_mpjpe_mm(
    pred: np.ndarray,
    gt: np.ndarray,
    conf: Optional[np.ndarray] = None,
    conf_thresh: float = 0.3,
) -> float:
    """3D Kabsch Procrustes-Aligned MPJPE in millimeters (with ``det(R) = +1``)."""
    return compute_pa_mpjpe(pred, gt, conf=conf, conf_thresh=conf_thresh) * 1000.0


def n_mpjpe_mm(
    pred: np.ndarray,
    gt: np.ndarray,
    conf: Optional[np.ndarray] = None,
    conf_thresh: float = 0.3,
) -> float:
    """Scale-only normalized 3D MPJPE in millimeters."""
    n = pred.shape[0]
    errs = []
    for i in range(n):
        mask = _valid_mask(conf[i : i + 1] if conf is not None else None, (1, pred.shape[1]), conf_thresh)[0]
        if int(np.sum(mask)) < 2:
            continue
        p = pred[i, mask]
        g = gt[i, mask]
        denom = float(np.sum(p ** 2))
        scale = float(np.sum(p * g) / denom) if denom > 1e-8 else 1.0
        errs.append(float(np.mean(np.linalg.norm(scale * p - g, axis=-1))) * 1000.0)
    return float(np.mean(errs)) if errs else 0.0


def pck_3d(
    pred: np.ndarray,
    gt: np.ndarray,
    threshold_mm: float = 150.0,
    conf: Optional[np.ndarray] = None,
    conf_thresh: float = 0.3,
) -> float:
    """3D Percentage of Correct Keypoints within ``threshold_mm``."""
    return compute_pck(pred, gt, threshold=threshold_mm / 1000.0, conf=conf, conf_thresh=conf_thresh)


def mpjve_mm(pred_seq: np.ndarray, gt_seq: np.ndarray) -> float:
    """Mean Per-Joint Velocity Error (MPJVE) in mm/frame across consecutive frames."""
    if pred_seq.shape[0] < 2:
        return 0.0
    v_pred = pred_seq[1:] - pred_seq[:-1]
    v_gt = gt_seq[1:] - gt_seq[:-1]
    return float(np.mean(np.linalg.norm(v_pred - v_gt, axis=-1)) * 1000.0)
