"""Shared COCO-17 -> H36M-17 mapping, bone lengths, and 6D rotation <-> rotation matrix math."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from shared.schema import H36M_BONES, NUM_H36M_BONES, NUM_H36M_JOINTS


def coco17_to_h36m17(
    kp_2d: np.ndarray,
    conf: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert COCO-17 keypoints ``[..., 17, C]`` and confidences ``[..., 17]`` to H36M-17.

    H36M-17 order:
        0: Pelvis, 1: RHip, 2: RKnee, 3: RAnkle, 4: LHip, 5: LKnee, 6: LAnkle,
        7: Spine, 8: Thorax, 9: Neck/Nose, 10: Head,
        11: LShoulder, 12: LElbow, 13: LWrist, 14: RShoulder, 15: RElbow, 16: RWrist.
    """
    lead_shape = kp_2d.shape[:-2]
    c_dim = kp_2d.shape[-1]
    out_kp = np.zeros((*lead_shape, NUM_H36M_JOINTS, c_dim), dtype=np.float32)
    out_conf = np.zeros((*lead_shape, NUM_H36M_JOINTS), dtype=np.float32)

    pelvis = 0.5 * (kp_2d[..., 11, :] + kp_2d[..., 12, :])
    thorax = 0.5 * (kp_2d[..., 5, :] + kp_2d[..., 6, :])
    spine = 0.5 * (pelvis + thorax)
    head = 0.5 * (kp_2d[..., 3, :] + kp_2d[..., 4, :])

    out_kp[..., 0, :] = pelvis
    out_kp[..., 1, :] = kp_2d[..., 12, :]  # RHip
    out_kp[..., 2, :] = kp_2d[..., 14, :]  # RKnee
    out_kp[..., 3, :] = kp_2d[..., 16, :]  # RAnkle
    out_kp[..., 4, :] = kp_2d[..., 11, :]  # LHip
    out_kp[..., 5, :] = kp_2d[..., 13, :]  # LKnee
    out_kp[..., 6, :] = kp_2d[..., 15, :]  # LAnkle
    out_kp[..., 7, :] = spine
    out_kp[..., 8, :] = thorax
    out_kp[..., 9, :] = kp_2d[..., 0, :]   # Neck/Nose
    out_kp[..., 10, :] = head
    out_kp[..., 11, :] = kp_2d[..., 5, :]  # LShoulder
    out_kp[..., 12, :] = kp_2d[..., 7, :]  # LElbow
    out_kp[..., 13, :] = kp_2d[..., 9, :]  # LWrist
    out_kp[..., 14, :] = kp_2d[..., 6, :]  # RShoulder
    out_kp[..., 15, :] = kp_2d[..., 8, :]  # RElbow
    out_kp[..., 16, :] = kp_2d[..., 10, :] # RWrist

    out_conf[..., 0] = np.minimum(conf[..., 11], conf[..., 12])
    out_conf[..., 1] = conf[..., 12]
    out_conf[..., 2] = conf[..., 14]
    out_conf[..., 3] = conf[..., 16]
    out_conf[..., 4] = conf[..., 11]
    out_conf[..., 5] = conf[..., 13]
    out_conf[..., 6] = conf[..., 15]
    out_conf[..., 8] = np.minimum(conf[..., 5], conf[..., 6])
    out_conf[..., 7] = np.minimum(out_conf[..., 0], out_conf[..., 8])
    out_conf[..., 9] = conf[..., 0]
    out_conf[..., 10] = 0.5 * (conf[..., 3] + conf[..., 4])
    out_conf[..., 11] = conf[..., 5]
    out_conf[..., 12] = conf[..., 7]
    out_conf[..., 13] = conf[..., 9]
    out_conf[..., 14] = conf[..., 6]
    out_conf[..., 15] = conf[..., 8]
    out_conf[..., 16] = conf[..., 10]

    return out_kp, out_conf


def compute_h36m_bone_lengths(pose_3d: np.ndarray) -> np.ndarray:
    """Compute Euclidean bone lengths ``[..., 16]`` from H36M-17 3D joints ``[..., 17, 3]``."""
    src = [b[0] for b in H36M_BONES]
    dst = [b[1] for b in H36M_BONES]
    diff = pose_3d[..., dst, :] - pose_3d[..., src, :]  # [..., 16, 3]
    return np.linalg.norm(diff, axis=-1).astype(np.float32)


def rot6d_to_rotmat_np(rot6d: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Convert Zhou et al. continuous 6D rotation ``[..., 6]`` to ``SO(3)`` ``[..., 3, 3]``."""
    a1 = rot6d[..., 0:3]
    a2 = rot6d[..., 3:6]

    b1 = a1 / np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), eps)
    dot = np.sum(b1 * a2, axis=-1, keepdims=True)
    b2_raw = a2 - dot * b1
    b2 = b2_raw / np.maximum(np.linalg.norm(b2_raw, axis=-1, keepdims=True), eps)
    b3 = np.cross(b1, b2, axis=-1)

    return np.stack([b1, b2, b3], axis=-1).astype(np.float32)


def rotmat_to_rot6d_np(rotmat: np.ndarray) -> np.ndarray:
    """Extract first two columns of ``[..., 3, 3]`` rotation matrix as ``[..., 6]``."""
    return np.concatenate([rotmat[..., :, 0], rotmat[..., :, 1]], axis=-1).astype(np.float32)


def pose_3d_to_bone_rot_6d(pose_3d: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Convert H36M-17 3D pose ``[..., 17, 3]`` into per-bone 6D orientations ``[..., 16, 6]``.

    Each bone's first basis column ``b1`` aligns with the unit child-minus-parent
    direction vector, and ``b2`` is an orthonormalized reference vector.
    """
    src = [b[0] for b in H36M_BONES]
    dst = [b[1] for b in H36M_BONES]
    diff = pose_3d[..., dst, :] - pose_3d[..., src, :]  # [..., 16, 3]
    b1 = diff / np.maximum(np.linalg.norm(diff, axis=-1, keepdims=True), eps)

    # Choose a non-collinear reference vector for Gram-Schmidt
    ref_x = np.zeros_like(b1)
    ref_x[..., 0] = 1.0
    ref_y = np.zeros_like(b1)
    ref_y[..., 1] = 1.0
    use_y = np.abs(b1[..., 0:1]) > 0.9
    ref = np.where(use_y, ref_y, ref_x)

    b2_raw = ref - np.sum(b1 * ref, axis=-1, keepdims=True) * b1
    b2 = b2_raw / np.maximum(np.linalg.norm(b2_raw, axis=-1, keepdims=True), eps)
    return np.concatenate([b1, b2], axis=-1).astype(np.float32)  # [..., 16, 6]
