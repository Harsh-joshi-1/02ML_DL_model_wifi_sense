"""Single source of truth for the multistatic Wi-Fi CSI + AlphaPose HDF5 contract.

Physical-Layer Constraint:
    Each ESP32 / ESP32-S3 node operates on a single 2.4 GHz RF chain
    (lambda ~= 0.125 m) with an independent crystal oscillator. Carrier Frequency
    Offset (CFO), Sampling Frequency Offset (SFO), Packet Detection Delay (PDD),
    and PLL phase offsets do NOT cancel across boards. Therefore:
      - Phase sanitization MUST be performed intra-node only.
      - Cross-node fusion MUST occur in representation space conditioned on
        each node's physical (x, y, z) coordinates relative to the TX router.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import h5py
import numpy as np

# ---------------------------------------------------------------------------
# Physical & Sampling Constants
# ---------------------------------------------------------------------------
RF_FREQUENCY_HZ: float = 2.4e9
RF_WAVELENGTH_M: float = 0.125
NUM_NODES: int = 3
NUM_CSI_CHANNELS: int = 2
CSI_CHANNEL_AMPLITUDE: int = 0
CSI_CHANNEL_PHASE: int = 1

DEFAULT_SAMPLE_RATE_HZ: float = 100.0
DEFAULT_WINDOW_LEN: int = 100  # T = 100 samples (1.0 s at 100 Hz)
DEFAULT_STRIDE: int = 10       # 0.1 s hop between windows
DEFAULT_NUM_SUBCARRIERS: int = 52
SUPPORTED_SUBCARRIER_COUNTS: Tuple[int, ...] = (52, 56, 64)

# ---------------------------------------------------------------------------
# COCO-17 Keypoint Topology
# ---------------------------------------------------------------------------
NUM_COCO_JOINTS: int = 17

COCO_KEYPOINT_NAMES: Tuple[str, ...] = (
    "nose",            # 0
    "left_eye",        # 1
    "right_eye",       # 2
    "left_ear",        # 3
    "right_ear",       # 4
    "left_shoulder",   # 5
    "right_shoulder",  # 6
    "left_elbow",      # 7
    "right_elbow",     # 8
    "left_wrist",      # 9
    "right_wrist",     # 10
    "left_hip",        # 11
    "right_hip",       # 12
    "left_knee",       # 13
    "right_knee",      # 14
    "left_ankle",      # 15
    "right_ankle",     # 16
)

SHOULDER_INDICES: Tuple[int, int] = (5, 6)
WRIST_INDICES: Tuple[int, int] = (9, 10)
HIP_INDICES: Tuple[int, int] = (11, 12)

# Standard COCO-17 skeletal edges (parent, child)
COCO_BONES: Tuple[Tuple[int, int], ...] = (
    (0, 1),   # nose -> left_eye
    (0, 2),   # nose -> right_eye
    (1, 3),   # left_eye -> left_ear
    (2, 4),   # right_eye -> right_ear
    (5, 6),   # left_shoulder -> right_shoulder
    (5, 7),   # left_shoulder -> left_elbow
    (7, 9),   # left_elbow -> left_wrist
    (6, 8),   # right_shoulder -> right_elbow
    (8, 10),  # right_elbow -> right_wrist
    (5, 11),  # left_shoulder -> left_hip
    (6, 12),  # right_shoulder -> right_hip
    (11, 12), # left_hip -> right_hip
    (11, 13), # left_hip -> left_knee
    (13, 15), # left_knee -> left_ankle
    (12, 14), # right_hip -> right_knee
    (14, 16), # right_knee -> right_ankle
)

# Anatomical limb groupings for fine-grained evaluation (COCO-17)
COCO_LIMB_GROUPS: Dict[str, Tuple[int, ...]] = {
    "head": (0, 1, 2, 3, 4),
    "torso": (5, 6, 11, 12),
    "upper_limbs": (5, 6, 7, 8, 9, 10),
    "wrists": (9, 10),
    "lower_limbs": (11, 12, 13, 14, 15, 16),
    "ankles": (15, 16),
}

# ---------------------------------------------------------------------------
# H36M-17 3D Skeleton Topology & Kinematic Tree (Upgrade v2)
# ---------------------------------------------------------------------------
NUM_H36M_JOINTS: int = 17
NUM_H36M_BONES: int = 16

H36M_KEYPOINT_NAMES: Tuple[str, ...] = (
    "pelvis",     # 0 (root)
    "r_hip",      # 1
    "r_knee",     # 2
    "r_ankle",    # 3
    "l_hip",      # 4
    "l_knee",     # 5
    "l_ankle",    # 6
    "spine",      # 7
    "thorax",     # 8
    "neck_nose",  # 9
    "head",       # 10
    "l_shoulder", # 11
    "l_elbow",    # 12
    "l_wrist",    # 13
    "r_shoulder", # 14
    "r_elbow",    # 15
    "r_wrist",    # 16
)

# Directed kinematic tree parent indices (-1 for root Pelvis)
H36M_PARENT_INDICES: Tuple[int, ...] = (
    -1,  # 0: Pelvis
    0,   # 1: RHip <- Pelvis
    1,   # 2: RKnee <- RHip
    2,   # 3: RAnkle <- RKnee
    0,   # 4: LHip <- Pelvis
    4,   # 5: LKnee <- LHip
    5,   # 6: LAnkle <- LKnee
    0,   # 7: Spine <- Pelvis
    7,   # 8: Thorax <- Spine
    8,   # 9: Neck/Nose <- Thorax
    9,   # 10: Head <- Neck/Nose
    8,   # 11: LShoulder <- Thorax
    11,  # 12: LElbow <- LShoulder
    12,  # 13: LWrist <- LElbow
    8,   # 14: RShoulder <- Thorax
    14,  # 15: RElbow <- RShoulder
    15,  # 16: RWrist <- RElbow
)

# 16 directed (parent, child) bone pairs corresponding to child joints 1..16
H36M_BONES: Tuple[Tuple[int, int], ...] = tuple(
    (H36M_PARENT_INDICES[child], child) for child in range(1, NUM_H36M_JOINTS)
)

H36M_LIMB_GROUPS: Dict[str, Tuple[int, ...]] = {
    "torso": (0, 7, 8),
    "head": (9, 10),
    "upper_arms": (11, 12, 14, 15),
    "wrists": (13, 16),
    "thighs": (1, 2, 4, 5),
    "ankles": (3, 6),
}

# Canonical adult H36M-17 bone lengths in meters (children 1..16)
CANONICAL_H36M_BONE_LENGTHS_M: Tuple[float, ...] = (
    0.13,  # 0->1 Pelvis->RHip
    0.42,  # 1->2 RHip->RKnee
    0.41,  # 2->3 RKnee->RAnkle
    0.13,  # 0->4 Pelvis->LHip
    0.42,  # 4->5 LHip->LKnee
    0.41,  # 5->6 LKnee->LAnkle
    0.26,  # 0->7 Pelvis->Spine
    0.26,  # 7->8 Spine->Thorax
    0.15,  # 8->9 Thorax->Neck/Nose
    0.12,  # 9->10 Neck/Nose->Head
    0.19,  # 8->11 Thorax->LShoulder
    0.28,  # 11->12 LShoulder->LElbow
    0.25,  # 12->13 LElbow->LWrist
    0.19,  # 8->14 Thorax->RShoulder
    0.28,  # 14->15 RShoulder->RElbow
    0.25,  # 15->16 RElbow->RWrist
)

# ---------------------------------------------------------------------------
# Activity & Session Taxonomy
# ---------------------------------------------------------------------------
ACTIVITY_MAP: Dict[str, int] = {
    "empty": 0,
    "standing": 1,
    "sitting": 2,
    "walking": 3,
    "fall": 4,
    "negative_control": 5,
}
ACTIVITY_ID_TO_NAME: Dict[int, str] = {v: k for k, v in ACTIVITY_MAP.items()}

SESSION_TYPES: Tuple[str, ...] = (
    "active",
    "empty_baseline",
    "negative_control",
)


@dataclass(frozen=True)
class HDF5DatasetSpec:
    """Contract specification for a single HDF5 dataset array."""

    name: str
    dtype: str
    ndim: int
    shape_description: str


HDF5_DATASET_SPECS: Dict[str, HDF5DatasetSpec] = {
    "csi": HDF5DatasetSpec(
        name="csi",
        dtype="float32",
        ndim=5,
        shape_description="[N, 3, 2, T, K] (3 nodes, [amp, sanitized_phase], T=100, K=52/56)",
    ),
    "dfs": HDF5DatasetSpec(
        name="dfs",
        dtype="float32",
        ndim=4,
        shape_description="[N, 3, F, T_spec] (per-node PCA-denoised STFT DFS spectrogram)",
    ),
    "pose": HDF5DatasetSpec(
        name="pose",
        dtype="float32",
        ndim=3,
        shape_description="[N, 17, C] (hip-centered, torso-scaled COCO-17; C=2 or 3)",
    ),
    "pose_conf": HDF5DatasetSpec(
        name="pose_conf",
        dtype="float32",
        ndim=2,
        shape_description="[N, 17] (AlphaPose per-joint confidence in [0, 1])",
    ),
    "node_coords": HDF5DatasetSpec(
        name="node_coords",
        dtype="float32",
        ndim=3,
        shape_description="[N, 3, 3] (physical (x, y, z) meters of ESP32 nodes relative to router)",
    ),
    "room_id": HDF5DatasetSpec(
        name="room_id",
        dtype="int64",
        ndim=1,
        shape_description="[N] (room integer identifier)",
    ),
    "subject_id": HDF5DatasetSpec(
        name="subject_id",
        dtype="int64",
        ndim=1,
        shape_description="[N] (subject integer identifier; -1 if empty/negative_control)",
    ),
    "session_id": HDF5DatasetSpec(
        name="session_id",
        dtype="int64",
        ndim=1,
        shape_description="[N] (unique recording session identifier for leakage-free splits)",
    ),
    "activity_id": HDF5DatasetSpec(
        name="activity_id",
        dtype="int64",
        ndim=1,
        shape_description="[N] (activity class integer from ACTIVITY_MAP)",
    ),
}

OPTIONAL_3D_HDF5_SPECS: Dict[str, HDF5DatasetSpec] = {
    "pose_3d": HDF5DatasetSpec(
        name="pose_3d",
        dtype="float32",
        ndim=3,
        shape_description="[N, 17, 3] (root-relative H36M-17 3D meters, Pelvis at [0,0,0])",
    ),
    "bone_lengths": HDF5DatasetSpec(
        name="bone_lengths",
        dtype="float32",
        ndim=2,
        shape_description="[N, 16] (Euclidean length of each H36M-17 child-to-parent bone)",
    ),
    "pose_rot_6d": HDF5DatasetSpec(
        name="pose_rot_6d",
        dtype="float32",
        ndim=3,
        shape_description="[N, 16, 6] (continuous 6D bone-orientation targets)",
    ),
}

UNLABELED_MAE_HDF5_SPECS: Dict[str, HDF5DatasetSpec] = {
    "csi": HDF5_DATASET_SPECS["csi"],
    "dfs": HDF5_DATASET_SPECS["dfs"],
    "node_coords": HDF5_DATASET_SPECS["node_coords"],
    "room_id": HDF5_DATASET_SPECS["room_id"],
}


def validate_unlabeled_hdf5_file(h5_path: str | Path) -> Dict[str, Any]:
    """Validate an unlabeled CSI-MAE HDF5 file against ``UNLABELED_MAE_HDF5_SPECS``."""
    path = Path(h5_path)
    if not path.exists():
        raise FileNotFoundError(f"Unlabeled HDF5 file not found: {path}")

    with h5py.File(path, "r") as hf:
        n_samples: int | None = None
        shapes: Dict[str, Tuple[int, ...]] = {}
        for key, spec in UNLABELED_MAE_HDF5_SPECS.items():
            if key not in hf:
                raise ValueError(f"Missing dataset '{key}' in unlabeled HDF5 {path}.")
            arr = hf[key][:]
            if str(arr.dtype) != spec.dtype:
                raise ValueError(f"Dataset '{key}' dtype {arr.dtype} != {spec.dtype}.")
            if arr.ndim != spec.ndim:
                raise ValueError(f"Dataset '{key}' ndim {arr.ndim} != {spec.ndim}.")
            if n_samples is None:
                n_samples = int(arr.shape[0])
            elif int(arr.shape[0]) != n_samples:
                raise ValueError(f"Dataset '{key}' N={arr.shape[0]} != {n_samples}.")
            shapes[key] = tuple(arr.shape)
        attrs = dict(hf.attrs.items())

    return {"path": str(path), "num_samples": n_samples or 0, "shapes": shapes, "attrs": attrs}


def validate_sample_tensors(
    data: Mapping[str, np.ndarray],
    expected_num_subcarriers: int | None = None,
    expected_window_len: int | None = DEFAULT_WINDOW_LEN,
) -> int:
    """Validate an in-memory dictionary of HDF5 dataset arrays against the schema.

    Args:
        data: Mapping containing all required HDF5 keys from ``HDF5_DATASET_SPECS``.
        expected_num_subcarriers: Optional expected subcarrier count ``K`` (e.g. 52 or 56).
        expected_window_len: Optional expected window length ``T`` (default 100).

    Returns:
        The validated sample count ``N``.

    Raises:
        ValueError: If any key, dtype, shape, or numeric constraint is violated.
    """
    missing = [key for key in HDF5_DATASET_SPECS if key not in data]
    if missing:
        raise ValueError(f"Missing required HDF5 datasets: {missing}")

    n_samples: int | None = None
    for key, spec in HDF5_DATASET_SPECS.items():
        arr = np.asarray(data[key])
        if str(arr.dtype) != spec.dtype:
            raise ValueError(
                f"Dataset '{key}' has dtype {arr.dtype}, expected {spec.dtype}."
            )
        if arr.ndim != spec.ndim:
            raise ValueError(
                f"Dataset '{key}' has ndim={arr.ndim} (shape={arr.shape}), "
                f"expected ndim={spec.ndim} ({spec.shape_description})."
            )
        if n_samples is None:
            n_samples = int(arr.shape[0])
        elif int(arr.shape[0]) != n_samples:
            raise ValueError(
                f"Dataset '{key}' leading dimension {arr.shape[0]} != N={n_samples}."
            )
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            raise ValueError(f"Dataset '{key}' contains NaN or Inf values.")

    assert n_samples is not None
    if n_samples == 0:
        raise ValueError("Dataset cannot contain N=0 windows.")

    csi = data["csi"]
    if csi.shape[1] != NUM_NODES or csi.shape[2] != NUM_CSI_CHANNELS:
        raise ValueError(
            f"'csi' shape {csi.shape} invalid; expected [N, {NUM_NODES}, {NUM_CSI_CHANNELS}, T, K]."
        )
    if expected_window_len is not None and csi.shape[3] != expected_window_len:
        raise ValueError(
            f"'csi' window length T={csi.shape[3]} != expected {expected_window_len}."
        )
    if expected_num_subcarriers is not None and csi.shape[4] != expected_num_subcarriers:
        raise ValueError(
            f"'csi' subcarrier count K={csi.shape[4]} != expected {expected_num_subcarriers}."
        )

    dfs = data["dfs"]
    if dfs.shape[1] != NUM_NODES:
        raise ValueError(f"'dfs' node dim {dfs.shape[1]} != {NUM_NODES}.")

    pose = data["pose"]
    if pose.shape[1] != NUM_COCO_JOINTS or pose.shape[2] not in (2, 3):
        raise ValueError(
            f"'pose' shape {pose.shape} invalid; expected [N, {NUM_COCO_JOINTS}, 2|3]."
        )

    pose_conf = data["pose_conf"]
    if pose_conf.shape[1] != NUM_COCO_JOINTS:
        raise ValueError(
            f"'pose_conf' shape {pose_conf.shape} invalid; expected [N, {NUM_COCO_JOINTS}]."
        )
    if np.any(pose_conf < 0.0) or np.any(pose_conf > 1.0):
        raise ValueError("'pose_conf' values must lie within [0.0, 1.0].")

    node_coords = data["node_coords"]
    if node_coords.shape[1:] != (NUM_NODES, 3):
        raise ValueError(
            f"'node_coords' shape {node_coords.shape} invalid; expected [N, {NUM_NODES}, 3]."
        )

    valid_act_ids = set(ACTIVITY_MAP.values())
    bad_acts = set(np.unique(data["activity_id"]).tolist()) - valid_act_ids
    if bad_acts:
        raise ValueError(
            f"'activity_id' contains unknown IDs {sorted(bad_acts)}; valid={sorted(valid_act_ids)}."
        )

    return n_samples


def validate_hdf5_file(
    h5_path: str | Path,
    expected_num_subcarriers: int | None = None,
    expected_window_len: int | None = DEFAULT_WINDOW_LEN,
) -> Dict[str, Any]:
    """Open an HDF5 file and validate all datasets against ``HDF5_DATASET_SPECS``.

    Args:
        h5_path: Path to the ``.h5`` file.
        expected_num_subcarriers: Optional expected subcarrier count ``K``.
        expected_window_len: Optional expected time window length ``T``.

    Returns:
        Summary dictionary with sample count ``N``, tensor shapes, and file attributes.
    """
    path = Path(h5_path)
    if not path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {path}")

    with h5py.File(path, "r") as hf:
        loaded: Dict[str, np.ndarray] = {}
        for key in HDF5_DATASET_SPECS:
            if key not in hf:
                raise ValueError(f"Missing dataset '{key}' in HDF5 file {path}.")
            loaded[key] = hf[key][:]
        n_samples = validate_sample_tensors(
            loaded,
            expected_num_subcarriers=expected_num_subcarriers,
            expected_window_len=expected_window_len,
        )
        shapes = {k: tuple(loaded[k].shape) for k in HDF5_DATASET_SPECS}
        attrs = dict(hf.attrs.items())

    return {
        "path": str(path),
        "num_samples": n_samples,
        "shapes": shapes,
        "attrs": attrs,
    }


def compute_bone_lengths(pose: np.ndarray, bones: Sequence[Tuple[int, int]] = COCO_BONES) -> np.ndarray:
    """Compute Euclidean COCO-17 bone lengths for pose array ``[..., 17, C]``.

    Args:
        pose: Array of shape ``[..., 17, C]``.
        bones: Sequence of ``(src, dst)`` joint index pairs.

    Returns:
        Array of shape ``[..., len(bones)]`` containing Euclidean distances.
    """
    src_idx = [b[0] for b in bones]
    dst_idx = [b[1] for b in bones]
    diff = pose[..., dst_idx, :] - pose[..., src_idx, :]  # [..., B_bones, C]
    return np.linalg.norm(diff, axis=-1)
