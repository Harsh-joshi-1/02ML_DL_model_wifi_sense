"""End-to-end pytest suite for Phase B & C: CSI-MAE -> 3D FK/Diffusion -> 3D metrics."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PART1_ROOT = PROJECT_ROOT / "01_data_labeling"
PART2_ROOT = PROJECT_ROOT / "02_ml_dl_models"
for _p in (str(PROJECT_ROOT), str(PART1_ROOT), str(PART2_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from shared.config_loader import load_labeling_config, load_models_config  # noqa: E402
from shared.schema import CANONICAL_H36M_BONE_LENGTHS_M  # noqa: E402
from dl_models.kinematics import DifferentiableFK  # noqa: E402
from dl_models.pose_3d_net import MultistaticCSI3DPoseNet  # noqa: E402
from evaluation.metrics import mpjpe_mm, mpjve_mm, n_mpjpe_mm, pa_mpjpe_mm, pck_3d  # noqa: E402
from pretraining.train_mae import train_mae_pretraining  # noqa: E402
from training.train_pose_3d import train_pose_3d_model  # noqa: E402

from export.build_hdf5 import build_hdf5_dataset  # noqa: E402
from export.build_unlabeled_hdf5 import build_unlabeled_mae_hdf5  # noqa: E402
from tests.generate_synthetic_sessions import generate_multi_room_synthetic_dataset  # noqa: E402


@pytest.fixture(scope="module")
def synthetic_3d_artifacts(tmp_path_factory: pytest.TempPathFactory):
    tmp_dir = tmp_path_factory.mktemp("v2_3d_synth")
    raw_root = tmp_dir / "raw_sessions"
    generate_multi_room_synthetic_dataset(raw_root, seed=555)

    lbl_cfg = copy.deepcopy(load_labeling_config(PART1_ROOT / "config_labeling.yaml"))
    lbl_cfg["vision"]["lift_3d"]["enabled"] = True
    lbl_cfg["vision"]["lift_3d"]["backend"] = "mock"

    labeled_3d_h5 = tmp_dir / "csi_pose_3d.h5"
    build_hdf5_dataset(cfg=lbl_cfg, raw_root=raw_root, out_path=labeled_3d_h5)

    unlabeled_h5 = tmp_dir / "unlabeled_csi_mae.h5"
    build_unlabeled_mae_hdf5(cfg=lbl_cfg, raw_root=raw_root, out_path=unlabeled_h5)
    return labeled_3d_h5, unlabeled_h5


def test_differentiable_fk_gradients_and_bone_lengths() -> None:
    fk = DifferentiableFK()
    rot_6d = torch.randn(4, 16, 6, requires_grad=True)
    pose_3d = fk(rot_6d)
    assert pose_3d.shape == (4, 17, 3)

    # Check exact bone length preservation
    from shared.schema import H36M_BONES
    for b_idx, (p, c) in enumerate(H36M_BONES):
        dist = torch.norm(pose_3d[:, c, :] - pose_3d[:, p, :], dim=-1)
        assert torch.allclose(dist, torch.full_like(dist, CANONICAL_H36M_BONE_LENGTHS_M[b_idx]), atol=1e-5)

    loss = pose_3d.pow(2).sum()
    loss.backward()
    assert rot_6d.grad is not None and torch.any(rot_6d.grad.abs() > 0)


def test_mae_pretraining_and_3d_fk_diffusion_training(synthetic_3d_artifacts, tmp_path: Path) -> None:
    labeled_3d_h5, unlabeled_h5 = synthetic_3d_artifacts

    mae_ckpt = tmp_path / "pretrained_csi_mae.pt"
    mae_res = train_mae_pretraining(unlabeled_h5=unlabeled_h5, out_ckpt=mae_ckpt, epochs=2, batch_size=16)
    assert Path(mae_res["checkpoint_path"]).exists()
    assert np.isfinite(mae_res["final_loss"])

    cfg = load_models_config(PART2_ROOT / "config_models.yaml")
    fk_res = train_pose_3d_model(
        cfg=cfg,
        h5_path=labeled_3d_h5,
        split_mode="loro",
        decoder_type="fk_6d",
        mae_ckpt_path=mae_ckpt,
        epochs_override=2,
        out_dir_override=tmp_path / "runs_fk",
    )
    assert Path(fk_res["checkpoint_path"]).exists()
    assert np.isfinite(fk_res["best_val_mpjpe_mm"])

    diff_res = train_pose_3d_model(
        cfg=cfg,
        h5_path=labeled_3d_h5,
        split_mode="loro",
        decoder_type="diffusion",
        mae_ckpt_path=None,
        epochs_override=2,
        out_dir_override=tmp_path / "runs_diff",
    )
    assert Path(diff_res["checkpoint_path"]).exists()


def test_3d_metrics() -> None:
    gt = np.random.default_rng(0).normal(0, 0.3, size=(12, 17, 3)).astype(np.float32)
    gt[:, 0, :] = 0.0
    pred = gt + 0.02
    assert mpjpe_mm(pred, gt) > 0.0
    assert pa_mpjpe_mm(pred, gt) < 1e-2  # Pure translation cancels under Procrustes
    assert n_mpjpe_mm(pred, gt) >= 0.0
    assert pck_3d(pred, gt, threshold_mm=150.0) == 1.0
    assert mpjve_mm(pred, gt) < 1e-3
