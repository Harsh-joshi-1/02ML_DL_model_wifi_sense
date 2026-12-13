"""End-to-end pytest suite for 02_ml_dl_models/ using synthetic HDF5 from Part 1."""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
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
from data.splits import make_group_splits  # noqa: E402
from data.torch_dataset import CSIPoseHDF5Dataset  # noqa: E402
from dl_models.pose_dann_net import MultistaticCSIPoseNet  # noqa: E402
from evaluation.metrics import evaluate_pose_predictions, measure_inference_latency_ms  # noqa: E402
from ml_baseline.train_lightgbm import run_lightgbm_baseline  # noqa: E402
from training.train_pose import train_pose_model  # noqa: E402
from training.tta_adapt import adapt_model_empty_room  # noqa: E402

# Part 1 synthetic data & HDF5 compiler
from export.build_hdf5 import build_hdf5_dataset  # noqa: E402
from tests.generate_synthetic_sessions import generate_multi_room_synthetic_dataset  # noqa: E402


@pytest.fixture(scope="module")
def synthetic_h5_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp_dir = tmp_path_factory.mktemp("part2_synth")
    raw_root = tmp_dir / "raw_sessions"
    generate_multi_room_synthetic_dataset(raw_root, seed=314)
    lbl_cfg = load_labeling_config(PART1_ROOT / "config_labeling.yaml")
    out_h5 = tmp_dir / "csi_pose_dataset.h5"
    build_hdf5_dataset(cfg=lbl_cfg, raw_root=raw_root, out_path=out_h5)
    return out_h5


def test_zero_leakage_splits(synthetic_h5_path: Path) -> None:
    with h5py.File(synthetic_h5_path, "r") as hf:
        session_id = hf["session_id"][:]

    for mode in ("temporal", "loso", "loro"):
        splits = make_group_splits(str(synthetic_h5_path), mode=mode, seed=42)
        s_tr = set(session_id[splits.train].tolist())
        s_va = set(session_id[splits.val].tolist())
        s_te = set(session_id[splits.test].tolist())
        assert len(s_tr & s_va) == 0
        assert len(s_tr & s_te) == 0
        assert len(s_va & s_te) == 0
        assert len(splits.train) > 0 and len(splits.val) > 0 and len(splits.test) > 0


def test_torch_dataset_and_packet_drop(synthetic_h5_path: Path) -> None:
    ds = CSIPoseHDF5Dataset(
        synthetic_h5_path,
        augment=True,
        packet_drop_rate=0.3,
        seed=7,
    )
    sample = ds[0]
    assert sample["csi"].shape == (3, 2, 100, 52)
    assert sample["pose"].shape == (17, 2)
    assert sample["node_coords"].shape == (3, 3)
    assert torch.all(torch.isfinite(sample["csi"]))
    ds.close()


def test_lightgbm_baseline(synthetic_h5_path: Path) -> None:
    res = run_lightgbm_baseline(synthetic_h5_path, split_mode="temporal", seed=42, n_estimators=20)
    assert 0.0 <= res["test_macro_f1"] <= 1.0
    assert res["num_features"] > 20


def test_pose_dann_train_tta_and_metrics(synthetic_h5_path: Path, tmp_path: Path) -> None:
    cfg = load_models_config(PART2_ROOT / "config_models.yaml")
    out_dir = tmp_path / "runs"
    tr_res = train_pose_model(
        cfg=cfg,
        h5_path=synthetic_h5_path,
        split_mode="loro",
        epochs_override=2,
        out_dir_override=out_dir,
    )
    ckpt_path = Path(tr_res["checkpoint_path"])
    assert ckpt_path.exists()
    assert np.isfinite(tr_res["best_val_loss"])

    # Test TTA on the same synthetic HDF5 (simulating empty-room adaptation)
    tta_res = adapt_model_empty_room(
        checkpoint_path=ckpt_path,
        empty_room_h5=synthetic_h5_path,
        out_checkpoint_path=out_dir / "tta_adapted.pt",
        max_batches=3,
    )
    assert Path(tta_res["adapted_checkpoint"]).exists()

    # Metrics & latency check
    pred = np.random.default_rng(0).normal(0, 0.2, size=(16, 17, 2)).astype(np.float32)
    targ = np.zeros_like(pred)
    conf = np.ones((16, 17), dtype=np.float32)
    metrics = evaluate_pose_predictions(pred, targ, conf)
    assert metrics["mpjpe"] >= 0.0
    assert metrics["pa_mpjpe"] >= 0.0
    assert 0.0 <= metrics["pck@0.2"] <= 1.0

    model = MultistaticCSIPoseNet(pose_dims=2, d_model=64, n_heads=4, n_transformer_layers=1)
    lat_ms = measure_inference_latency_ms(
        model,
        torch.randn(1, 3, 2, 100, 52),
        torch.randn(1, 3, 25, 13),
        torch.randn(1, 3, 3),
        n_warmup=1,
        n_iters=3,
    )
    assert lat_ms > 0.0
