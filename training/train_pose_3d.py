"""3D Pose training loop supporting MAE initialization, warmup unfreezing, AMP & 3D metrics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional

_PART2_ROOT = Path(__file__).resolve().parents[1]
_PROJECT_ROOT = _PART2_ROOT.parent
for _p in (str(_PROJECT_ROOT), str(_PART2_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

from shared.config_loader import load_models_config

from data.splits import make_group_splits
from dl_models.losses_3d import Pose3DLoss
from dl_models.pose_3d_net import MultistaticCSI3DPoseNet
from evaluation.metrics import mpjpe_mm, mpjve_mm, pa_mpjpe_mm
from training.train_pose import _compute_grl_alpha, set_deterministic_seed


def train_pose_3d_model(
    cfg: Dict[str, Any],
    h5_path: str | Path,
    split_mode: Optional[str] = None,
    decoder_type: Optional[str] = None,
    mae_ckpt_path: Optional[str | Path] = None,
    epochs_override: Optional[int] = None,
    out_dir_override: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train ``MultistaticCSI3DPoseNet`` on 3D H36M-17 HDF5 datasets."""
    seed = int(cfg["seed"])
    set_deterministic_seed(seed)

    data_cfg = cfg["data"]
    m_cfg = cfg["model"]
    l_cfg = cfg["loss"]
    tr_cfg = cfg["training"]

    mode = split_mode or str(data_cfg["split_mode"])
    dec_type = decoder_type or str(m_cfg.get("decoder_type", "fk_6d"))
    mae_path = mae_ckpt_path or m_cfg.get("mae_ckpt_path")
    epochs = int(epochs_override if epochs_override is not None else tr_cfg["epochs"])
    warmup_epochs = int(tr_cfg.get("warmup_epochs", 5)) if mae_path else 0
    backbone_lr_mult = float(tr_cfg.get("backbone_lr_mult", 0.1))
    out_dir = Path(out_dir_override or (Path(tr_cfg["out_dir"]) / f"3d_{dec_type}"))
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = make_group_splits(str(h5_path), mode=mode, seed=seed)
    with h5py.File(h5_path, "r") as hf:
        if "pose_3d" not in hf:
            raise KeyError(f"HDF5 '{h5_path}' does not contain 'pose_3d'. Run build_hdf5.py with lift_3d.enabled=true.")
        csi = torch.from_numpy(hf["csi"][:]).float()
        dfs = torch.from_numpy(hf["dfs"][:]).float()
        coords = torch.from_numpy(hf["node_coords"][:]).float()
        pose_3d = torch.from_numpy(hf["pose_3d"][:]).float()
        conf = torch.from_numpy(hf["pose_conf"][:]).float()
        rot_6d = torch.from_numpy(hf["pose_rot_6d"][:]).float() if "pose_rot_6d" in hf else torch.zeros(len(csi), 16, 6)
        bones = torch.from_numpy(hf["bone_lengths"][:]).float() if "bone_lengths" in hf else torch.zeros(len(csi), 16)
        act = torch.from_numpy(hf["activity_id"][:]).long()
        room = torch.from_numpy(hf["room_id"][:]).long()

    def _subset_loader(idx: np.ndarray, shuffle: bool) -> DataLoader:
        ds = TensorDataset(csi[idx], dfs[idx], coords[idx], pose_3d[idx], conf[idx], rot_6d[idx], bones[idx], act[idx], room[idx])
        return DataLoader(ds, batch_size=int(data_cfg["batch_size"]), shuffle=shuffle)

    tr_loader = _subset_loader(splits.train, shuffle=True)
    va_loader = _subset_loader(splits.val, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(tr_cfg.get("use_amp", True)) and device.type == "cuda"

    model = MultistaticCSI3DPoseNet(
        d_model=int(m_cfg["d_model"]),
        n_heads=int(m_cfg["n_heads"]),
        n_transformer_layers=int(m_cfg["n_transformer_layers"]),
        dropout=float(m_cfg["dropout"]),
        decoder_type=dec_type,
        use_phase=bool(m_cfg["use_phase"]),
        use_dfs=bool(m_cfg["use_dfs"]),
        use_activity_head=bool(m_cfg["use_activity_head"]),
        use_dann=bool(m_cfg["use_dann"]),
        num_domains=int(m_cfg["num_domains"]),
        ddim_steps=int(m_cfg.get("ddim_steps", 8)),
        mae_ckpt_path=mae_path,
    ).to(device)

    criterion = Pose3DLoss(
        conf_threshold=float(l_cfg["conf_threshold"]),
        mpjpe_weight=float(l_cfg["pose_weight"]),
        rot6d_weight=float(l_cfg.get("rot6d_weight", 0.25)),
        bone_weight=float(l_cfg["bone_weight"]),
        velocity_weight=float(l_cfg["velocity_weight"]),
        activity_weight=float(l_cfg["activity_weight"]),
        dann_weight=float(l_cfg["dann_weight"]),
    ).to(device)

    base_lr = float(tr_cfg["lr"])
    backbone_params = list(model.node_encoder.parameters()) + list(model.cross_node_transformer.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]

    if warmup_epochs > 0:
        for p in backbone_params:
            p.requires_grad = False

    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": base_lr},
            {"params": backbone_params, "lr": base_lr * backbone_lr_mult},
        ],
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    writer = SummaryWriter(log_dir=str(out_dir / "tb"))

    best_mpjpe = float("inf")
    best_ckpt = out_dir / "best_pose_3d.pt"

    try:
        for epoch in range(epochs):
            if warmup_epochs > 0 and epoch == warmup_epochs:
                for p in backbone_params:
                    p.requires_grad = True

            model.train()
            grl_alpha = _compute_grl_alpha(
                epoch,
                warmup_epochs=int(tr_cfg.get("grl_warmup_epochs", 10)),
                alpha_max=float(tr_cfg.get("grl_alpha_max", 1.0)),
            )

            for b_csi, b_dfs, b_coords, b_p3d, b_conf, b_rot, b_bones, b_act, b_room in tr_loader:
                b_csi, b_dfs, b_coords = b_csi.to(device), b_dfs.to(device), b_coords.to(device)
                b_p3d, b_conf = b_p3d.to(device), b_conf.to(device)
                b_rot, b_bones = b_rot.to(device), b_bones.to(device)
                b_act, b_room = b_act.to(device), b_room.to(device)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(b_csi, b_dfs, b_coords, gt_pose_3d=b_p3d, grl_alpha=grl_alpha)
                    loss, _ = criterion(
                        out,
                        gt_pose_3d=b_p3d,
                        pose_conf=b_conf,
                        gt_rot_6d=b_rot,
                        gt_bone_lengths=b_bones,
                        activity_id=b_act,
                        domain_id=b_room,
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr_cfg["grad_clip_norm"]))
                scaler.step(optimizer)
                scaler.update()

            # Validation 3D metrics
            model.eval()
            preds_np, gts_np, confs_np = [], [], []
            with torch.no_grad():
                for b_csi, b_dfs, b_coords, b_p3d, b_conf, *_ in va_loader:
                    out = model(b_csi.to(device), b_dfs.to(device), b_coords.to(device))
                    preds_np.append(out["pose_3d"].cpu().numpy())
                    gts_np.append(b_p3d.numpy())
                    confs_np.append(b_conf.numpy())

            pred_all = np.concatenate(preds_np, axis=0)
            gt_all = np.concatenate(gts_np, axis=0)
            conf_all = np.concatenate(confs_np, axis=0)

            val_mpjpe = mpjpe_mm(pred_all, gt_all, conf_all)
            val_pa = pa_mpjpe_mm(pred_all, gt_all, conf_all)
            val_mpjve = mpjve_mm(pred_all, gt_all)

            writer.add_scalar("val/mpjpe_mm", val_mpjpe, epoch)
            writer.add_scalar("val/pa_mpjpe_mm", val_pa, epoch)
            writer.add_scalar("val/mpjve_mm", val_mpjve, epoch)

            if val_mpjpe < best_mpjpe:
                best_mpjpe = val_mpjpe
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "model_cfg": {**m_cfg, "decoder_type": dec_type},
                        "val_mpjpe_mm": best_mpjpe,
                    },
                    best_ckpt,
                )

            print(
                f"[train_pose_3d] Epoch {epoch+1:02d}/{epochs:02d} ({dec_type}) | "
                f"MPJPE={val_mpjpe:.1f}mm | PA-MPJPE={val_pa:.1f}mm | MPJVE={val_mpjve:.1f}mm"
            )
    finally:
        writer.close()

    return {
        "best_val_mpjpe_mm": best_mpjpe,
        "checkpoint_path": str(best_ckpt),
        "decoder_type": dec_type,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MultistaticCSI3DPoseNet.")
    parser.add_argument("--config", type=Path, default=Path("02_ml_dl_models/config_models.yaml"))
    parser.add_argument("--h5_path", type=Path, required=True)
    parser.add_argument("--split_mode", type=str, default=None, choices=["temporal", "loso", "loro"])
    parser.add_argument("--decoder_type", type=str, default=None, choices=["coord", "fk_6d", "diffusion"])
    parser.add_argument("--mae_ckpt", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--out_dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_models_config(args.config)
    train_pose_3d_model(
        cfg=cfg,
        h5_path=args.h5_path,
        split_mode=args.split_mode,
        decoder_type=args.decoder_type,
        mae_ckpt_path=args.mae_ckpt,
        epochs_override=args.epochs,
        out_dir_override=args.out_dir,
    )


if __name__ == "__main__":
    main()
