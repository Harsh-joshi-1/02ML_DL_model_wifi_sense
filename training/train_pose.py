"""AMP PyTorch training loop for MultistaticCSIPoseNet with AdamW, cosine LR, and GRL warmup."""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, Optional

_PART2_ROOT = Path(__file__).resolve().parents[1]
_PROJECT_ROOT = _PART2_ROOT.parent
for _p in (str(_PROJECT_ROOT), str(_PART2_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from shared.config_loader import load_models_config

from data.splits import make_group_splits
from data.torch_dataset import CSIPoseHDF5Dataset
from dl_models.losses import PoseDANNLoss
from dl_models.pose_dann_net import MultistaticCSIPoseNet


def set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_grl_alpha(epoch: int, warmup_epochs: int, alpha_max: float) -> float:
    if warmup_epochs <= 0:
        return alpha_max
    p = min(1.0, max(0.0, float(epoch + 1) / float(warmup_epochs)))
    return float(alpha_max * (2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0))


def train_pose_model(
    cfg: Dict[str, Any],
    h5_path: str | Path,
    split_mode: Optional[str] = None,
    epochs_override: Optional[int] = None,
    out_dir_override: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train ``MultistaticCSIPoseNet`` and save the best validation checkpoint."""
    seed = int(cfg["seed"])
    set_deterministic_seed(seed)

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    loss_cfg = cfg["loss"]
    tr_cfg = cfg["training"]

    mode = split_mode or str(data_cfg["split_mode"])
    epochs = int(epochs_override if epochs_override is not None else tr_cfg["epochs"])
    out_dir = Path(out_dir_override or tr_cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = make_group_splits(
        str(h5_path),
        mode=mode,
        val_fraction=float(data_cfg["val_fraction"]),
        test_fraction=float(data_cfg["test_fraction"]),
        seed=seed,
    )

    aug_cfg = data_cfg["augmentations"]
    train_ds = CSIPoseHDF5Dataset(
        h5_path=h5_path,
        indices=splits.train,
        augment=bool(aug_cfg["enabled"]),
        time_shift_max=int(aug_cfg["time_shift_max"]),
        snr_db_range=tuple(aug_cfg["snr_db_range"]),
        subcarrier_drop_prob=float(aug_cfg["subcarrier_drop_prob"]),
        packet_drop_rate=float(aug_cfg.get("packet_drop_rate", 0.0)),
        seed=seed,
    )
    val_ds = CSIPoseHDF5Dataset(h5_path=h5_path, indices=splits.val, augment=False, seed=seed)

    batch_size = int(data_cfg["batch_size"])
    num_workers = int(data_cfg.get("num_workers", 0))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(tr_cfg.get("use_amp", True)) and device.type == "cuda"

    model = MultistaticCSIPoseNet(
        pose_dims=int(model_cfg["pose_dims"]),
        d_model=int(model_cfg["d_model"]),
        n_heads=int(model_cfg["n_heads"]),
        n_transformer_layers=int(model_cfg["n_transformer_layers"]),
        dropout=float(model_cfg["dropout"]),
        use_phase=bool(model_cfg["use_phase"]),
        use_dfs=bool(model_cfg["use_dfs"]),
        use_activity_head=bool(model_cfg["use_activity_head"]),
        use_dann=bool(model_cfg["use_dann"]),
        num_domains=int(model_cfg["num_domains"]),
    ).to(device)

    criterion = PoseDANNLoss(
        conf_threshold=float(loss_cfg["conf_threshold"]),
        pose_weight=float(loss_cfg["pose_weight"]),
        bone_weight=float(loss_cfg["bone_weight"]),
        velocity_weight=float(loss_cfg["velocity_weight"]),
        activity_weight=float(loss_cfg["activity_weight"]),
        dann_weight=float(loss_cfg["dann_weight"]),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg["lr"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    writer = SummaryWriter(log_dir=str(out_dir / "tb"))
    best_val_loss = float("inf")
    best_ckpt_path = out_dir / "best_pose_dann.pt"

    try:
        for epoch in range(epochs):
            model.train()
            grl_alpha = _compute_grl_alpha(
                epoch,
                warmup_epochs=int(tr_cfg.get("grl_warmup_epochs", 10)),
                alpha_max=float(tr_cfg.get("grl_alpha_max", 1.0)),
            )
            tr_loss_sum = 0.0
            tr_steps = 0

            for batch in train_loader:
                csi = batch["csi"].to(device, non_blocking=True)
                dfs = batch["dfs"].to(device, non_blocking=True)
                coords = batch["node_coords"].to(device, non_blocking=True)
                pose = batch["pose"].to(device, non_blocking=True)
                conf = batch["pose_conf"].to(device, non_blocking=True)
                act_id = batch["activity_id"].to(device, non_blocking=True)
                dom_id = batch["room_id"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    outputs = model(csi, dfs, coords, grl_alpha=grl_alpha)
                    loss, _ = criterion(outputs, pose, conf, activity_id=act_id, domain_id=dom_id)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr_cfg["grad_clip_norm"]))
                scaler.step(optimizer)
                scaler.update()

                tr_loss_sum += float(loss.detach().item())
                tr_steps += 1

            scheduler.step()
            train_loss = tr_loss_sum / max(tr_steps, 1)

            # Validation
            model.eval()
            va_loss_sum = 0.0
            va_steps = 0
            with torch.no_grad():
                for batch in val_loader:
                    csi = batch["csi"].to(device, non_blocking=True)
                    dfs = batch["dfs"].to(device, non_blocking=True)
                    coords = batch["node_coords"].to(device, non_blocking=True)
                    pose = batch["pose"].to(device, non_blocking=True)
                    conf = batch["pose_conf"].to(device, non_blocking=True)
                    act_id = batch["activity_id"].to(device, non_blocking=True)
                    dom_id = batch["room_id"].to(device, non_blocking=True)

                    with torch.amp.autocast("cuda", enabled=use_amp):
                        outputs = model(csi, dfs, coords, grl_alpha=grl_alpha)
                        loss, _ = criterion(outputs, pose, conf, activity_id=act_id, domain_id=dom_id)
                    va_loss_sum += float(loss.detach().item())
                    va_steps += 1

            val_loss = va_loss_sum / max(va_steps, 1)
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("lr", scheduler.get_last_lr()[0], epoch)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "model_cfg": model_cfg,
                        "val_loss": best_val_loss,
                    },
                    best_ckpt_path,
                )

            print(
                f"[train_pose] Epoch {epoch+1:02d}/{epochs:02d} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | grl_alpha={grl_alpha:.3f}"
            )
    finally:
        writer.close()
        train_ds.close()
        val_ds.close()

    return {
        "best_val_loss": best_val_loss,
        "checkpoint_path": str(best_ckpt_path),
        "split_mode": mode,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MultistaticCSIPoseNet.")
    parser.add_argument("--config", type=Path, default=Path("02_ml_dl_models/config_models.yaml"))
    parser.add_argument("--h5_path", type=Path, required=True)
    parser.add_argument("--split_mode", type=str, default=None, choices=["temporal", "loso", "loro"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--out_dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_models_config(args.config)
    train_pose_model(
        cfg=cfg,
        h5_path=args.h5_path,
        split_mode=args.split_mode,
        epochs_override=args.epochs,
        out_dir_override=args.out_dir,
    )


if __name__ == "__main__":
    main()
