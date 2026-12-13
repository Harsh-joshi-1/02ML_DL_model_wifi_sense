"""Unseen-room Few-Shot Test-Time Adaptation (TTA) via 15-30 s of empty-room CSI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

_PART2_ROOT = Path(__file__).resolve().parents[1]
_PROJECT_ROOT = _PART2_ROOT.parent
for _p in (str(_PROJECT_ROOT), str(_PART2_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.torch_dataset import CSIPoseHDF5Dataset
from dl_models.pose_dann_net import MultistaticCSIPoseNet


def _set_bn_train_only(module: nn.Module) -> None:
    """Put BatchNorm layers in train mode to update running_mean/var while freezing dropout."""
    if isinstance(module, nn.modules.batchnorm._BatchNorm):
        module.train()
    else:
        module.eval()


def adapt_model_empty_room(
    checkpoint_path: str | Path,
    empty_room_h5: str | Path,
    out_checkpoint_path: str | Path | None = None,
    batch_size: int = 16,
    max_batches: int = 10,
) -> Dict[str, Any]:
    """Recalibrate static clutter baseline & BatchNorm running stats on an unseen room.

    Accepts an HDF5 file containing 15-30 seconds of unlabeled empty-room CSI from
    a new room, computes the per-node/per-subcarrier static residual mean, and runs
    forward passes through ``MultistaticCSIPoseNet`` with BatchNorm layers in adapt mode.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_cfg = ckpt["model_cfg"]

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
    model.load_state_dict(ckpt["model_state_dict"])

    with h5py.File(empty_room_h5, "r") as hf:
        csi_empty = hf["csi"][:]  # [N_empty, 3, 2, T, K]
        # Compute residual empty-room static clutter offset per node, channel, subcarrier
        clutter_offset = np.mean(csi_empty, axis=(0, 3)).astype(np.float32)  # [3, 2, K]

    ds = CSIPoseHDF5Dataset(empty_room_h5, augment=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.apply(_set_bn_train_only)
    offset_t = torch.from_numpy(clutter_offset).to(device)[None, :, :, None, :]  # [1, 3, 2, 1, K]

    batches_run = 0
    with torch.no_grad():
        for batch in loader:
            csi = batch["csi"].to(device) - offset_t
            dfs = batch["dfs"].to(device)
            coords = batch["node_coords"].to(device)
            _ = model(csi, dfs, coords)
            batches_run += 1
            if batches_run >= max_batches:
                break

    ds.close()
    model.eval()

    save_path = Path(out_checkpoint_path) if out_checkpoint_path else Path(checkpoint_path).with_name("tta_adapted.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_cfg": model_cfg,
            "clutter_offset": clutter_offset,
            "tta_batches": batches_run,
        },
        save_path,
    )
    print(f"[tta_adapt] Adapted on {batches_run} empty-room batches -> {save_path}")
    return {
        "adapted_checkpoint": str(save_path),
        "tta_batches": batches_run,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Unseen-room empty-baseline Test-Time Adaptation.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--empty_room_h5", type=Path, required=True)
    parser.add_argument("--out_checkpoint", type=Path, default=None)
    parser.add_argument("--max_batches", type=int, default=10)
    args = parser.parse_args()

    adapt_model_empty_room(
        checkpoint_path=args.checkpoint,
        empty_room_h5=args.empty_room_h5,
        out_checkpoint_path=args.out_checkpoint,
        max_batches=args.max_batches,
    )


if __name__ == "__main__":
    main()
