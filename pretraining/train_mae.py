"""Self-supervised CSI-MAE pretraining loop on unlabeled_csi_mae.h5."""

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
import torch
from torch.utils.data import DataLoader, TensorDataset

from pretraining.mae_csi import CSIMaskedAutoencoder


def train_mae_pretraining(
    unlabeled_h5: str | Path,
    out_ckpt: str | Path = "runs/pretrained_csi_mae.pt",
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 3e-4,
    mask_ratio: float = 0.65,
) -> Dict[str, Any]:
    """Pretrain ``CSIMaskedAutoencoder`` on unlabeled 3-node CSI and save encoder weights."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with h5py.File(unlabeled_h5, "r") as hf:
        csi = torch.from_numpy(hf["csi"][:]).float()
        coords = torch.from_numpy(hf["node_coords"][:]).float()

    ds = TensorDataset(csi, coords)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = CSIMaskedAutoencoder(mask_ratio=mask_ratio).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    final_loss = 0.0
    model.train()
    for epoch in range(epochs):
        loss_sum = 0.0
        steps = 0
        for b_csi, b_coords in loader:
            b_csi, b_coords = b_csi.to(device), b_coords.to(device)
            opt.zero_grad(set_to_none=True)
            loss, _, _ = model(b_csi, b_coords)
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach().item())
            steps += 1
        final_loss = loss_sum / max(steps, 1)
        print(f"[train_mae] Epoch {epoch+1:02d}/{epochs:02d} | masked_mse={final_loss:.4f}")

    out_path = Path(out_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "encoder_state_dict": {
                k: v for k, v in model.state_dict().items()
                if k.startswith(("patch_proj", "pos_embed", "coord_mlp", "encoder"))
            },
            "full_state_dict": model.state_dict(),
            "final_loss": final_loss,
        },
        out_path,
    )
    print(f"[train_mae] Saved pretrained CSI-MAE -> {out_path}")
    return {"checkpoint_path": str(out_path), "final_loss": final_loss}


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain Masked CSI Autoencoder.")
    parser.add_argument("--unlabeled_h5", type=Path, required=True)
    parser.add_argument("--out_ckpt", type=Path, default=Path("runs/pretrained_csi_mae.pt"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--mask_ratio", type=float, default=0.65)
    args = parser.parse_args()

    train_mae_pretraining(
        unlabeled_h5=args.unlabeled_h5,
        out_ckpt=args.out_ckpt,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        mask_ratio=args.mask_ratio,
    )


if __name__ == "__main__":
    main()
