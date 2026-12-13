"""Automated ablation runner: 1/2/3 nodes, DSP modalities, loss terms, and packet-drop stress."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Dict, List

_PART2_ROOT = Path(__file__).resolve().parents[1]
_PROJECT_ROOT = _PART2_ROOT.parent
for _p in (str(_PROJECT_ROOT), str(_PART2_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
from torch.utils.data import DataLoader

from shared.config_loader import load_models_config

from data.splits import make_group_splits
from data.torch_dataset import CSIPoseHDF5Dataset
from dl_models.losses import PoseDANNLoss
from dl_models.pose_dann_net import MultistaticCSIPoseNet
from evaluation.metrics import evaluate_pose_predictions, measure_inference_latency_ms
from training.train_pose import set_deterministic_seed


def _run_single_ablation(
    name: str,
    h5_path: Path,
    cfg: Dict[str, Any],
    n_nodes: int = 3,
    use_phase: bool = True,
    use_dfs: bool = True,
    bone_weight: float = 0.25,
    vel_weight: float = 0.10,
    dann_weight: float = 0.15,
    packet_drop_rate: float = 0.0,
    epochs: int = 3,
) -> Dict[str, Any]:
    seed = int(cfg["seed"])
    set_deterministic_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = make_group_splits(str(h5_path), mode=str(cfg["data"]["split_mode"]), seed=seed)
    tr_ds = CSIPoseHDF5Dataset(h5_path, indices=splits.train, augment=False, seed=seed)
    te_ds = CSIPoseHDF5Dataset(
        h5_path, indices=splits.test, augment=False, packet_drop_rate=packet_drop_rate, seed=seed
    )

    bs = int(cfg["data"]["batch_size"])
    tr_loader = DataLoader(tr_ds, batch_size=bs, shuffle=True)
    te_loader = DataLoader(te_ds, batch_size=bs, shuffle=False)

    m_cfg = cfg["model"]
    model = MultistaticCSIPoseNet(
        pose_dims=int(m_cfg["pose_dims"]),
        d_model=int(m_cfg["d_model"]),
        n_heads=int(m_cfg["n_heads"]),
        n_transformer_layers=int(m_cfg["n_transformer_layers"]),
        dropout=float(m_cfg["dropout"]),
        use_phase=use_phase,
        use_dfs=use_dfs,
        use_activity_head=bool(m_cfg["use_activity_head"]),
        use_dann=dann_weight > 0.0,
        num_domains=int(m_cfg["num_domains"]),
    ).to(device)

    criterion = PoseDANNLoss(
        conf_threshold=float(cfg["loss"]["conf_threshold"]),
        pose_weight=float(cfg["loss"]["pose_weight"]),
        bone_weight=bone_weight,
        velocity_weight=vel_weight,
        activity_weight=float(cfg["loss"]["activity_weight"]),
        dann_weight=dann_weight,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["training"]["lr"]))

    model.train()
    for _ in range(epochs):
        for batch in tr_loader:
            csi = batch["csi"][:, :n_nodes].to(device)
            dfs = batch["dfs"][:, :n_nodes].to(device) if use_dfs else None
            coords = batch["node_coords"][:, :n_nodes].to(device)
            pose = batch["pose"].to(device)
            conf = batch["pose_conf"].to(device)
            act = batch["activity_id"].to(device)
            dom = batch["room_id"].to(device)

            opt.zero_grad(set_to_none=True)
            out = model(csi, dfs, coords)
            loss, _ = criterion(out, pose, conf, activity_id=act, domain_id=dom)
            loss.backward()
            opt.step()

    model.eval()
    preds, targs, confs, pred_acts, true_acts = [], [], [], [], []
    with torch.no_grad():
        for batch in te_loader:
            csi = batch["csi"][:, :n_nodes].to(device)
            dfs = batch["dfs"][:, :n_nodes].to(device) if use_dfs else None
            coords = batch["node_coords"][:, :n_nodes].to(device)
            out = model(csi, dfs, coords)
            preds.append(out["pose"].cpu().numpy())
            targs.append(batch["pose"].numpy())
            confs.append(batch["pose_conf"].numpy())
            if "activity_logits" in out:
                pred_acts.append(out["activity_logits"].argmax(dim=-1).cpu().numpy())
                true_acts.append(batch["activity_id"].numpy())

    sample_b = next(iter(te_loader))
    lat_ms = measure_inference_latency_ms(
        model,
        sample_b["csi"][:1, :n_nodes].to(device),
        sample_b["dfs"][:1, :n_nodes].to(device) if use_dfs else None,
        sample_b["node_coords"][:1, :n_nodes].to(device),
        n_warmup=2,
        n_iters=10,
    )

    tr_ds.close()
    te_ds.close()

    metrics = evaluate_pose_predictions(
        pred_pose=np.concatenate(preds, axis=0),
        target_pose=np.concatenate(targs, axis=0),
        pose_conf=np.concatenate(confs, axis=0),
        pred_act=np.concatenate(pred_acts, axis=0) if pred_acts else None,
        true_act=np.concatenate(true_acts, axis=0) if true_acts else None,
    )
    return {
        "experiment": name,
        "nodes": n_nodes,
        "phase": use_phase,
        "dfs": use_dfs,
        "drop_rate": packet_drop_rate,
        "mpjpe": round(metrics["mpjpe"], 4),
        "pa_mpjpe": round(metrics["pa_mpjpe"], 4),
        "pck@0.2": round(metrics["pck@0.2"], 4),
        "pck@0.5": round(metrics["pck@0.5"], 4),
        "macro_f1": round(metrics.get("activity_macro_f1", 0.0), 4),
        "latency_ms": round(lat_ms, 2),
    }


def run_all_ablations(
    h5_path: Path,
    out_dir: Path,
    cfg: Dict[str, Any],
    epochs: int = 3,
) -> List[Dict[str, Any]]:
    """Run all 4 ablation suites and export CSV + Markdown summary tables."""
    out_dir.mkdir(parents=True, exist_ok=True)
    experiments = [
        ("nodes_1", dict(n_nodes=1)),
        ("nodes_2", dict(n_nodes=2)),
        ("nodes_3_full", dict(n_nodes=3)),
        ("amp_only", dict(n_nodes=3, use_phase=False, use_dfs=False)),
        ("amp_plus_phase", dict(n_nodes=3, use_phase=True, use_dfs=False)),
        ("pose_only_loss", dict(n_nodes=3, bone_weight=0.0, vel_weight=0.0, dann_weight=0.0)),
        ("pose_plus_bone_vel", dict(n_nodes=3, bone_weight=0.25, vel_weight=0.10, dann_weight=0.0)),
        ("drop_10pct", dict(n_nodes=3, packet_drop_rate=0.10)),
        ("drop_30pct", dict(n_nodes=3, packet_drop_rate=0.30)),
        ("drop_50pct", dict(n_nodes=3, packet_drop_rate=0.50)),
    ]

    rows: List[Dict[str, Any]] = []
    for exp_name, kwargs in experiments:
        row = _run_single_ablation(exp_name, h5_path=h5_path, cfg=cfg, epochs=epochs, **kwargs)
        rows.append(row)
        print(f"[run_ablations] {exp_name}: MPJPE={row['mpjpe']:.4f}, PA-MPJPE={row['pa_mpjpe']:.4f}")

    csv_path = out_dir / "ablation_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_path = out_dir / "ablation_summary.md"
    headers = list(rows[0].keys())
    with md_path.open("w", encoding="utf-8") as f:
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[h]) for h in headers) + " |\n")

    print(f"[run_ablations] Saved CSV -> {csv_path} and Markdown -> {md_path}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run automated multistatic CSI ablations.")
    parser.add_argument("--config", type=Path, default=Path("02_ml_dl_models/config_models.yaml"))
    parser.add_argument("--h5_path", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, default=Path("results/ablations"))
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_models_config(args.config)
    epochs = int(args.epochs if args.epochs is not None else cfg["evaluation"].get("ablation_epochs", 5))
    run_all_ablations(h5_path=args.h5_path, out_dir=args.out_dir, cfg=cfg, epochs=epochs)


if __name__ == "__main__":
    main()
