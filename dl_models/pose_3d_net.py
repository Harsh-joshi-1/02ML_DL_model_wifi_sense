"""Upgraded MultistaticCSI3DPoseNet supporting MAE init, fk_6d, diffusion, and DANN."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn

from pretraining.mae_csi import load_mae_backbone
from shared.schema import ACTIVITY_MAP, NUM_H36M_BONES, NUM_H36M_JOINTS

from .diffusion_head import ConditionalDDIMHead
from .encoders import DualBranchNodeEncoder
from .kinematics import DifferentiableFK
from .pose_dann_net import GradientReversalLayer


class MultistaticCSI3DPoseNet(nn.Module):
    """Multistatic 3D Wi-Fi CSI Pose Network with ``coord | fk_6d | diffusion`` decoders."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_transformer_layers: int = 2,
        dropout: float = 0.15,
        decoder_type: str = "fk_6d",
        use_phase: bool = True,
        use_dfs: bool = True,
        use_activity_head: bool = True,
        use_dann: bool = True,
        num_activities: int = len(ACTIVITY_MAP),
        num_domains: int = 8,
        ddim_steps: int = 8,
        mae_ckpt_path: Optional[str | Path] = None,
    ) -> None:
        super().__init__()
        if decoder_type not in ("coord", "fk_6d", "diffusion"):
            raise ValueError(f"Unsupported decoder_type='{decoder_type}'.")
        self.d_model = int(d_model)
        self.decoder_type = decoder_type
        self.ddim_steps = int(ddim_steps)
        self.use_activity_head = bool(use_activity_head)
        self.use_dann = bool(use_dann)

        self.node_encoder = DualBranchNodeEncoder(
            d_model=d_model,
            use_phase=use_phase,
            use_dfs=use_dfs,
            dropout=dropout,
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(3, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cross_node_transformer = nn.TransformerEncoder(enc_layer, num_layers=n_transformer_layers)

        if decoder_type == "coord":
            self.coord_head = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, NUM_H36M_JOINTS * 3),
            )
        elif decoder_type == "fk_6d":
            self.rot_head = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, NUM_H36M_BONES * 6),
            )
            self.bone_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, NUM_H36M_BONES),
                nn.Softplus(),
            )
            self.fk = DifferentiableFK()
        else:
            self.diffusion_head = ConditionalDDIMHead(
                cond_dim=d_model,
                target_dim=NUM_H36M_JOINTS * 3,
                hidden_dim=d_model * 2,
            )

        self.activity_head = (
            nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, num_activities),
            )
            if self.use_activity_head
            else None
        )
        self.grl = GradientReversalLayer(alpha=1.0) if self.use_dann else None
        self.domain_head = (
            nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, num_domains),
            )
            if self.use_dann
            else None
        )

        if mae_ckpt_path is not None and Path(mae_ckpt_path).exists():
            load_mae_backbone(self, mae_ckpt_path, strict=False)

    def encode_fused(
        self,
        csi: torch.Tensor,
        dfs: Optional[torch.Tensor],
        node_coords: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_nodes, n_ch, t_len, k_len = csi.shape
        csi_flat = csi.reshape(bsz * n_nodes, n_ch, t_len, k_len)
        dfs_flat = dfs.reshape(bsz * n_nodes, dfs.shape[2], dfs.shape[3]) if dfs is not None else None
        node_emb = self.node_encoder(csi_flat, dfs_flat).reshape(bsz, n_nodes, self.d_model)
        tokens = node_emb + self.coord_mlp(node_coords)
        return self.cross_node_transformer(tokens).mean(dim=1)  # [B, d_model]

    def forward(
        self,
        csi: torch.Tensor,
        dfs: Optional[torch.Tensor],
        node_coords: torch.Tensor,
        gt_pose_3d: Optional[torch.Tensor] = None,
        grl_alpha: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        bsz = csi.shape[0]
        z_fused = self.encode_fused(csi, dfs, node_coords)  # [B, d_model]
        outputs: Dict[str, torch.Tensor] = {}

        if self.decoder_type == "coord":
            pose_3d = self.coord_head(z_fused).reshape(bsz, NUM_H36M_JOINTS, 3)
            pose_3d = pose_3d - pose_3d[:, 0:1, :]
            outputs["pose_3d"] = pose_3d
        elif self.decoder_type == "fk_6d":
            rot_6d = self.rot_head(z_fused).reshape(bsz, NUM_H36M_BONES, 6)
            bones = self.bone_head(z_fused).clamp(min=0.05, max=0.80)
            pose_3d = self.fk(rot_6d, bones)  # [B, 17, 3]
            outputs["pose_3d"] = pose_3d
            outputs["rot_6d"] = rot_6d
            outputs["bone_lengths"] = bones
        else:
            if self.training and gt_pose_3d is not None:
                outputs["diffusion_loss"] = self.diffusion_head.training_loss(gt_pose_3d, z_fused)
            sampled = self.diffusion_head.sample(z_fused, num_inference_steps=self.ddim_steps)
            pose_3d = sampled.reshape(bsz, NUM_H36M_JOINTS, 3)
            pose_3d = pose_3d - pose_3d[:, 0:1, :]
            outputs["pose_3d"] = pose_3d

        if self.activity_head is not None:
            outputs["activity_logits"] = self.activity_head(z_fused)
        if self.use_dann and self.grl is not None and self.domain_head is not None:
            outputs["domain_logits"] = self.domain_head(self.grl(z_fused, alpha=grl_alpha))
        return outputs
