"""Geometry-aware Cross-Node Transformer with Gradient Reversal DANN head."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.autograd import Function

from shared.schema import ACTIVITY_MAP, NUM_COCO_JOINTS

from .encoders import DualBranchNodeEncoder


class _GradientReversalFn(Function):
    """Identity in forward pass; negates and scales gradients by ``alpha`` in backward pass."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:  # type: ignore[override]
        ctx.alpha = float(alpha)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        return -ctx.alpha * grad_output, None


class GradientReversalLayer(nn.Module):
    """Module wrapper for Gradient Reversal Layer (Ganin et al., JMLR 2016)."""

    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = float(alpha)

    def set_alpha(self, alpha: float) -> None:
        self.alpha = float(alpha)

    def forward(self, x: torch.Tensor, alpha: Optional[float] = None) -> torch.Tensor:
        a = self.alpha if alpha is None else float(alpha)
        return _GradientReversalFn.apply(x, a)


class MultistaticCSIPoseNet(nn.Module):
    """Multistatic Wi-Fi CSI Pose Reconstruction + Activity + DANN Network.

    Inputs:
        - ``csi``: ``[B, M, 2, T, K]`` (``M`` in ``{1, 2, 3}`` ESP32 nodes)
        - ``dfs``: ``[B, M, F, T_spec]``
        - ``node_coords``: ``[B, M, 3]`` physical ``(x, y, z)`` meters relative to router

    Outputs dict:
        - ``pose``: ``[B, 17, C]``
        - ``activity_logits``: ``[B, num_activities]`` (if ``use_activity_head``)
        - ``domain_logits``: ``[B, num_domains]`` (if ``use_dann``)
    """

    def __init__(
        self,
        pose_dims: int = 2,
        d_model: int = 128,
        n_heads: int = 4,
        n_transformer_layers: int = 2,
        dropout: float = 0.15,
        use_phase: bool = True,
        use_dfs: bool = True,
        use_activity_head: bool = True,
        use_dann: bool = True,
        num_activities: int = len(ACTIVITY_MAP),
        num_domains: int = 8,
    ) -> None:
        super().__init__()
        self.pose_dims = int(pose_dims)
        self.d_model = int(d_model)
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

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cross_node_transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_transformer_layers
        )

        self.pose_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, NUM_COCO_JOINTS * self.pose_dims),
        )

        self.activity_head = (
            nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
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
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, num_domains),
            )
            if self.use_dann
            else None
        )

    def forward(
        self,
        csi: torch.Tensor,
        dfs: Optional[torch.Tensor],
        node_coords: torch.Tensor,
        grl_alpha: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        bsz, n_nodes, n_ch, t_len, k_len = csi.shape  # [B, M, 2, T, K]

        csi_flat = csi.reshape(bsz * n_nodes, n_ch, t_len, k_len)  # [B*M, 2, T, K]
        dfs_flat = (
            dfs.reshape(bsz * n_nodes, dfs.shape[2], dfs.shape[3])
            if dfs is not None
            else None
        )
        node_emb = self.node_encoder(csi_flat, dfs_flat).reshape(bsz, n_nodes, self.d_model)

        coord_emb = self.coord_mlp(node_coords)  # [B, M, d_model]
        tokens = node_emb + coord_emb            # [B, M, d_model]

        fused_tokens = self.cross_node_transformer(tokens)  # [B, M, d_model]
        z_fused = fused_tokens.mean(dim=1)                  # [B, d_model]

        pose_out = self.pose_head(z_fused).reshape(bsz, NUM_COCO_JOINTS, self.pose_dims)
        outputs: Dict[str, torch.Tensor] = {"pose": pose_out}

        if self.activity_head is not None:
            outputs["activity_logits"] = self.activity_head(z_fused)

        if self.use_dann and self.grl is not None and self.domain_head is not None:
            rev_feat = self.grl(z_fused, alpha=grl_alpha)
            outputs["domain_logits"] = self.domain_head(rev_feat)

        return outputs
