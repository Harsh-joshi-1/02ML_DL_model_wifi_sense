"""Masked CSI Autoencoder (CSI-MAE) with structured block/tube masking across 3 nodes."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn


class CSIMaskedAutoencoder(nn.Module):
    """Self-supervised Masked Autoencoder for multistatic 3-node CSI ``[B, 3, 2, T, K]``.

    Splits each node's ``[2, 100, 52]`` tensor into non-overlapping ``(10, 4)``
    patches (``10 x 13 = 130`` patches/node, ``390`` total), applies structured
    time-subcarrier block masking (default 65%), encodes visible tokens with
    2D positional + physical ``(x, y, z)`` geometry embeddings, and reconstructs
    masked patches with a shallow 2-layer Transformer decoder.
    """

    def __init__(
        self,
        num_nodes: int = 3,
        in_chans: int = 2,
        time_len: int = 100,
        num_subcarriers: int = 52,
        patch_t: int = 10,
        patch_k: int = 4,
        embed_dim: int = 128,
        encoder_depth: int = 3,
        decoder_dim: int = 96,
        decoder_depth: int = 2,
        num_heads: int = 4,
        mask_ratio: float = 0.65,
    ) -> None:
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.in_chans = int(in_chans)
        self.patch_t = int(patch_t)
        self.patch_k = int(patch_k)
        self.grid_t = time_len // patch_t          # 10
        self.grid_k = num_subcarriers // patch_k   # 13
        self.patches_per_node = self.grid_t * self.grid_k  # 130
        self.patch_dim = in_chans * patch_t * patch_k      # 80
        self.embed_dim = int(embed_dim)
        self.mask_ratio = float(mask_ratio)

        self.patch_proj = nn.Linear(self.patch_dim, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, 1, self.patches_per_node, embed_dim) * 0.02)
        self.coord_mlp = nn.Sequential(
            nn.Linear(3, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, embed_dim),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=encoder_depth)
        self.encoder_norm = nn.LayerNorm(embed_dim)

        # Decoder
        self.enc_to_dec = nn.Linear(embed_dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        self.dec_pos_embed = nn.Parameter(
            torch.randn(1, self.num_nodes * self.patches_per_node, decoder_dim) * 0.02
        )
        dec_layer = nn.TransformerEncoderLayer(
            d_model=decoder_dim,
            nhead=num_heads,
            dim_feedforward=decoder_dim * 2,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=decoder_depth)
        self.pred_head = nn.Linear(decoder_dim, self.patch_dim)

    def patchify(self, csi: torch.Tensor) -> torch.Tensor:
        """Convert ``csi [B, M, 2, T, K]`` -> ``[B, M, P, patch_dim]``."""
        b, m, c, t, k = csi.shape
        x = csi.reshape(b, m, c, self.grid_t, self.patch_t, self.grid_k, self.patch_k)
        x = x.permute(0, 1, 3, 5, 2, 4, 6).contiguous()  # [B, M, gt, gk, c, pt, pk]
        return x.reshape(b, m, self.patches_per_node, self.patch_dim)

    def _structured_block_mask(self, bsz: int, n_nodes: int, device: torch.device) -> torch.Tensor:
        """Generate boolean mask ``[B, M*P]`` (True = masked) using contiguous time-subcarrier blocks."""
        mask_grid = torch.zeros(bsz, n_nodes, self.grid_t, self.grid_k, dtype=torch.bool, device=device)
        target_masked = int(round(self.patches_per_node * self.mask_ratio))
        for b in range(bsz):
            for m in range(n_nodes):
                while int(mask_grid[b, m].sum().item()) < target_masked:
                    bt = int(torch.randint(2, max(3, self.grid_t // 2 + 1), (1,)).item())
                    bk = int(torch.randint(2, max(3, self.grid_k // 2 + 1), (1,)).item())
                    t0 = int(torch.randint(0, self.grid_t - bt + 1, (1,)).item())
                    k0 = int(torch.randint(0, self.grid_k - bk + 1, (1,)).item())
                    mask_grid[b, m, t0 : t0 + bt, k0 : k0 + bk] = True
        return mask_grid.reshape(bsz, n_nodes * self.patches_per_node)

    def encode_visible(
        self,
        csi: torch.Tensor,
        node_coords: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode all tokens with attention mask or visible subset; returns ``[B, M*P, D]``."""
        patches = self.patchify(csi)  # [B, M, P, patch_dim]
        tok = self.patch_proj(patches) + self.pos_embed  # [B, M, P, D]
        coord_emb = self.coord_mlp(node_coords).unsqueeze(2)  # [B, M, 1, D]
        tok = (tok + coord_emb).reshape(csi.shape[0], -1, self.embed_dim)  # [B, M*P, D]

        # Mask out masked tokens during encoding via key_padding_mask
        enc = self.encoder(tok, src_key_padding_mask=mask)
        return self.encoder_norm(enc)

    def forward(
        self,
        csi: torch.Tensor,
        node_coords: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning ``(loss, pred_patches, mask)``."""
        bsz, n_nodes = csi.shape[0], csi.shape[1]
        target = self.patchify(csi).reshape(bsz, n_nodes * self.patches_per_node, self.patch_dim)
        mask = self._structured_block_mask(bsz, n_nodes, csi.device)  # [B, M*P]

        enc = self.encode_visible(csi, node_coords, mask)  # [B, M*P, D]
        dec_in = self.enc_to_dec(enc)
        mask_tokens = self.mask_token.expand(bsz, dec_in.shape[1], -1)
        dec_tokens = torch.where(mask.unsqueeze(-1), mask_tokens, dec_in) + self.dec_pos_embed[:, : dec_in.shape[1], :]
        dec_out = self.decoder(dec_tokens)
        pred = self.pred_head(dec_out)  # [B, M*P, patch_dim]

        # Normalized MSE loss strictly on masked patches
        mean = target.mean(dim=-1, keepdim=True)
        var = target.var(dim=-1, keepdim=True) + 1e-6
        target_norm = (target - mean) / var.sqrt()
        loss_per_patch = ((pred - target_norm) ** 2).mean(dim=-1)  # [B, M*P]
        loss = (loss_per_patch * mask.float()).sum() / mask.float().sum().clamp(min=1.0)
        return loss, pred, mask


def load_mae_backbone(
    model: nn.Module,
    ckpt_path: str | Path,
    strict: bool = False,
) -> Dict[str, object]:
    """Load pretrained CSI-MAE encoder weights into a downstream pose model."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["encoder_state_dict"] if "encoder_state_dict" in ckpt else ckpt
    incompatible = model.load_state_dict(state, strict=strict)
    return {
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
    }
