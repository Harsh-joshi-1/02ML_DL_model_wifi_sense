"""Dual-branch per-node encoders for sanitized CSI [2, T, K] and DFS spectrograms [1, F, T_spec]."""

from __future__ import annotations

import torch
import torch.nn as nn


class _ResBlock2D(nn.Module):
    """Lightweight 2D residual block with BatchNorm and GELU."""

    def __init__(self, in_ch: int, out_ch: int, stride: tuple[int, int] = (1, 1)) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if stride != (1, 1) or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class CSIResNetEncoder(nn.Module):
    """2D ResNet encoder for per-node sanitized CSI ``[B_m, C_csi, T, K]``."""

    def __init__(self, in_channels: int = 2, d_model: int = 128) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=(2, 2), padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.stage1 = _ResBlock2D(32, 64, stride=(2, 2))
        self.stage2 = _ResBlock2D(64, d_model, stride=(2, 2))
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B_m, C_csi, T, K]
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.pool(h).flatten(1)  # [B_m, d_model]
        return h


class DFSSpectrogramEncoder(nn.Module):
    """2D CNN encoder for per-node Doppler Frequency Shift spectrograms ``[B_m, 1, F, T_spec]``."""

    def __init__(self, d_model: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, d_model, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, dfs: torch.Tensor) -> torch.Tensor:
        # dfs: [B_m, 1, F, T_spec]
        return self.net(dfs).flatten(1)  # [B_m, d_model]


class DualBranchNodeEncoder(nn.Module):
    """Fuses per-node CSI ResNet features and DFS spectrogram CNN features."""

    def __init__(
        self,
        d_model: int = 128,
        use_phase: bool = True,
        use_dfs: bool = True,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.use_phase = bool(use_phase)
        self.use_dfs = bool(use_dfs)
        in_ch = 2 if self.use_phase else 1

        self.csi_enc = CSIResNetEncoder(in_channels=in_ch, d_model=d_model)
        self.dfs_enc = DFSSpectrogramEncoder(d_model=d_model) if self.use_dfs else None

        fuse_in = d_model * (2 if self.use_dfs else 1)
        self.proj = nn.Sequential(
            nn.Linear(fuse_in, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, csi_node: torch.Tensor, dfs_node: torch.Tensor | None = None) -> torch.Tensor:
        # csi_node: [B_m, 2, T, K]
        x_csi = csi_node if self.use_phase else csi_node[:, :1, :, :]
        z_csi = self.csi_enc(x_csi)  # [B_m, d_model]

        if self.use_dfs and self.dfs_enc is not None and dfs_node is not None:
            z_dfs = self.dfs_enc(dfs_node.unsqueeze(1))  # [B_m, d_model]
            z = torch.cat([z_csi, z_dfs], dim=-1)
        else:
            z = z_csi
        return self.proj(z)  # [B_m, d_model]
