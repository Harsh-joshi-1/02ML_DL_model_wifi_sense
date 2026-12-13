"""Differentiable 6D rotation -> SO(3) rotation matrix and Forward Kinematics (FK) layer."""

from __future__ import annotations

import torch
import torch.nn as nn

from shared.schema import CANONICAL_H36M_BONE_LENGTHS_M, H36M_BONES, NUM_H36M_BONES, NUM_H36M_JOINTS


def rot6d_to_rotmat(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Convert Zhou et al. continuous 6D rotation ``[..., 6]`` to ``SO(3)`` ``[..., 3, 3]``."""
    a1 = x[..., 0:3]
    a2 = x[..., 3:6]

    b1 = a1 / torch.norm(a1, dim=-1, keepdim=True).clamp(min=eps)
    dot = torch.sum(b1 * a2, dim=-1, keepdim=True)
    b2_raw = a2 - dot * b1
    b2 = b2_raw / torch.norm(b2_raw, dim=-1, keepdim=True).clamp(min=eps)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)  # [..., 3, 3]


class DifferentiableFK(nn.Module):
    """Differentiable Forward Kinematics traversing the H36M-17 tree from Pelvis=(0,0,0).

    Takes predicted 6D bone orientations ``[B, 16, 6]`` and optional bone lengths
    ``[B, 16]`` (defaults to canonical H36M-17 lengths), and outputs ``[B, 17, 3]``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "canonical_bones",
            torch.tensor(CANONICAL_H36M_BONE_LENGTHS_M, dtype=torch.float32),
        )
        # Local unit bone direction along +X in bone frame; b1 column rotates +X to target dir
        self.register_buffer("unit_x", torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32))

    def forward(
        self,
        rot_6d: torch.Tensor,
        bone_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = rot_6d.shape[0]
        rotmats = rot6d_to_rotmat(rot_6d)  # [B, 16, 3, 3]
        # First column of rotmat is the unit bone direction vector in world frame
        dirs = rotmats[..., :, 0]  # [B, 16, 3]

        lengths = (
            bone_lengths
            if bone_lengths is not None
            else self.canonical_bones.unsqueeze(0).expand(bsz, NUM_H36M_BONES)
        )  # [B, 16]
        offsets = dirs * lengths.unsqueeze(-1)  # [B, 16, 3]

        joints = [torch.zeros(bsz, 3, device=rot_6d.device, dtype=rot_6d.dtype)]
        # H36M_BONES is topologically ordered (parent < child for all 1..16)
        joint_list = [joints[0]] + [None] * NUM_H36M_BONES  # type: ignore[list-item]
        for bone_idx, (parent, child) in enumerate(H36M_BONES):
            parent_pos = joint_list[parent]
            assert parent_pos is not None
            joint_list[child] = parent_pos + offsets[:, bone_idx, :]

        return torch.stack(joint_list, dim=1)  # [B, 17, 3]
