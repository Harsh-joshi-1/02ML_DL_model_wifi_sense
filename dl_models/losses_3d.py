"""3D pose, 6D rotation, bone-length, velocity (MPJVE), and DANN composite loss."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from shared.schema import H36M_BONES


class Pose3DLoss(nn.Module):
    """Multi-task 3D loss for ``MultistaticCSI3DPoseNet``."""

    def __init__(
        self,
        conf_threshold: float = 0.3,
        mpjpe_weight: float = 1.0,
        rot6d_weight: float = 0.25,
        bone_weight: float = 0.25,
        velocity_weight: float = 0.10,
        activity_weight: float = 0.25,
        dann_weight: float = 0.15,
    ) -> None:
        super().__init__()
        self.conf_threshold = float(conf_threshold)
        self.mpjpe_weight = float(mpjpe_weight)
        self.rot6d_weight = float(rot6d_weight)
        self.bone_weight = float(bone_weight)
        self.velocity_weight = float(velocity_weight)
        self.activity_weight = float(activity_weight)
        self.dann_weight = float(dann_weight)

        self.register_buffer("bone_src", torch.tensor([b[0] for b in H36M_BONES], dtype=torch.long))
        self.register_buffer("bone_dst", torch.tensor([b[1] for b in H36M_BONES], dtype=torch.long))

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        gt_pose_3d: torch.Tensor,
        pose_conf: torch.Tensor,
        gt_rot_6d: Optional[torch.Tensor] = None,
        gt_bone_lengths: Optional[torch.Tensor] = None,
        activity_id: Optional[torch.Tensor] = None,
        domain_id: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        pred_3d = outputs["pose_3d"]  # [B, 17, 3]
        valid_mask = (pose_conf >= self.conf_threshold).float()
        weights = pose_conf * valid_mask
        denom = weights.sum().clamp(min=1.0)

        joint_dist = torch.norm(pred_3d - gt_pose_3d, dim=-1)  # [B, 17]
        mpjpe_loss = (joint_dist * weights).sum() / denom
        total = self.mpjpe_weight * mpjpe_loss

        if "diffusion_loss" in outputs:
            total = total + outputs["diffusion_loss"]

        rot_loss = pred_3d.new_tensor(0.0)
        if self.rot6d_weight > 0.0 and "rot_6d" in outputs and gt_rot_6d is not None:
            rot_loss = F.smooth_l1_loss(outputs["rot_6d"], gt_rot_6d)
            total = total + self.rot6d_weight * rot_loss

        bone_loss = pred_3d.new_tensor(0.0)
        if self.bone_weight > 0.0:
            pred_b = torch.norm(pred_3d[:, self.bone_dst, :] - pred_3d[:, self.bone_src, :], dim=-1)
            targ_b = (
                gt_bone_lengths
                if gt_bone_lengths is not None
                else torch.norm(gt_pose_3d[:, self.bone_dst, :] - gt_pose_3d[:, self.bone_src, :], dim=-1)
            )
            bone_loss = F.l1_loss(pred_b, targ_b)
            total = total + self.bone_weight * bone_loss

        vel_loss = pred_3d.new_tensor(0.0)
        if self.velocity_weight > 0.0 and pred_3d.shape[0] > 1:
            vel_loss = F.l1_loss(pred_3d[1:] - pred_3d[:-1], gt_pose_3d[1:] - gt_pose_3d[:-1])
            total = total + self.velocity_weight * vel_loss

        act_loss = pred_3d.new_tensor(0.0)
        if self.activity_weight > 0.0 and "activity_logits" in outputs and activity_id is not None:
            act_loss = F.cross_entropy(outputs["activity_logits"], activity_id)
            total = total + self.activity_weight * act_loss

        dann_loss = pred_3d.new_tensor(0.0)
        if self.dann_weight > 0.0 and "domain_logits" in outputs and domain_id is not None:
            valid_dom = domain_id >= 0
            if torch.any(valid_dom):
                dann_loss = F.cross_entropy(outputs["domain_logits"][valid_dom], domain_id[valid_dom])
                total = total + self.dann_weight * dann_loss

        return total, {
            "total": float(total.detach().item()),
            "mpjpe": float(mpjpe_loss.detach().item()),
            "rot6d": float(rot_loss.detach().item()),
            "bone": float(bone_loss.detach().item()),
            "vel": float(vel_loss.detach().item()),
            "dann": float(dann_loss.detach().item()),
        }
