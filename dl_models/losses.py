"""Composite physics-informed loss: confidence-weighted pose, bone-length, velocity & DANN."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from shared.schema import COCO_BONES


class PoseDANNLoss(nn.Module):
    """Multi-task loss for ``MultistaticCSIPoseNet``."""

    def __init__(
        self,
        conf_threshold: float = 0.3,
        pose_weight: float = 1.0,
        bone_weight: float = 0.25,
        velocity_weight: float = 0.10,
        activity_weight: float = 0.30,
        dann_weight: float = 0.15,
    ) -> None:
        super().__init__()
        self.conf_threshold = float(conf_threshold)
        self.pose_weight = float(pose_weight)
        self.bone_weight = float(bone_weight)
        self.velocity_weight = float(velocity_weight)
        self.activity_weight = float(activity_weight)
        self.dann_weight = float(dann_weight)

        src_idx = [b[0] for b in COCO_BONES]
        dst_idx = [b[1] for b in COCO_BONES]
        self.register_buffer("bone_src", torch.tensor(src_idx, dtype=torch.long))
        self.register_buffer("bone_dst", torch.tensor(dst_idx, dtype=torch.long))

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        target_pose: torch.Tensor,
        pose_conf: torch.Tensor,
        activity_id: Optional[torch.Tensor] = None,
        domain_id: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        pred_pose = outputs["pose"]  # [B, 17, C]

        # 1. Confidence-weighted Smooth-L1 (masking joints with conf < conf_threshold)
        valid_mask = (pose_conf >= self.conf_threshold).float()  # [B, 17]
        weights = pose_conf * valid_mask                         # [B, 17]
        joint_err = F.smooth_l1_loss(pred_pose, target_pose, reduction="none").mean(dim=-1)  # [B, 17]
        denom = weights.sum().clamp(min=1.0)
        pose_loss = (joint_err * weights).sum() / denom

        # 2. COCO-17 rigid bone-length consistency loss
        bone_loss = pred_pose.new_tensor(0.0)
        if self.bone_weight > 0.0:
            pred_b = torch.norm(pred_pose[:, self.bone_dst, :] - pred_pose[:, self.bone_src, :], dim=-1)
            targ_b = torch.norm(target_pose[:, self.bone_dst, :] - target_pose[:, self.bone_src, :], dim=-1)
            bone_mask = valid_mask[:, self.bone_dst] * valid_mask[:, self.bone_src]
            bone_denom = bone_mask.sum().clamp(min=1.0)
            bone_loss = (torch.abs(pred_b - targ_b) * bone_mask).sum() / bone_denom

        # 3. Temporal velocity smoothness loss across consecutive batch samples
        vel_loss = pred_pose.new_tensor(0.0)
        if self.velocity_weight > 0.0 and pred_pose.shape[0] > 1:
            pred_vel = pred_pose[1:] - pred_pose[:-1]
            targ_vel = target_pose[1:] - target_pose[:-1]
            vel_mask = (valid_mask[1:] * valid_mask[:-1]).unsqueeze(-1)
            vel_denom = vel_mask.sum().clamp(min=1.0) * pred_pose.shape[-1]
            vel_loss = (torch.abs(pred_vel - targ_vel) * vel_mask).sum() / vel_denom

        total = (
            self.pose_weight * pose_loss
            + self.bone_weight * bone_loss
            + self.velocity_weight * vel_loss
        )

        # 4. Auxiliary activity classification loss
        act_loss = pred_pose.new_tensor(0.0)
        if self.activity_weight > 0.0 and "activity_logits" in outputs and activity_id is not None:
            act_loss = F.cross_entropy(outputs["activity_logits"], activity_id)
            total = total + self.activity_weight * act_loss

        # 5. Domain-adversarial (GRL) cross-entropy loss
        dann_loss = pred_pose.new_tensor(0.0)
        if self.dann_weight > 0.0 and "domain_logits" in outputs and domain_id is not None:
            valid_dom = domain_id >= 0
            if torch.any(valid_dom):
                dann_loss = F.cross_entropy(outputs["domain_logits"][valid_dom], domain_id[valid_dom])
                total = total + self.dann_weight * dann_loss

        stats = {
            "total": float(total.detach().item()),
            "pose": float(pose_loss.detach().item()),
            "bone": float(bone_loss.detach().item()),
            "velocity": float(vel_loss.detach().item()),
            "activity": float(act_loss.detach().item()),
            "dann": float(dann_loss.detach().item()),
        }
        return total, stats
