"""
Loss functions for RDD-Net Stage 1 (exact Eq. 3) and Stage 2 (ablation-controlled).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SobelEdgeLoss(nn.Module):
    """L1 difference between Sobel gradient magnitudes of prediction and target."""
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def _grad(self, img):
        # img: [B, C, H, W] -> convert to luma [B, 1, H, W]
        luma = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
        gx = F.conv2d(luma, self.kx, padding=1)
        gy = F.conv2d(luma, self.ky, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(self, pred, target):
        return F.l1_loss(self._grad(pred), self._grad(target))


class RDDNetLoss(nn.Module):
    """
    Supports sample-masked multi-component supervision:
      L_total = w_bg * L1(B) + w_rain * L1(S) [where has_rain] + w_motion * L1(M) [where has_motion]
                + w_edge * EdgeLoss(B)
    """
    def __init__(self, w_bg=1.0, w_rain=1.0, w_motion=1.0, w_edge=0.0, motion_scale=1.0):
        super().__init__()
        self.w_bg = w_bg
        self.w_rain = w_rain
        self.w_motion = w_motion
        self.w_edge = w_edge
        self.motion_scale = motion_scale
        self.edge_loss = SobelEdgeLoss() if w_edge > 0 else None

    def forward(self, pred_bg, pred_rain, pred_motion, target_bg, target_rain, target_motion, has_rain=None, has_motion=None):
        l_bg = F.l1_loss(pred_bg, target_bg)
        total = self.w_bg * l_bg

        l_rain = pred_bg.new_zeros(())
        if self.w_rain > 0:
            if has_rain is None:
                l_rain = F.l1_loss(pred_rain, target_rain)
                total = total + self.w_rain * l_rain
            elif has_rain.any():
                mask = has_rain.bool()
                l_rain = F.l1_loss(pred_rain[mask], target_rain[mask])
                total = total + self.w_rain * l_rain

        l_motion = pred_bg.new_zeros(())
        if self.w_motion > 0:
            scaled_target_m = target_motion * self.motion_scale
            if has_motion is None:
                l_motion = F.l1_loss(pred_motion, scaled_target_m)
                total = total + self.w_motion * l_motion
            elif has_motion.any():
                mask = has_motion.bool()
                l_motion = F.l1_loss(pred_motion[mask], scaled_target_m[mask])
                total = total + self.w_motion * l_motion

        l_edge = pred_bg.new_zeros(())
        if self.edge_loss is not None and self.w_edge > 0:
            l_edge = self.edge_loss(pred_bg, target_bg)
            total = total + self.w_edge * l_edge

        return total, {
            "loss_total": float(total.detach().item()),
            "loss_bg": float(l_bg.detach().item()),
            "loss_rain": float(l_rain.detach().item()),
            "loss_motion": float(l_motion.detach().item()),
            "loss_edge": float(l_edge.detach().item()),
        }
