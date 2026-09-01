"""
Zoox Perception Loss Functions:
- Aleatoric Uncertainty Loss via Gaussian Negative Log-Likelihood (NLL)
- 3D Bounding Box Regression with dynamic variance weighting
- Classification Focal / Cross-Entropy Loss
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianNLLLoss3D(nn.Module):
    """
    Negative Log-Likelihood Loss for predicting mean (mu) and aleatoric variance (sigma^2).
    Loss = 0.5 * (exp(-log_var) * (y - mu)^2 + log_var)
    
    This trains the network to output high uncertainty (high sigma^2) when:
    - Object is partially occluded
    - LiDAR points are sparse at long distances
    - Sensor data is noisy or ambiguous
    """
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, pred_mu, pred_log_var, target_boxes):
        """
        Args:
            pred_mu: (B, N, 7) [x, y, z, dx, dy, dz, yaw]
            pred_log_var: (B, N, 7)
            target_boxes: (B, N, 7)
        """
        # Clamp log variance to prevent numerical explosion
        log_var = torch.clamp(pred_log_var, min=-6.0, max=6.0)
        precision = torch.exp(-log_var)
        
        sq_error = (pred_mu - target_boxes) ** 2
        nll_loss = 0.5 * (precision * sq_error + log_var)
        return nll_loss.mean()


class ZooxMultiTaskLoss(nn.Module):
    """
    Combined multi-task loss for joint detection, tracking, and uncertainty.
    """
    def __init__(self, w_cls=1.0, w_box=2.0):
        super().__init__()
        self.w_cls = w_cls
        self.w_box = w_box
        self.nll_loss = GaussianNLLLoss3D()
        self.cls_loss = nn.CrossEntropyLoss()

    def forward(self, preds, targets):
        """
        Args:
            preds: dictionary from ZooxPerceptionJDT
            targets: dictionary with ground truth labels and 3D boxes
        """
        loss_box = self.nll_loss(
            preds["boxes_3d"],
            preds["log_variance"],
            targets["boxes_3d"]
        )
        
        # Classification loss
        B, N, C = preds["cls_logits"].shape
        loss_cls = self.cls_loss(
            preds["cls_logits"].view(-1, C),
            targets["classes"].view(-1)
        )
        
        total_loss = self.w_cls * loss_cls + self.w_box * loss_box
        
        return {
            "total_loss": total_loss,
            "loss_box_nll": loss_box,
            "loss_cls": loss_cls
        }
