import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ArcfaceLoss(nn.Module):
    def __init__(
        self,
        margin1=1.0,
        margin2=0.5,
        margin3=0.0,
        scale=64.0,
        label_smoothing=0.0,
        reduction="mean",
    ):
        super(ArcfaceLoss, self).__init__()
        self.m1 = margin1
        self.m2 = margin2
        self.m3 = margin3
        self.s = scale
        self.label_smoothing = label_smoothing
        self.reduction = reduction

        # threshold để đảm bảo grad hợp lệ
        self.threshold = math.cos((math.pi - margin2) / margin1)
        self.theta_min = (-1 - margin3) * 2

    def forward(self, logits, target):
        """
        logits: normalized logits (cosine similarity), shape [B, C]
        target: ground truth labels, shape [B]
        """

        # lấy giá trị logit ứng với ground truth
        batch_size = logits.size(0)
        idx = torch.arange(0, batch_size, device=logits.device)
        y_pred_vals = logits[idx, target]

        # tính theta (cosine margin)
        if self.m1 == 1.0 and self.m2 == 0.0 and self.m3 == 0.0:
            theta = y_pred_vals
        elif self.m1 == 1.0 and self.m3 == 0.0:
            theta = torch.cos(torch.acos(y_pred_vals) + self.m2)
        else:
            theta = torch.cos(torch.acos(y_pred_vals) * self.m1 + self.m2) - self.m3

        # tránh gradient chết
        theta_valid = torch.where(
            y_pred_vals > self.threshold, theta, self.theta_min - theta
        )

        # copy logits và thay thế giá trị ground truth
        arcface_logits = logits.clone()
        arcface_logits[idx, target] = theta_valid

        # scale
        arcface_logits = arcface_logits * self.s

        # cross entropy với label smoothing
        loss = F.cross_entropy(
            arcface_logits,
            target,
            reduction=self.reduction,
            label_smoothing=self.label_smoothing,
        )
        return loss
