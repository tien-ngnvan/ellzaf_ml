import torch
import torch.nn as nn


class MetricNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(2, 3), stride=1, padding=(0, 1)),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=(1, 3), stride=1, padding=(0, 1)),
            nn.ReLU(),
            nn.AdaptiveMaxPool2d((1, 1)),
        )
        self.fc = nn.Linear(32, 1)

    def forward(self, emb1, emb2):
        x = torch.stack([emb1, emb2], dim=1)  # (B, 2, 512)
        x = x.unsqueeze(1)  # (B, 1, 2, 512)
        x = self.conv(x)  # (B, 32, 1, 1)
        x = x.view(x.size(0), -1)  # (B, 32)
        out = self.fc(x)  # (B, 1)

        return out
