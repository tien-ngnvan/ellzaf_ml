import torch.nn as nn


class ModifiedGDC(nn.Module):
    def __init__(
        self, image_size, in_chs, num_classes, dropout, emb=512
    ):  # dropout implementation is in the original code but not in the paper
        super(ModifiedGDC, self).__init__()

        if image_size % 32 == 0:
            self.conv_dw = nn.Conv2d(
                in_chs,
                in_chs,
                kernel_size=(image_size // 32),
                groups=in_chs,
                bias=False,
            )
        else:
            self.conv_dw = nn.Conv2d(
                in_chs,
                in_chs,
                kernel_size=(image_size // 32 + 1),
                groups=in_chs,
                bias=False,
            )
        self.bn1 = nn.BatchNorm2d(in_chs)
        self.dropout = nn.Dropout(dropout)
        self.conv = nn.Conv2d(in_chs, emb, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(emb)
        self.linear = nn.Linear(emb, num_classes) if num_classes else nn.Identity()

    def forward(self, x):
        x = self.conv_dw(x)
        x = self.bn1(x)
        x = self.dropout(x)
        x = self.conv(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.bn2(x)
        x = self.linear(x)
        return x
