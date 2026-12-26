"""A small 2D U-Net: it looks at one slice and labels every pixel."""
import torch
from torch import nn


def double_conv(inputs, outputs):
    """Two 3x3 convolutions, the basic building block of a U-Net."""
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.InstanceNorm2d(outputs, affine=True),
        nn.LeakyReLU(0.01, inplace=True),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.InstanceNorm2d(outputs, affine=True),
        nn.LeakyReLU(0.01, inplace=True),
    )


class UNet(nn.Module):
    """Shrink the picture to understand WHAT is there, then grow it back to say WHERE."""

    def __init__(self, classes=4, width=32):
        super().__init__()
        sizes = [width, width * 2, width * 4, width * 8, width * 16]
        self.down = nn.ModuleList(double_conv(a, b) for a, b in zip([1] + sizes, sizes))
        self.up = nn.ModuleList(nn.ConvTranspose2d(b, a, 2, stride=2) for a, b in zip(sizes, sizes[1:]))
        self.merge = nn.ModuleList(double_conv(a * 2, a) for a in sizes[:-1])
        self.pool = nn.MaxPool2d(2)
        self.out = nn.Conv2d(width, classes, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else self.pool(x))
            skips.append(x)
        for i in reversed(range(len(self.up))):
            # The skip connection hands back the fine detail lost while shrinking
            x = self.merge[i](torch.cat([skips[i], self.up[i](x)], dim=1))
        return self.out(x)
