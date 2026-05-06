"""
DMSA-CloudNet — Dilated Multi-Scale Attention CloudNet

Architecture overview (6.75 KB total parameters):
  Encoder    : 6-channel depthwise-separable convolutions (efficient at high res)
  Adapt      : 1×1 conv (6→8 channels) before bottleneck
  Bottleneck : Dilated Multi-Scale (DMS) with 4 parallel branches (d=1,2,4,8)
  Attention  : SESA (Squeeze-Excitation Skip Attention) on all 3 skip connections
  Decoder    : 6-channel depthwise-separable convolutions back to full resolution
  Output     : 1×1 conv + Sigmoid → binary cloud mask
"""

import torch
import torch.nn as nn


class DepthwiseSepConv(nn.Module):
    """Depthwise-separable convolution: depthwise → pointwise → BN → ReLU."""

    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1):
        super().__init__()
        self.dw   = nn.Conv2d(in_ch, in_ch, 3, padding=dilation,
                              dilation=dilation, groups=in_ch, bias=False)
        self.pw   = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.pw(self.dw(x))))


class SESABlock(nn.Module):
    """Squeeze-Excitation Skip Attention — channel-wise recalibration of skip features."""

    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(2, ch // reduction)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(ch, mid)
        self.fc2 = nn.Linear(mid, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        w = self.gap(x).view(b, c)
        w = torch.sigmoid(self.fc2(torch.relu(self.fc1(w)))).view(b, c, 1, 1)
        return x * w


class DMSBottleneck(nn.Module):
    """Dilated Multi-Scale bottleneck — 4 parallel dilated branches (d=1,2,4,8)."""

    def __init__(self, ch: int = 8, branch_ch: int = 4):
        super().__init__()
        self.b1 = DepthwiseSepConv(ch, branch_ch, dilation=1)
        self.b2 = DepthwiseSepConv(ch, branch_ch, dilation=2)
        self.b4 = DepthwiseSepConv(ch, branch_ch, dilation=4)
        self.b8 = DepthwiseSepConv(ch, branch_ch, dilation=8)
        self.merge = nn.Sequential(
            nn.Conv2d(branch_ch * 4, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.merge(
            torch.cat([self.b1(x), self.b2(x), self.b4(x), self.b8(x)], dim=1)
        )


class DMSACloudNet(nn.Module):
    """
    DMSA-CloudNet: 1,727 parameters / 6.75 KB

    Encoder   : 6 channels  (narrow, operates at high resolution)
    Bottleneck: 8 channels  (wider, low resolution — DMS d=1,2,4,8)
    Decoder   : 6 channels  (narrow, restored to full resolution)
    """

    def __init__(self):
        super().__init__()
        E, B, BR = 6, 8, 4   # encoder_ch, bottleneck_ch, branch_ch

        # ── Encoder ───────────────────────────────────────────────────────────
        self.enc1  = nn.Sequential(
            nn.Conv2d(3, E, 3, padding=1, bias=False),
            nn.BatchNorm2d(E),
            nn.ReLU(inplace=True),
        )
        self.pool1 = nn.MaxPool2d(2)
        self.enc2  = DepthwiseSepConv(E, E)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3  = DepthwiseSepConv(E, E)
        self.pool3 = nn.MaxPool2d(2)

        # ── Bottleneck ────────────────────────────────────────────────────────
        self.adapt      = nn.Conv2d(E, B, 1, bias=False)
        self.bottleneck = DMSBottleneck(ch=B, branch_ch=BR)

        # ── Skip attention ────────────────────────────────────────────────────
        self.sesa1 = SESABlock(E)
        self.sesa2 = SESABlock(E)
        self.sesa3 = SESABlock(E)

        # ── Decoder ───────────────────────────────────────────────────────────
        self.up3  = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.dec3 = DepthwiseSepConv(B + E, E)
        self.up2  = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.dec2 = DepthwiseSepConv(E + E, E)
        self.up1  = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.dec1 = DepthwiseSepConv(E + E, E)

        self.out = nn.Conv2d(E, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool1(s1))
        s3 = self.enc3(self.pool2(s2))
        b  = self.bottleneck(self.adapt(self.pool3(s3)))
        d3 = self.dec3(torch.cat([self.up3(b),  self.sesa3(s3)], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), self.sesa2(s2)], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), self.sesa1(s1)], dim=1))
        return torch.sigmoid(self.out(d1))


def build_dmsa_cloudnet() -> DMSACloudNet:
    return DMSACloudNet()
