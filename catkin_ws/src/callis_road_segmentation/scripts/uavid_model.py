"""Classical U-Net for Callis road and multi-class semantic segmentation.

The architecture is deliberately unchanged from the frozen v0/v1 checkpoints:
``state_dict`` keys and tensor shapes are identical when ``dropout == 0.0``.
Optional spatial dropout is applied only at the bottleneck and after each
decoder block, so it regularises the trained representation without adding
any parameters or checkpoint keys.
"""

from __future__ import annotations

import torch
from torch import nn


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """Four-level U-Net.

    Args:
        in_channels: Number of input channels (3 for RGB).
        out_channels: Number of logits. ``1`` is the legacy binary road head;
            ``7`` is the v1/v2 semantic head.
        base_channels: Width of the first encoder level.
        dropout: Optional ``nn.Dropout2d`` probability applied at the
            bottleneck and after every decoder block. ``0.0`` keeps the model
            bit-for-bit compatible with the frozen v0/v1 state dicts.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_channels: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not 0.0 <= float(dropout) <= 1.0:
            raise ValueError(f"dropout must be in [0, 1], got {dropout!r}")
        features = [base_channels * (2**i) for i in range(4)]
        self.encoders = nn.ModuleList()
        current = in_channels
        for feature in features:
            self.encoders.append(DoubleConv(current, feature))
            current = feature

        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        current = features[-1] * 2
        for feature in reversed(features):
            self.upconvs.append(nn.ConvTranspose2d(current, feature, kernel_size=2, stride=2))
            self.decoders.append(DoubleConv(feature * 2, feature))
            current = feature
        self.head = nn.Conv2d(features[0], out_channels, kernel_size=1)
        # Keep a plain probability attribute as well as the module: the module
        # contains no parameters/buffers, so state_dict keys stay clean.
        self.dropout_p = float(dropout)
        self.dropout = nn.Dropout2d(self.dropout_p) if self.dropout_p > 0.0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        if self.dropout is not None:
            x = self.dropout(x)
        for upconv, decoder, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = upconv(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = decoder(torch.cat([skip, x], dim=1))
            if self.dropout is not None:
                x = self.dropout(x)
        return self.head(x)


def build_model(config: dict) -> UNet:
    model_cfg = config.get("model", {})
    return UNet(
        in_channels=model_cfg.get("in_channels", 3),
        out_channels=model_cfg.get("out_channels", 1),
        base_channels=model_cfg.get("base_channels", 32),
        dropout=model_cfg.get("dropout", 0.0),
    )