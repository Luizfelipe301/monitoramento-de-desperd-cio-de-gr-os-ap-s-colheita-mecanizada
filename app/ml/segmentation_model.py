import torch
from torch import nn
from torch.nn import functional as functional

from app.ml.segmentation_dataset import CLASS_NAMES


class _ConvBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


class SmallSoybeanUNet(nn.Module):
    def __init__(self, class_count: int = len(CLASS_NAMES)) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.encoder1 = _ConvBlock(3, 8)
        self.encoder2 = _ConvBlock(8, 16)
        self.encoder3 = _ConvBlock(16, 32)
        self.bridge = _ConvBlock(32, 64)
        self.decoder3 = _ConvBlock(64 + 32, 32)
        self.decoder2 = _ConvBlock(32 + 16, 16)
        self.decoder1 = _ConvBlock(16 + 8, 8)
        self.classifier = nn.Conv2d(8, class_count, kernel_size=1)

    @staticmethod
    def _upsample(inputs: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        return functional.interpolate(
            inputs,
            size=reference.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        encoder1 = self.encoder1(inputs)
        encoder2 = self.encoder2(self.pool(encoder1))
        encoder3 = self.encoder3(self.pool(encoder2))
        bridge = self.bridge(self.pool(encoder3))

        decoder3 = self.decoder3(
            torch.cat((self._upsample(bridge, encoder3), encoder3), dim=1)
        )
        decoder2 = self.decoder2(
            torch.cat((self._upsample(decoder3, encoder2), encoder2), dim=1)
        )
        decoder1 = self.decoder1(
            torch.cat((self._upsample(decoder2, encoder1), encoder1), dim=1)
        )
        return self.classifier(decoder1)
