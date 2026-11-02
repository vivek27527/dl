"""Neural Network Models: Supervised CNN Defect Classifier & Convolutional Autoencoder."""
from __future__ import annotations

import torch
from torch import nn
import torchvision.models as models


class ResNet50Defect(nn.Module):
    """Transfer Learning Industrial Defect Classifier based on ResNet-50.
    
    Uses pre-trained ImageNet weights with feature extraction backbone and
    fine-tuning on upper residual blocks + dense classification head.
    """

    def __init__(self, pretrained: bool = True, fine_tune_layers: list[str] | None = None) -> None:
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        self.resnet = models.resnet50(weights=weights)

        # By default fine-tune layer4 (deep feature representations) and the new classification head
        if fine_tune_layers is None:
            fine_tune_layers = ["layer4", "fc"]

        for name, param in self.resnet.named_parameters():
            if not any(layer in name for layer in fine_tune_layers):
                param.requires_grad = False

        in_features = self.resnet.fc.in_features  # 2048
        self.resnet.fc = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.resnet(x).squeeze(1)


class DefectCNN(nn.Module):
    """Convolution → ReLU → Pooling → Dense → Output architecture for Defect Inspection.
    
    Flow:
      1. Feature Extractor:
         Block 1: Conv2D(3 -> 32) -> BatchNorm -> ReLU -> MaxPool2D(2x2)
         Block 2: Conv2D(32 -> 64) -> BatchNorm -> ReLU -> MaxPool2D(2x2)
         Block 3: Conv2D(64 -> 128) -> BatchNorm -> ReLU -> MaxPool2D(2x2)
         Block 4: Conv2D(128 -> 256) -> BatchNorm -> ReLU -> MaxPool2D(2x2)
      2. Classifier Head:
         AdaptiveAvgPool2D(1) -> Flatten
         Dense(256 -> 128) -> ReLU -> Dropout(0.4)
         Dense(128 -> 1) -> Sigmoid Output (via BCEWithLogitsLoss during training)
    """

    def __init__(self) -> None:
        super().__init__()
        channels = [32, 64, 128, 256]
        blocks = []
        in_ch = 3
        for out_ch in channels:
            blocks.extend(
                [
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                ]
            )
            in_ch = out_ch
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        return self.head(feat).squeeze(1)


class ConvAutoencoder(nn.Module):
    """Convolutional Autoencoder for Unsupervised Anomaly Detection.
    
    Trained strictly on defect-free ('good') parts.
    Defective areas produce high reconstruction error residuals.
    """

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),   # 128 -> 64
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # 64 -> 32
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), # 32 -> 16
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 128, 3, stride=2, padding=1, output_padding=1), # 16 -> 32
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1), # 32 -> 64
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),  # 64 -> 128
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def get_device() -> torch.device:
    """Return CUDA device if available, else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_model(name: str = "resnet50", pretrained: bool = True) -> nn.Module:
    """Factory function returning the specified defect classifier model."""
    if name.lower() in ("resnet50", "resnet", "resnet-50"):
        return ResNet50Defect(pretrained=pretrained)
    return DefectCNN()

