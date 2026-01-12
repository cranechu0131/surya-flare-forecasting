"""
ResNet models modified for 13-channel solar images
"""

import torch
import torch.nn as nn
from torchvision.models import resnet18, resnet34, resnet50, ResNet18_Weights, ResNet34_Weights, ResNet50_Weights
import logging

logger = logging.getLogger(__name__)


class ResNetBase(nn.Module):
    """Base ResNet class with dynamic input channels"""

    def __init__(self, num_classes=2, in_channels=13, pretrained=False):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.pretrained = pretrained

    def _modify_first_conv(self, model, in_channels):
        """Modify first conv layer to accept custom number of input channels"""
        original_conv = model.conv1

        # Create new conv layer with custom input channels
        new_conv = nn.Conv2d(
            in_channels,
            original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=original_conv.bias is not None,
        )

        # Initialize weights
        with torch.no_grad():
            if self.pretrained:
                if in_channels == 3:
                    # Direct copy if channels match
                    new_conv.weight[:] = original_conv.weight.clone()
                elif in_channels > 3:
                    # Copy first 3 channels, extend with average
                    new_conv.weight[:, :3, :, :].copy_(original_conv.weight)
                    mean_w = original_conv.weight.mean(dim=1, keepdim=True)
                    new_conv.weight[:, 3:, :, :].copy_(mean_w.repeat(1, in_channels - 3, 1, 1))
                else:
                    # Take subset of channels
                    new_conv.weight[:, :in_channels, :, :].copy_(original_conv.weight[:, :in_channels, :, :])
                
                # Copy bias if exists
                if original_conv.bias is not None:
                    new_conv.bias.data = original_conv.bias.data.clone()
            else:
                # Random initialization for non-pretrained
                nn.init.kaiming_normal_(new_conv.weight, mode='fan_out', nonlinearity='relu')
                if new_conv.bias is not None:
                    nn.init.zeros_(new_conv.bias)

        return new_conv


class ResNet18(ResNetBase):
    """ResNet-18 for solar flare forecasting with dynamic input channels"""

    def __init__(self, num_classes=2, in_channels=13, pretrained=False, dropout=0.3):
        super().__init__(num_classes, in_channels, pretrained)

        # Load ResNet18
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = resnet18(weights=weights)

        # Modify first conv layer
        self.model.conv1 = self._modify_first_conv(self.model, in_channels)

        # Add dropout
        self.dropout = nn.Dropout(p=dropout)

        # Modify final FC layer
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

        logger.info(f"ResNet18 created with in_channels={in_channels}, num_classes={num_classes}, pretrained={pretrained}")

    def forward(self, x):
        """Forward pass through ResNet18"""
        # Conv1 + BN + ReLU + MaxPool
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)

        # Residual blocks
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)

        # Global average pooling
        x = self.model.avgpool(x)
        x = torch.flatten(x, 1)

        # Dropout
        x = self.dropout(x)

        # Final FC layer
        x = self.model.fc(x)

        return x


class ResNet34(ResNetBase):
    """ResNet-34 for solar flare forecasting with dynamic input channels"""

    def __init__(self, num_classes=2, in_channels=13, pretrained=False, dropout=0.3):
        super().__init__(num_classes, in_channels, pretrained)

        # Load ResNet34
        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = resnet34(weights=weights)

        # Modify first conv layer
        self.model.conv1 = self._modify_first_conv(self.model, in_channels)

        # Add dropout
        self.dropout = nn.Dropout(p=dropout)

        # Modify final FC layer
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

        logger.info(f"ResNet34 created with in_channels={in_channels}, num_classes={num_classes}, pretrained={pretrained}")

    def forward(self, x):
        """Forward pass through ResNet34"""
        # Conv1 + BN + ReLU + MaxPool
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)

        # Residual blocks
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)

        # Global average pooling
        x = self.model.avgpool(x)
        x = torch.flatten(x, 1)

        # Dropout
        x = self.dropout(x)

        # Final FC layer
        x = self.model.fc(x)

        return x


class ResNet50(ResNetBase):
    """ResNet-50 for solar flare forecasting with dynamic input channels"""

    def __init__(self, num_classes=2, in_channels=13, pretrained=False, dropout=0.3):
        super().__init__(num_classes, in_channels, pretrained)

        # Load ResNet50
        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = resnet50(weights=weights)

        # Modify first conv layer
        self.model.conv1 = self._modify_first_conv(self.model, in_channels)

        # Add dropout
        self.dropout = nn.Dropout(p=dropout)

        # Modify final FC layer
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)


        logger.info(f"ResNet50 created with in_channels={in_channels}, num_classes={num_classes}, pretrained={pretrained}")

    def forward(self, x):
        """Forward pass through ResNet50"""
        # Conv1 + BN + ReLU + MaxPool
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)

        # Residual blocks
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)

        # Global average pooling
        x = self.model.avgpool(x)
        x = torch.flatten(x, 1)

        # Dropout
        x = self.dropout(x)

        # Final FC layer
        x = self.model.fc(x)

        return x