"""
Binary Classification Baseline Models - Simplified (Compatible Version)
不包含 ViT/Swin (需要 torchvision>=0.16.0)

包含模型:
  - EfficientNet (B0/B3/B5/B7) ⭐
  - DenseNet (121/161/201) ⭐
  - MobileNet V3 (Small/Large) ⭐
"""

import torch
import torch.nn as nn
from torchvision.models import (
    efficientnet_b0, efficientnet_b3, efficientnet_b5, efficientnet_b7,
    EfficientNet_B0_Weights, EfficientNet_B3_Weights, EfficientNet_B5_Weights, EfficientNet_B7_Weights,
    densenet121, densenet161, densenet201,
    DenseNet121_Weights, DenseNet161_Weights, DenseNet201_Weights,
    mobilenet_v3_small, mobilenet_v3_large,
    MobileNet_V3_Small_Weights, MobileNet_V3_Large_Weights,
)
import logging

logger = logging.getLogger(__name__)


# ============================================================================
# EFFICIENTNET SERIES (推荐 ⭐⭐⭐⭐⭐)
# ============================================================================

class EfficientNetBase(nn.Module):
    """EfficientNet base class for binary classification"""
    
    def __init__(self, model_name='b3', num_classes=2, in_channels=13, pretrained=True, dropout=0.3):
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.pretrained = pretrained
        
        # Load model
        if model_name == 'b0':
            weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            self.model = efficientnet_b0(weights=weights)
        elif model_name == 'b3':
            weights = EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
            self.model = efficientnet_b3(weights=weights)
        elif model_name == 'b5':
            weights = EfficientNet_B5_Weights.IMAGENET1K_V1 if pretrained else None
            self.model = efficientnet_b5(weights=weights)
        elif model_name == 'b7':
            weights = EfficientNet_B7_Weights.IMAGENET1K_V1 if pretrained else None
            self.model = efficientnet_b7(weights=weights)
        else:
            raise ValueError(f"Unknown EfficientNet variant: {model_name}")
        
        # Modify first conv for different input channels
        self._modify_first_conv(in_channels)
        
        # Add dropout
        self.dropout = nn.Dropout(p=dropout)
        
        # Modify classifier
        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(in_features, num_classes)
        
        logger.info(f"EfficientNet-{model_name} created with in_channels={in_channels}, num_classes={num_classes}")
    
    def _modify_first_conv(self, in_channels):
        """Adapt first conv layer to different number of input channels"""
        original_conv = self.model.features[0][0]
        
        new_conv = nn.Conv2d(
            in_channels,
            original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=original_conv.bias is not None,
        )
        
        with torch.no_grad():
            if self.pretrained and in_channels != 3:
                if in_channels > 3:
                    new_conv.weight[:, :3, :, :].copy_(original_conv.weight)
                    mean_w = original_conv.weight.mean(dim=1, keepdim=True)
                    new_conv.weight[:, 3:, :, :].copy_(mean_w.repeat(1, in_channels - 3, 1, 1))
                else:
                    new_conv.weight[:, :in_channels, :, :].copy_(original_conv.weight[:, :in_channels, :, :])
                
                if original_conv.bias is not None:
                    new_conv.bias.data = original_conv.bias.data.clone()
            elif not self.pretrained:
                nn.init.kaiming_normal_(new_conv.weight, mode='fan_out', nonlinearity='relu')
                if new_conv.bias is not None:
                    nn.init.zeros_(new_conv.bias)
        
        self.model.features[0][0] = new_conv
    
    def forward(self, x):
        x = self.model.features(x)
        x = self.model.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.model.classifier(x)
        return x


class EfficientNetB0(EfficientNetBase):
    def __init__(self, num_classes=2, in_channels=13, pretrained=True, dropout=0.3):
        super().__init__('b0', num_classes, in_channels, pretrained, dropout)


class EfficientNetB3(EfficientNetBase):
    def __init__(self, num_classes=2, in_channels=13, pretrained=True, dropout=0.3):
        super().__init__('b3', num_classes, in_channels, pretrained, dropout)


class EfficientNetB5(EfficientNetBase):
    def __init__(self, num_classes=2, in_channels=13, pretrained=True, dropout=0.3):
        super().__init__('b5', num_classes, in_channels, pretrained, dropout)


class EfficientNetB7(EfficientNetBase):
    def __init__(self, num_classes=2, in_channels=13, pretrained=True, dropout=0.3):
        super().__init__('b7', num_classes, in_channels, pretrained, dropout)


# ============================================================================
# DENSENET SERIES (推荐 ⭐⭐⭐⭐)
# ============================================================================

class DenseNetBase(nn.Module):
    """DenseNet for binary classification"""
    
    def __init__(self, model_name='121', num_classes=2, in_channels=13, pretrained=True, dropout=0.5):
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.pretrained = pretrained
        
        # Load model
        if model_name == '121':
            weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
            self.model = densenet121(weights=weights)
        elif model_name == '161':
            weights = DenseNet161_Weights.IMAGENET1K_V1 if pretrained else None
            self.model = densenet161(weights=weights)
        elif model_name == '201':
            weights = DenseNet201_Weights.IMAGENET1K_V1 if pretrained else None
            self.model = densenet201(weights=weights)
        else:
            raise ValueError(f"Unknown DenseNet variant: {model_name}")
        
        # Modify first conv
        self._modify_first_conv(in_channels)
        
        # Modify classifier
        in_features = self.model.classifier.in_features
        self.model.classifier = nn.Linear(in_features, num_classes)
        self.dropout = nn.Dropout(p=dropout)
        
        logger.info(f"DenseNet-{model_name} created with in_channels={in_channels}, num_classes={num_classes}")
    
    def _modify_first_conv(self, in_channels):
        """Adapt first conv layer"""
        original_conv = self.model.features.conv0
        
        new_conv = nn.Conv2d(
            in_channels,
            original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=original_conv.bias is not None,
        )
        
        with torch.no_grad():
            if self.pretrained and in_channels != 3:
                if in_channels > 3:
                    new_conv.weight[:, :3, :, :].copy_(original_conv.weight)
                    mean_w = original_conv.weight.mean(dim=1, keepdim=True)
                    new_conv.weight[:, 3:, :, :].copy_(mean_w.repeat(1, in_channels - 3, 1, 1))
                else:
                    new_conv.weight[:, :in_channels, :, :].copy_(original_conv.weight[:, :in_channels, :, :])
                
                if original_conv.bias is not None:
                    new_conv.bias.data = original_conv.bias.data.clone()
        
        self.model.features.conv0 = new_conv
    
    def forward(self, x):
        x = self.model.features(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.model.classifier(x)
        return x


class DenseNet121(DenseNetBase):
    def __init__(self, num_classes=2, in_channels=13, pretrained=True, dropout=0.5):
        super().__init__('121', num_classes, in_channels, pretrained, dropout)


class DenseNet161(DenseNetBase):
    def __init__(self, num_classes=2, in_channels=13, pretrained=True, dropout=0.5):
        super().__init__('161', num_classes, in_channels, pretrained, dropout)


class DenseNet201(DenseNetBase):
    def __init__(self, num_classes=2, in_channels=13, pretrained=True, dropout=0.5):
        super().__init__('201', num_classes, in_channels, pretrained, dropout)


# ============================================================================
# MOBILENET V3 (轻量级推理 ⭐⭐⭐⭐)
# ============================================================================

class MobileNetV3Base(nn.Module):
    """MobileNet V3 for binary classification with efficient inference"""
    
    def __init__(self, model_name='large', num_classes=2, in_channels=13, pretrained=True, dropout=0.2):
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.pretrained = pretrained
        
        # Load model
        if model_name == 'large':
            weights = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
            self.model = mobilenet_v3_large(weights=weights)
        elif model_name == 'small':
            weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
            self.model = mobilenet_v3_small(weights=weights)
        else:
            raise ValueError(f"Unknown MobileNet V3 variant: {model_name}")
        
        # Modify first conv
        self._modify_first_conv(in_channels)
        
        # Modify classifier head
        in_features = self.model.classifier[-1].in_features
        self.model.classifier[-1] = nn.Linear(in_features, num_classes)
        
        # Add dropout before classifier
        self.dropout = nn.Dropout(p=dropout)
        
        logger.info(f"MobileNet-V3-{model_name} created with in_channels={in_channels}, num_classes={num_classes}")
    
    def _modify_first_conv(self, in_channels):
        """Adapt first conv layer"""
        original_conv = self.model.features[0][0]
        
        new_conv = nn.Conv2d(
            in_channels,
            original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=original_conv.bias is not None,
        )
        
        with torch.no_grad():
            if self.pretrained and in_channels != 3:
                if in_channels > 3:
                    new_conv.weight[:, :3, :, :].copy_(original_conv.weight)
                    mean_w = original_conv.weight.mean(dim=1, keepdim=True)
                    new_conv.weight[:, 3:, :, :].copy_(mean_w.repeat(1, in_channels - 3, 1, 1))
                else:
                    new_conv.weight[:, :in_channels, :, :].copy_(original_conv.weight[:, :in_channels, :, :])
        
        self.model.features[0][0] = new_conv
    
    def forward(self, x):
        x = self.model.features(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.model.classifier(x)
        return x


class MobileNetV3Large(MobileNetV3Base):
    def __init__(self, num_classes=2, in_channels=13, pretrained=True, dropout=0.2):
        super().__init__('large', num_classes, in_channels, pretrained, dropout)


class MobileNetV3Small(MobileNetV3Base):
    def __init__(self, num_classes=2, in_channels=13, pretrained=True, dropout=0.2):
        super().__init__('small', num_classes, in_channels, pretrained, dropout)


# ============================================================================
# 占位符 (ViT/Swin/CNN-ViT - 需要更新 torchvision)
# ============================================================================

class _UnavailableModel:
    """占位符模型 - 当依赖不足时使用"""
    def __init__(self, *args, **kwargs):
        raise RuntimeError(
            "此模型需要 torchvision>=0.16.0\n"
            "升级方案: pip install --upgrade torchvision>=0.16.0"
        )

# 创建占位符
ViTB16 = _UnavailableModel
ViTL16 = _UnavailableModel
SwinTransformerT = _UnavailableModel
SwinTransformerS = _UnavailableModel
SwinTransformerB = _UnavailableModel
CNNViTHybrid = _UnavailableModel
EnsembleClassifier = _UnavailableModel

# ============================================================================
# 导出列表
# ============================================================================

__all__ = [
    # EfficientNet
    'EfficientNetB0', 'EfficientNetB3', 'EfficientNetB5', 'EfficientNetB7',
    # DenseNet
    'DenseNet121', 'DenseNet161', 'DenseNet201',
    # MobileNet V3
    'MobileNetV3Large', 'MobileNetV3Small',
    # 占位符
    'ViTB16', 'ViTL16', 'SwinTransformerT', 'SwinTransformerS', 'SwinTransformerB',
    'CNNViTHybrid', 'EnsembleClassifier',
]
