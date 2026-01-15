"""
Training script for solar flare forecasting with ALL baseline models (2024-2025)
Supports: AlexNet, ResNet (18/34/50), EfficientNet (B0/B3/B5/B7), 
DenseNet (121/161/201), MobileNetV3, ViT, Swin Transformer, CNN-ViT Hybrid
"""

import os
import argparse
import yaml
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
import pandas as pd

# ============================================================================
# Model imports (legacy models)
# ============================================================================
from models.alexnet import AlexNet
from models.resnet import ResNet18, ResNet34, ResNet50

# ============================================================================
# Model imports (2024-2025 new baselines)
# ============================================================================
from models import (
    # EfficientNet
    EfficientNetB0, EfficientNetB3, EfficientNetB5, EfficientNetB7,
    # DenseNet
    DenseNet121, DenseNet161, DenseNet201,
    # MobileNet V3
    MobileNetV3Large, MobileNetV3Small,
    # Vision Transformer
    ViTB16, ViTL16,
    # Swin Transformer
    SwinTransformerT, SwinTransformerS, SwinTransformerB,
    # CNN-ViT Hybrid (SOTA)
    CNNViTHybrid,
    # Ensemble
    EnsembleClassifier,
)

# ============================================================================
# Training utilities
# ============================================================================
from data.dataset import SolarFlareDataset
from training.trainer import FlareForecastingTrainer
from training.loss import FlareLoss, BalancedLoss, FocalLoss
from training.metrics import FlareMetrics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AttrDict(dict):
    """Dictionary with attribute access"""
    def __getattr__(self, name):
        return self[name]

    def __setattr__(self, name, value):
        self[name] = value


def dict_to_attrdict(d):
    """Recursively convert dict to AttrDict"""
    if isinstance(d, dict):
        return AttrDict({k: dict_to_attrdict(v) for k, v in d.items()})
    return d


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return dict_to_attrdict(config)


def create_dataloaders(config):
    """Create train, validation, and test dataloaders"""
    
    # Load datasets
    train_dataset = SolarFlareDataset(
        data_dir=config["data"]["data_root"],
        label_file=config["data"]["train_csv"],
        resolution=config["data"]["resolution"],
        num_channels=config["data"]["num_channels"],
        normalization=config["data"]["normalization"],
        cache_size=config["data"]["cache_size"],
        subset_fraction=config["data"]["subset_fraction"],
        selected_channels=config["data"].get("selected_channels", None),
    )

    val_dataset = SolarFlareDataset(
        data_dir=config["data"]["data_root"],
        label_file=config["data"]["val_csv"],
        resolution=config["data"]["resolution"],
        num_channels=config["data"]["num_channels"],
        normalization=config["data"]["normalization"],
        subset_fraction=config["data"]["subset_fraction"],
        selected_channels=config["data"].get("selected_channels", None),
    )

    test_dataset = SolarFlareDataset(
        data_dir=config["data"]["data_root"],
        label_file=config["data"]["test_csv"],
        resolution=config["data"]["resolution"],
        num_channels=config["data"]["num_channels"],
        normalization=config["data"]["normalization"],
        subset_fraction=config["data"]["subset_fraction"],
        selected_channels=config["data"].get("selected_channels", None),
    )

    # Create dataloaders with memory-efficient settings
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=config["training"].get("num_workers", 0),
        pin_memory=config["training"].get("pin_memory", False),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["training"].get("num_workers", 0),
        pin_memory=config["training"].get("pin_memory", False),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["training"].get("num_workers", 0),
        pin_memory=config["training"].get("pin_memory", False),
    )

    return train_loader, val_loader, test_loader


def create_model(config):
    """
    Create model with dynamic input channels
    Supports 20+ models including legacy and 2024-2025 SOTA architectures
    """
    
    # Calculate actual input channels
    selected_channels = config["data"].get("selected_channels", None)
    if selected_channels:
        in_channels = len(selected_channels)
    else:
        in_channels = config["data"]["num_channels"]
    
    logger.info(f"Creating model with in_channels={in_channels}")

    # Select model based on config
    model_name = config["model"].get("name", "resnet18").lower()
    logger.info(f"Model name: {model_name}")

    # ========================================================================
    # LEGACY MODELS (4)
    # ========================================================================
    if model_name == "alexnet":
        model = AlexNet(
            num_classes=config["model"]["num_classes"],
            in_channels=in_channels,
            dropout_rate=config["model"].get("dropout", 0.5),
        )
        logger.info(
            f"Created AlexNet: num_classes={config['model']['num_classes']}, "
            f"in_channels={in_channels}, dropout_rate={config['model'].get('dropout', 0.5)}"
        )

    elif model_name == "resnet18":
        model = ResNet18(
            num_classes=config["model"]["num_classes"],
            in_channels=in_channels,
            pretrained=config["model"].get("pretrained", False),
            dropout=config["model"].get("dropout", 0.3),
        )
        logger.info(f"Created ResNet18 with pretrained={config['model'].get('pretrained', False)}")

    elif model_name == "resnet34":
        model = ResNet34(
            num_classes=config["model"]["num_classes"],
            in_channels=in_channels,
            pretrained=config["model"].get("pretrained", False),
            dropout=config["model"].get("dropout", 0.3),
        )
        logger.info(f"Created ResNet34 with pretrained={config['model'].get('pretrained', False)}")

    elif model_name == "resnet50":
        model = ResNet50(
            num_classes=config["model"]["num_classes"],
            in_channels=in_channels,
            pretrained=config["model"].get("pretrained", False),
            dropout=config["model"].get("dropout", 0.3),
        )
        logger.info(f"Created ResNet50 with pretrained={config['model'].get('pretrained', False)}")

    # ========================================================================
    # EFFICIENTNET SERIES (推荐 ⭐⭐⭐⭐⭐)
    # ========================================================================
    elif model_name == "efficientnet_b0" or model_name == "efficientnetb0":
        model = EfficientNetB0(
            num_classes=config["model"]["num_classes"],
            in_channels=in_channels,
            pretrained=config["model"].get("pretrained", True),
            dropout=config["model"].get("dropout", 0.3),
        )
        logger.info(f"Created EfficientNetB0")

    elif model_name == "efficientnet_b3" or model_name == "efficientnetb3":
        model = EfficientNetB3(
            num_classes=config["model"]["num_classes"],
            in_channels=in_channels,
            pretrained=config["model"].get("pretrained", True),
            dropout=config["model"].get("dropout", 0.3),
        )
        logger.info(f"Created EfficientNetB3")

    elif model_name == "efficientnet_b5" or model_name == "efficientnetb5":
        model = EfficientNetB5(
            num_classes=config["model"]["num_classes"],
            in_channels=in_channels,
            pretrained=config["model"].get("pretrained", True),
            dropout=config["model"].get("dropout", 0.3),
        )
        logger.info(f"Created EfficientNetB5")

    elif model_name == "efficientnet_b7" or model_name == "efficientnetb7":
        model = EfficientNetB7(
            num_classes=config["model"]["num_classes"],
            in_channels=in_channels,
            pretrained=config["model"].get("pretrained", True),
            dropout=config["model"].get("dropout", 0.3),
        )
        logger.info(f"Created EfficientNetB7")

    # ========================================================================
    # DENSENET SERIES (推荐 ⭐⭐⭐⭐)
    # ========================================================================
    elif model_name == "densenet121" or model_name == "densenet_121":
        model = DenseNet121(
            num_classes=config["model"]["num_classes"],
            in_channels=in_channels,
            pretrained=config["model"].get("pretrained", True),
            dropout=config["model"].get("dropout", 0.5),
        )
        logger.info(f"Created DenseNet121")

    elif model_name == "densenet161" or model_name == "densenet_161":
        model = DenseNet161(
            num_classes=config["model"]["num_classes"],
            in_channels=in_channels,
            pretrained=config["model"].get("pretrained", True),
            dropout=config["model"].get("dropout", 0.5),
        )
        logger.info(f"Created DenseNet161")

    elif model_name == "densenet201" or model_name == "densenet_201":
        model = DenseNet201(
            num_classes=config["model"]["num_classes"],
            in_channels=in_channels,
            pretrained=config["model"].get("pretrained", True),
            dropout=config["model"].get("dropout", 0.5),
        )
        logger.info(f"Created DenseNet201")

    # ========================================================================
    # MOBILENET V3 (轻量级推理 ⭐⭐⭐⭐)
    # ========================================================================
    elif model_name == "mobilenet_v3_small" or model_name == "mobilenetv3small":
        model = MobileNetV3Small(
            num_classes=config["model"]["num_classes"],
            in_channels=in_channels,
            pretrained=config["model"].get("pretrained", True),
            dropout=config["model"].get("dropout", 0.2),
        )
        logger.info(f"Created MobileNetV3Small")

    elif model_name == "mobilenet_v3_large" or model_name == "mobilenetv3large":
        model = MobileNetV3Large(
            num_classes=config["model"]["num_classes"],
            in_channels=in_channels,
            pretrained=config["model"].get("pretrained", True),
            dropout=config["model"].get("dropout", 0.2),
        )
        logger.info(f"Created MobileNetV3Large")

    # ========================================================================
    # VISION TRANSFORMER (SOTA ⭐⭐⭐⭐⭐)
    # ========================================================================
    elif model_name == "vit_b16" or model_name == "vitb16":
        model = ViTB16(
            num_classes=config["model"]["num_classes"],
            in_channels=in_channels,
            pretrained=config["model"].get("pretrained", True),
            dropout=config["model"].get("dropout", 0.1),
        )
        logger.info(f"Created ViT-B16")

    elif model_name == "vit_l16" or model_name == "vitl16":
        model = ViTL16(
            num_classes=config["model"]["num_classes"],
            in_channels=in_channels,
            pretrained=config["model"].get("pretrained", True),
            dropout=config["model"].get("dropout", 0.1),
        )
        logger.info(f"Created ViT-L16")

    # ========================================================================
    # SWIN TRANSFORMER (分层多尺度 ⭐⭐⭐⭐)
    # ========================================================================
    elif model_name == "swin_t" or model_name == "swintransformert":
        model = SwinTransformerT(
            num_classes=config["model"]["num_classes"],
            in_channels=in_channels,
            pretrained=config["model"].get("pretrained", True),
            dropout=config["model"].get("dropout", 0.1),
        )
        logger.info(f"Created Swin Transformer-T")

    elif model_name == "swin_s" or model_name == "swintransformers":
        model = SwinTransformerS(
            num_classes=config["model"]["num_classes"],
            in_channels=in_channels,
            pretrained=config["model"].get("pretrained", True),
            dropout=config["model"].get("dropout", 0.1),
        )
        logger.info(f"Created Swin Transformer-S")

    elif model_name == "swin_b" or model_name == "swintransformerb":
        model = SwinTransformerB(
            num_classes=config["model"]["num_classes"],
            in_channels=in_channels,
            pretrained=config["model"].get("pretrained", True),
            dropout=config["model"].get("dropout", 0.1),
        )
        logger.info(f"Created Swin Transformer-B")

    # ========================================================================
    # CNN-ViT HYBRID (SOTA 2024 ⭐⭐⭐⭐⭐)
    # ========================================================================
    elif model_name == "cnn_vit" or model_name == "cnnvit" or model_name == "cnn_vit_hybrid":
        model = CNNViTHybrid(
            num_classes=config["model"]["num_classes"],
            in_channels=in_channels,
            pretrained=config["model"].get("pretrained", True),
            fusion_method=config["model"].get("fusion_method", "concat"),
        )
        logger.info(f"Created CNN-ViT Hybrid (SOTA)")

    else:
        supported_models = (
            "alexnet, resnet18, resnet34, resnet50, "
            "efficientnet_b0/b3/b5/b7, densenet121/161/201, "
            "mobilenet_v3_small/large, vit_b16/l16, "
            "swin_t/s/b, cnn_vit_hybrid"
        )
        raise ValueError(f"Unknown model: {model_name}. Supported: {supported_models}")

    return model


def create_optimizer(model, config):
    """Create optimizer"""
    return AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"].get("weight_decay", 1e-5)),
        betas=tuple(float(x) for x in config["optimizer"].get("betas", [0.9, 0.999])),
    )


def create_scheduler(optimizer, num_epochs, num_steps_per_epoch):
    """Create learning rate scheduler"""
    total_steps = num_epochs * num_steps_per_epoch
    return CosineAnnealingLR(optimizer, T_max=total_steps)


def create_loss_fn(config):
    """Create loss function based on config"""
    loss_type = config.get("training", {}).get("loss_type", "flare").lower()

    if loss_type == "flare":
        # Standard weighted CE, optional focal loss
        class_weights = config.get("training", {}).get("class_weights", None)
        use_focal = config.get("training", {}).get("use_focal", False)
        loss_fn = FlareLoss(
            class_weights=class_weights,
            use_focal=use_focal,
            alpha=config.get("training", {}).get("focal_alpha", 0.25),
            gamma=config.get("training", {}).get("focal_gamma", 2.0),
        )
        logger.info(f"Using FlareLoss (use_focal={use_focal}, class_weights={class_weights})")

    elif loss_type == "balanced":
        # Balanced BCE loss
        pos_weight = config.get("training", {}).get("pos_weight", None)
        loss_fn = BalancedLoss(pos_weight=pos_weight)
        logger.info(f"Using BalancedLoss (pos_weight={pos_weight})")

    elif loss_type == "focal":
        alpha = config.get("training", {}).get("focal_alpha", 0.25)
        gamma = config.get("training", {}).get("focal_gamma", 2.0)
        # Pure focal loss
        loss_fn = FocalLoss(alpha=alpha, gamma=gamma)
        logger.info(f"Using FocalLoss (alpha={alpha}, gamma={gamma})")

    else:
        # Default CE
        loss_fn = nn.CrossEntropyLoss()
        logger.info("Using standard CrossEntropyLoss")

    return loss_fn


def main(args):
    """Main training function"""
    
    # Load configuration
    config = load_config(args.config)
    print(config)

    # Override config with command line arguments
    if args.batch_size:
        config["training"]["batch_size"] = args.batch_size
    if args.resolution:
        config["data"]["resolution"] = args.resolution
    if args.num_epochs:
        config["training"]["num_epochs"] = args.num_epochs
    if args.model:
        config["model"]["name"] = args.model

    # Set random seeds
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)

    # Create output directories
    checkpoint_dir = config["logging"].get("checkpoint_dir", "./checkpoints")
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    # Log config
    logger.info("=" * 80)
    logger.info("Configuration:")
    logger.info("=" * 80)
    logger.info(f" Data root: {config['data']['data_root']}")
    logger.info(f" Resolution: {config['data']['resolution']}")
    logger.info(
        f" Selected channels: {config['data'].get('selected_channels', 'All 13 channels')}"
    )
    logger.info(f" Batch size: {config['training']['batch_size']}")
    logger.info(f" Learning rate: {config['training']['learning_rate']}")
    logger.info(f" Model: {config['model']['name']}")
    logger.info(f" Pretrained: {config['model'].get('pretrained', False)}")
    logger.info(f" Dropout: {config['model'].get('dropout', 'default')}")
    logger.info(f" Mixed precision: {config['training'].get('use_amp', True)}")
    logger.info(
        f" Gradient accumulation steps: {config['training'].get('gradient_accumulation_steps', 1)}"
    )
    logger.info(f" Loss type: {config['training'].get('loss_type', 'flare')}")
    logger.info("=" * 80)

    # Create dataloaders
    logger.info("Creating dataloaders...")
    train_loader, val_loader, test_loader = create_dataloaders(config)
    logger.info(f"Train samples: {len(train_loader.dataset)}")
    logger.info(f"Val samples: {len(val_loader.dataset)}")
    logger.info(f"Test samples: {len(test_loader.dataset)}")

    # Create model
    logger.info("Creating model...")
    model = create_model(config)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {total_params:,} (trainable: {trainable_params:,})")

    # Create optimizer and scheduler
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config["training"]["num_epochs"], len(train_loader))

    # Create loss function
    loss_fn = create_loss_fn(config)

    # Create metrics
    metrics = FlareMetrics()

    # Create trainer
    device = (
        "cuda"
        if config.get("device", {}).get("cuda", True) and torch.cuda.is_available()
        else "cpu"
    )
    logger.info(f"Using device: {device}")

    trainer = FlareForecastingTrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
        metrics=metrics,
        device=device,
        config=config,
    )

    # Train model
    logger.info("=" * 80)
    logger.info("Starting training...")
    logger.info("=" * 80)
    trainer.train(train_loader, val_loader)

    # Evaluate on test set
    logger.info("=" * 80)
    logger.info("Evaluating on test set...")
    logger.info("=" * 80)
    test_loss, test_metrics = trainer.evaluate(test_loader)
    logger.info(f"Test Loss: {test_loss:.4f}")
    logger.info(f"Test Metrics:")
    for key, val in test_metrics.items():
        logger.info(f" {key}: {val:.4f}")
    logger.info("=" * 80)
    logger.info("Training completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Solar Flare Forecasting Training (2024-2025)")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    parser.add_argument("--resolution", type=int, default=None, help="Override resolution")
    parser.add_argument("--num_epochs", type=int, default=None, help="Override num epochs")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Override model name. Supported: alexnet, resnet18/34/50, "
            "efficientnet_b0/b3/b5/b7, densenet121/161/201, "
            "mobilenet_v3_small/large, vit_b16/l16, "
            "swin_t/s/b, cnn_vit_hybrid"
        ),
    )
    args = parser.parse_args()
    main(args)
