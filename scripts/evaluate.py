#!/usr/bin/env python3
"""
Evaluate trained model on test set
Usage: python scripts/evaluate.py --checkpoint checkpoints/best.pth --config config.yaml
"""

import argparse
import yaml
import torch
from pathlib import Path

from data import SolarFlareDataset
from models import ResNet18, ResNet34, ResNet50, AlexNet, SimpleBaseline
from evaluation import FlareEvaluator
from training.metrics import FlareMetrics


def load_config(config_path):
    """Load config from YAML"""
    class AttrDict(dict):
        def __getattr__(self, name):
            try:
                return self[name]
            except KeyError:
                raise AttributeError(name)

    def dict_to_attrdict(d):
        if isinstance(d, dict):
            return AttrDict({k: dict_to_attrdict(v) for k, v in d.items()})
        return d

    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)

    return dict_to_attrdict(config_dict)


def create_model(config, checkpoint_path):
    """Create and load model"""
    model_name = config.model.name

    if model_name == 'resnet18':
        model = ResNet18(
            num_classes=config.model.num_classes,
            in_channels=config.model.input_channels
        )
    elif model_name == 'resnet34':
        model = ResNet34(
            num_classes=config.model.num_classes,
            in_channels=config.model.input_channels
        )
    elif model_name == 'resnet50':
        model = ResNet50(
            num_classes=config.model.num_classes,
            in_channels=config.model.input_channels
        )
    elif model_name == 'alexnet':
        model = AlexNet(
            num_classes=config.model.num_classes,
            in_channels=config.model.input_channels
        )
    elif model_name == 'baseline':
        model = SimpleBaseline(
            num_classes=config.model.num_classes,
            in_channels=config.model.input_channels
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    # Load weights
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])

    return model


def main(args):
    # Config
    config = load_config(args.config)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create model
    print(f"Loading model from {args.checkpoint}")
    model = create_model(config, args.checkpoint)

    # Create dataset
    test_dataset = SolarFlareDataset(
        data_dir=f"{config.data.data_root}/test",
        label_file=config.data.test_csv,
        resolution=config.data.spatial_resolution,
        normalization=config.data.normalization
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=config.training.batch_size_per_gpu * config.training.num_gpus,
        shuffle=False,
        num_workers=config.training.num_workers
    )

    # Evaluate
    evaluator = FlareEvaluator(model, device=device)
    metrics, preds, targets, probs, timestamps = evaluator.evaluate(test_loader)

    # Save results
    import pandas as pd
    results_df = pd.DataFrame({
        'timestamp': timestamps,
        'prediction': preds,
        'probability': probs,
        'ground_truth': targets,
        'correct': preds == targets
    })
    results_df.to_csv('evaluation_results.csv', index=False)
    print("Results saved to evaluation_results.csv")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate solar flare model')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to config file')
    args = parser.parse_args()

    main(args)
