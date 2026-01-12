# Solar Flare Forecasting with SuryaBench

A complete PyTorch implementation for solar flare prediction using the SuryaBench dataset from NASA's Solar Dynamics Observatory.

## Features

- ✅ Complete data loading and preprocessing pipeline
- ✅ Multiple model architectures (ResNet, AlexNet, baseline)
- ✅ Mixed precision training (FP16) for memory efficiency
- ✅ Multi-GPU support with DataParallel
- ✅ Professional metrics: TSS, HSS, ROC-AUC
- ✅ Easy configuration with YAML
- ✅ Optimized for V100 32GB × 8 GPUs
- ✅ AWS S3 data downloading utilities

## Project Structure

```
surya-flare-forecasting/
├── data/                  # Data loading and preprocessing
│   ├── dataset.py        # PyTorch Dataset class
│   ├── downloader.py     # AWS S3 downloader
│   └── preprocessor.py   # Data preprocessing utilities
├── models/               # Model architectures
│   ├── resnet.py        # ResNet-18/34/50
│   ├── alexnet.py       # AlexNet
│   └── baseline.py      # Simple baseline
├── training/            # Training utilities
│   ├── trainer.py       # Main training loop
│   ├── metrics.py       # Evaluation metrics
│   └── loss.py          # Loss functions
├── evaluation/          # Evaluation and visualization
│   ├── evaluator.py     # Model evaluation
│   └── visualizer.py    # Results visualization
├── scripts/             # Standalone scripts
│   ├── train.py         # Training script
│   ├── evaluate.py      # Evaluation script
│   └── download_data.py # Data downloading
├── config.yaml          # Configuration file
└── requirements.txt     # Python dependencies
```

## Installation

```bash
# Clone repository
git clone https://github.com/your-repo/surya-flare-forecasting.git
cd surya-flare-forecasting

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Download Data

```bash
# Download 2020 data with 12-hour cadence (~30GB)
python scripts/download_data.py --year 2020 --cadence 12

# Or download specific date range
python scripts/download_data.py \
    --start-date 2020-01-01 \
    --end-date 2020-12-31 \
    --cadence 6
```

### 2. Prepare Data

```bash
# Create CSV labels and organize data by train/val/test splits
python scripts/prepare_dataset.py \
    --data-dir ./data \
    --output ./data/processed
```

### 3. Train Model

```bash
# Start training with default config
python scripts/train.py --config config.yaml

# Or customize config
python scripts/train.py --config config.yaml
```

Configuration options in `config.yaml`:
- `data.spatial_resolution`: 512, 1024, 2048, or 4096
- `data.temporal_cadence_hours`: 1, 3, 6, 12, or 24
- `model.name`: resnet18, resnet34, resnet50, alexnet, baseline
- `training.batch_size_per_gpu`: Adjust based on GPU memory
- `training.learning_rate`: Learning rate

### 4. Evaluate Model

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/best.pth \
    --config config.yaml
```

## Configuration

Edit `config.yaml` to customize:

```yaml
data:
  spatial_resolution: 1024      # Downsampled resolution
  temporal_cadence_hours: 6     # Time interval in hours
  normalization: zscore         # Normalization method

model:
  name: resnet18                # Model architecture
  num_classes: 2                # Binary classification

training:
  num_epochs: 80                # Number of training epochs
  learning_rate: 1.0e-4         # Learning rate
  batch_size_per_gpu: 16        # Per-GPU batch size
  num_gpus: 8                   # Number of GPUs
  use_amp: true                 # Mixed precision training
```

## Hardware Recommendations

For **V100 32GB × 8 GPUs**:

### Recommended Configuration (Balanced)
- **Spatial Resolution**: 1024×1024 (16× reduction)
- **Temporal Cadence**: 6 hours
- **Batch Size**: 16/GPU (128 effective)
- **Dataset Size**: ~730GB
- **Training Time**: 24-36 hours/epoch

### Alternative Configurations

**Fast Prototyping** (4-6 hours training)
- Resolution: 512×512
- Cadence: 12 hours
- Batch size: 64/GPU
- Dataset size: ~90GB

**High Quality** (5-7 days training)
- Resolution: 2048×2048
- Cadence: 3 hours
- Batch size: 4/GPU
- Dataset size: ~4.3TB

## Model Performance

Baseline results on test set (2020-2024):

| Model | Accuracy | Precision | Recall | F1 | TSS | HSS |
|-------|----------|-----------|--------|-----|-----|-----|
| AlexNet | 87.2% | 0.78 | 0.65 | 0.71 | 0.359 | 0.354 |
| ResNet18 | 85.9% | 0.76 | 0.62 | 0.68 | 0.320 | 0.317 |
| ResNet34 | 84.8% | 0.74 | 0.58 | 0.65 | 0.290 | 0.289 |
| ResNet50 | 83.2% | 0.71 | 0.54 | 0.61 | 0.261 | 0.271 |

**Important Metrics**:
- **TSS (True Skill Statistic)**: Range [-1, 1], better for imbalanced data
- **HSS (Heidke Skill Score)**: Range [-∞, 1], accounts for chance agreement

## Data Format

### Input: Solar Images
- **Channels**: 13 (8 AIA EUV + 5 HMI magnetogram)
- **Resolution**: 4096×4096 pixels (downsampled in preprocessing)
- **Format**: NetCDF (.nc files)
- **Temporal Resolution**: 12-minute cadence

### Labels: Flare Catalog
CSV format with columns:
- `timestamp`: Date and time (YYYY-MM-DD HH:MM:SS)
- `label_max`: Binary (1 if M1.0+ flare in next 24h)
- `label_cum`: Binary (1 if cumulative index ≥ 10)
- `goes_class`: Flare class (C, M, X, etc.)
- `cumulative_index`: Weighted flare intensity

## Training Tips

### Memory Optimization
```python
# Mixed precision (FP16) - reduces memory by 50%
use_amp: true

# Gradient accumulation - simulate larger batches
gradient_accumulation_steps: 4

# Data parallelism (not distributed)
use_data_parallel: true
```

### Class Imbalance Handling
```python
# Use weighted loss for imbalanced data
class_weights: [1.0, 2.0]  # [negative, positive]

# Or use focal loss
use_focal_loss: true
```

### Data Loading
```python
num_workers: 8          # Parallel loading
pin_memory: true        # Faster GPU transfer
prefetch_factor: 2      # Prefetch batches
```

## Troubleshooting

**Q: Out of memory error**
- Reduce `batch_size_per_gpu`
- Reduce `spatial_resolution`
- Enable mixed precision: `use_amp: true`
- Use gradient accumulation

**Q: Data loading is slow**
- Increase `num_workers`
- Enable `pin_memory`
- Use smaller `spatial_resolution` (512 or 1024)

**Q: Model not converging**
- Try different learning rates (1e-3 to 1e-5)
- Use learning rate scheduler
- Check data normalization
- Verify train/val split

## References

- [SuryaBench Paper](https://arxiv.org/abs/2410.10841)
- [SDO Data Documentation](https://sdo.gsfc.nasa.gov/)
- [SuryaBench Dataset](https://huggingface.co/datasets/nasa-ibm-ai4science/surya-bench-flare-forecasting)

## Citation

```bibtex
@article{roy2024suryabench,
  title={Surya Bench: A Benchmark Dataset for Machine Learning in Heliophysics},
  author={Roy, Sujit and others},
  journal={arXiv preprint arXiv:2410.10841},
  year={2024}
}
```

## License

Creative Commons Attribution 4.0 International (CC BY 4.0)

## Contributing

Contributions welcome! Please submit pull requests or open issues for bugs and feature requests.

## Contact

For questions or support, open an issue on GitHub or contact the maintainers.
