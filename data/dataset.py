"""
Solar Flare Forecasting Dataset

PyTorch Dataset class for loading and processing SuryaBench data
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from pathlib import Path
import warnings
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SolarFlareDataset(Dataset):
    """
    PyTorch Dataset for solar flare forecasting using SuryaBench data.
    
    Loads NetCDF files from SDO and matches them with flare labels.
    Includes data augmentation to improve model generalization.
    Supports selective channel loading.
    """

    def __init__(
        self,
        data_dir,
        label_file,
        resolution=1024,
        num_channels=13,
        normalization='zscore',
        transform=None,
        cache_size=100,
        subset_fraction=1.0,
        augment=True,
        selected_channels=None
    ):
        """
        Args:
            data_dir (str): Directory containing NetCDF files
            label_file (str): Path to CSV with flare labels
            resolution (int): Target image resolution (512, 1024, 2048, 4096)
            num_channels (int): Number of channels (default 13)
            normalization (str): Type of normalization ('zscore', 'minmax', 'log')
            transform (callable): Optional transforms to apply
            cache_size (int): Number of samples to cache in memory
            subset_fraction (float): Use only a fraction of data (for testing)
            augment (bool): Whether to apply data augmentation
            selected_channels (list): List of channel names to use. If None, use all 13 channels.
                                     Options: 'aia94', 'aia131', 'aia171', 'aia193', 'aia211', 
                                             'aia304', 'aia335', 'aia1600', 'hmi_bx', 'hmi_by', 
                                             'hmi_bz', 'hmi_blos', 'hmi_vlos'
        """
        self.data_dir = Path(data_dir)
        self.resolution = resolution
        self.normalization = normalization
        self.transform = transform
        self.cache = {}
        self.cache_size = cache_size
        self.augment = augment
        self.selected_channels = selected_channels

        # Define all 13 channels
        self.all_channel_names = ['aia94', 'aia131', 'aia171', 'aia193', 'aia211', 'aia304', 'aia335', 'aia1600', 'hmi_m', 'hmi_bx', 'hmi_by', 'hmi_bz', 'hmi_v']

        # If selected_channels specified, use only those; otherwise use all
        if self.selected_channels:
            # Validate that all selected channels are valid
            invalid_channels = [ch for ch in self.selected_channels if ch not in self.all_channel_names]
            if invalid_channels:
                raise ValueError(
                    f"Invalid channel names: {invalid_channels}\n"
                    f"Valid options are: {self.all_channel_names}"
                )
            self.channel_names = self.selected_channels
            self.num_channels = len(self.selected_channels)
            logger.info(f"Using {self.num_channels} selected channels: {self.selected_channels}")
        else:
            self.channel_names = self.all_channel_names
            self.num_channels = num_channels
            logger.info(f"Using all {self.num_channels} channels")

        # 1. 递归扫描所有 NetCDF 文件
        self.data_files = sorted(self.data_dir.rglob("*.nc"))
        logger.info(f"Found {len(self.data_files)} NetCDF files under {self.data_dir}")

        # 2. 读取标签 CSV
        try:
            self.labels_df = pd.read_csv(label_file)
            logger.info(f"Loaded {len(self.labels_df)} labels from {label_file}")
        except FileNotFoundError:
            logger.warning(f"Label file not found: {label_file}")
            self.labels_df = pd.DataFrame()

        # 3. 匹配时间戳与文件
        if len(self.labels_df) > 0 and len(self.data_files) > 0:
            # 构建文件名索引：20120201_0000 -> Path(...)
            self.timestamp_to_file = {f.stem: f for f in self.data_files}

            valid_indices = []
            ts_keys = []
            
            for idx, row in self.labels_df.iterrows():
                try:
                    # 解析时间戳（假设格式能被 pd.to_datetime 理解）
                    ts = pd.to_datetime(row["timestamp"])
                    ts_key = ts.strftime("%Y%m%d_%H%M")  # 例如 20120201_0000

                    if ts_key in self.timestamp_to_file:
                        valid_indices.append(idx)
                        ts_keys.append(ts_key)
                except Exception as e:
                    logger.debug(f"Skipping row {idx}: {e}")
                    continue

            # 先过滤 DataFrame，再添加 ts_key 列
            self.labels_df = self.labels_df.iloc[valid_indices].reset_index(drop=True)
            self.labels_df["ts_key"] = ts_keys
            
            logger.info(f"Valid samples after matching: {len(self.labels_df)}")
        else:
            logger.warning("No valid labels or data files found")

        # 4. 子集采样（用于快速测试）
        if subset_fraction < 1.0 and len(self.labels_df) > 0:
            subset_size = max(1, int(len(self.labels_df) * subset_fraction))
            self.labels_df = self.labels_df.iloc[:subset_size].reset_index(drop=True)
            logger.info(f"Using subset: {len(self.labels_df)} samples")

        # 5. 初始化归一化参数
        if self.normalization == "zscore":
            self.channel_means = np.zeros(self.num_channels, dtype=np.float32)
            self.channel_stds = np.ones(self.num_channels, dtype=np.float32)
        else:
            self.channel_means = None
            self.channel_stds = None
        
        # 6. 打印类分布
        self._print_class_distribution()

    def _print_class_distribution(self):
        """Print class distribution for debugging"""
        if len(self.labels_df) > 0:
            # 尝试从不同的可能列名中读取标签
            label_col = None
            for col in ['label', 'label_max', 'label_cum', 'flare_class', 'is_flare']:
                if col in self.labels_df.columns:
                    label_col = col
                    break
            
            if label_col:
                labels = self.labels_df[label_col].values
                unique, counts = np.unique(labels, return_counts=True)
                logger.info("Class distribution:")
                for u, c in zip(unique, counts):
                    pct = 100 * c / len(labels)
                    logger.info(f"  Class {u}: {c} ({pct:.1f}%)")

    def _load_data(self, idx):
        """Load data from NetCDF file"""
        try:
            import xarray as xr

            row = self.labels_df.iloc[idx]
            ts_key = row["ts_key"]

            if ts_key not in self.timestamp_to_file:
                raise FileNotFoundError(f"Timestamp key {ts_key} not in file index")

            nc_file = self.timestamp_to_file[ts_key]
            ds = xr.open_dataset(nc_file)

            channels = []
            missing_channels = []
            
            for ch_name in self.channel_names:
                if ch_name in ds:
                    ch_data = ds[ch_name].values.astype(np.float32)
                    channels.append(ch_data)
                else:
                    missing_channels.append(ch_name)
            
            # 如果有缺失通道，直接报错
            if missing_channels:
                available_vars = list(ds.data_vars)
                ds.close()
                raise KeyError(
                    f"Missing channels in {nc_file.name}: {missing_channels}\n"
                    f"Available variables: {available_vars}"
                )

            data = np.stack(channels, axis=0).astype(np.float32)
            ds.close()
            
            return data

        except Exception as e:
            logger.error(f"Error loading data at idx={idx}: {e}")
            raise

    def _downsample(self, data):
        """Downsample to target resolution"""
        if data is None:
            return None

        if data.shape[1] == self.resolution:
            return data

        try:
            import cv2
            downsampled = []
            for i in range(data.shape[0]):
                ch = cv2.resize(
                    data[i],
                    (self.resolution, self.resolution),
                    interpolation=cv2.INTER_LINEAR
                )
                downsampled.append(ch)
            return np.stack(downsampled, axis=0)
        except Exception as e:
            logger.error(f"Error downsampling: {e}")
            raise

    def _normalize(self, data):
        """Apply normalization"""
        if data is None:
            return None

        if self.normalization == "zscore":
            if self.channel_means is not None:
                data = (data - self.channel_means[:, None, None]) / (self.channel_stds[:, None, None] + 1e-6)
            else:
                # Per-sample z-score if stats not computed
                mean = data.mean(axis=(1, 2), keepdims=True)
                std = data.std(axis=(1, 2), keepdims=True)
                data = (data - mean) / (std + 1e-6)
        elif self.normalization == "minmax":
            data_min = data.min(axis=(1, 2), keepdims=True)
            data_max = data.max(axis=(1, 2), keepdims=True)
            data = (data - data_min) / (data_max - data_min + 1e-6)
        elif self.normalization == "log":
            # Signum-log transform (from SuryaBench paper)
            data = np.sign(data) * np.log1p(np.abs(data) * 1e-2)

        return data

    def _augment_data(self, data):
        """Apply data augmentation (spatial transforms)"""
        if not self.augment or data is None:
            return data
        
        # Random horizontal flip (50% chance) - use slicing to avoid negative strides
        if np.random.rand() > 0.5:
            data = data[:, :, ::-1].copy()
        
        # Random vertical flip (50% chance) - use slicing to avoid negative strides
        if np.random.rand() > 0.5:
            data = data[:, ::-1, :].copy()
        
        # Random 90-degree rotation (50% chance)
        if np.random.rand() > 0.5:
            k = np.random.randint(1, 4)  # 1, 2, or 3 times 90 degrees
            data = np.rot90(data, k, axes=(1, 2)).copy()
        
        return data

    def __len__(self):
        return len(self.labels_df)

    def __getitem__(self, idx):
        """Get a single sample"""

        if idx in self.cache:
            return self.cache[idx]

        # Load and process
        data = self._load_data(idx)

        if data is None:
            # 返回零张量（避免 crash）
            data = np.zeros((self.num_channels, self.resolution, self.resolution), dtype=np.float32)
        else:
            data = self._downsample(data)
            if data is None:
                data = np.zeros((self.num_channels, self.resolution, self.resolution), dtype=np.float32)
            else:
                # 先归一化再增强
                data = self._normalize(data)
                data = self._augment_data(data)

        # 确保数据连续，然后转 tensor
        data = np.ascontiguousarray(data)
        data_tensor = torch.from_numpy(data).float()

        # 读标签 - 支持多种列名
        row = self.labels_df.iloc[idx]
        label = None
        
        # 优先级顺序尝试不同的标签列
        for col in ['label', 'label_max', 'label_cum', 'flare_class', 'is_flare']:
            if col in row and pd.notna(row[col]):
                label = int(row[col])
                break
        
        if label is None:
            label = 0  # 默认为负样本
        
        # 确保标签是 0 或 1（二分类）
        if label > 1:
            label = 1
        
        label_tensor = torch.tensor(label, dtype=torch.long)

        sample = {
            "image": data_tensor,
            "label": label_tensor,
            "timestamp": str(row.get("timestamp", "")),
        }

        # 缓存
        if len(self.cache) < self.cache_size:
            self.cache[idx] = sample

        return sample

    def compute_normalization_stats(self, sample_fraction=0.1):
        """
        Compute per-channel normalization statistics.
        
        Should be called before training to compute zscore parameters.
        """
        if self.normalization != "zscore":
            return
        
        logger.info("Computing channel normalization statistics...")
        
        num_samples = max(1, int(len(self) * sample_fraction))
        indices = np.random.choice(len(self), size=num_samples, replace=False)
        
        all_data = []
        for idx in tqdm(indices, desc="Computing stats"):
            data = self._load_data(idx)
            if data is not None:
                data = self._downsample(data)
                if data is not None:
                    all_data.append(data)
        
        if all_data:
            all_data = np.concatenate(all_data, axis=0)
            self.channel_means = np.mean(all_data, axis=(1, 2)).astype(np.float32)
            self.channel_stds = np.std(all_data, axis=(1, 2)).astype(np.float32)
            
            logger.info("Channel means:")
            logger.info(self.channel_means)
            logger.info("Channel stds:")
            logger.info(self.channel_stds)
