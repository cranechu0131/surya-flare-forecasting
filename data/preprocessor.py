"""
Data preprocessing utilities
"""

import numpy as np
import pandas as pd
from pathlib import Path


class SolarDataPreprocessor:
    """Preprocess solar data"""

    @staticmethod
    def normalize_channel(data, method='zscore'):
        """
        Normalize a single channel

        Args:
            data (np.ndarray): Channel data
            method (str): 'zscore' or 'minmax'
        """
        if method == 'zscore':
            mean = data.mean()
            std = data.std()
            if std > 0:
                return (data - mean) / std
            return data

        elif method == 'minmax':
            data_min = data.min()
            data_max = data.max()
            if data_max > data_min:
                return (data - data_min) / (data_max - data_min)
            return data

        return data

    @staticmethod
    def downsample_image(image, target_size=1024):
        """Downsample image to target resolution"""
        try:
            import cv2
            return cv2.resize(
                image,
                (target_size, target_size),
                interpolation=cv2.INTER_LINEAR
            )
        except:
            # Fallback if cv2 not available
            from scipy import ndimage
            zoom_factor = target_size / image.shape[0]
            return ndimage.zoom(image, zoom_factor, order=1)

    @staticmethod
    def filter_bad_quality(data, threshold=0.95):
        """Filter out low-quality data"""
        valid_pixels = np.isfinite(data).sum() / data.size
        return valid_pixels > threshold

    @staticmethod
    def temporal_subsample(timestamps, cadence_hours=6):
        """Subsample timestamps by given cadence"""
        df = pd.DataFrame({'timestamp': timestamps})
        df['timestamp'] = pd.to_datetime(df['timestamp'])

        # Select every nth hour
        df['hour'] = df['timestamp'].dt.hour
        valid = df['hour'] % cadence_hours == 0

        return df[valid]['timestamp'].tolist()
