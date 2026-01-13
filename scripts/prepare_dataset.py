#!/usr/bin/env python3
"""
Prepare dataset for training: create labels CSV and split train/val/test

Usage:
    python scripts/prepare_dataset.py \
        --data-dir ./data \
        --flare-csv flare_catalog_2010-2024.csv \
        --output ./data/processed \
        --start-date 2012-01-01 \
        --end-date 2012-06-30 \
        --cadence 12
"""

import sys
from pathlib import Path
import argparse
import pandas as pd
from datetime import datetime, timedelta
import logging

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_filename_timestamp(filename):
    """
    Parse timestamp from SuryaBench filename
    Example: 20120101_0000.nc -> 2012-01-01 00:00:00
    """
    try:
        # Remove .nc extension
        name = filename.replace('.nc', '')
        # Parse YYYYMMDD_HHMM
        ts = datetime.strptime(name, '%Y%m%d_%H%M')
        return ts
    except:
        return None


def scan_data_files(data_dir):
    """Scan all downloaded .nc files and extract timestamps"""
    data_path = Path(data_dir)
    
    logger.info(f"📂 Scanning data directory: {data_path}")
    
    files_info = []
    for nc_file in data_path.rglob('*.nc'):
        ts = parse_filename_timestamp(nc_file.name)
        if ts:
            files_info.append({
                'filepath': str(nc_file),
                'filename': nc_file.name,
                'timestamp': ts
            })
    
    logger.info(f"✓ Found {len(files_info)} valid NetCDF files")
    
    return pd.DataFrame(files_info)


def load_flare_catalog(flare_csv_path):
    """Load flare catalog CSV"""
    logger.info(f"📋 Loading flare catalog: {flare_csv_path}")
    
    df = pd.read_csv(flare_csv_path)
    
    # Use correct column names from actual CSV
    # event_starttime, event_peaktime, event_endtime, fl_goescls
    
    df['timestamp'] = pd.to_datetime(df['event_starttime'])
    df['goes_class'] = df['fl_goescls']
    
    logger.info(f"✓ Loaded {len(df)} flare events")
    logger.info(f"  Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    
    return df




def create_labels(files_df, flare_df, forecast_hours=24, threshold_class='M1.0'):
    """
    Create labels for each timestamp
    
    Args:
        files_df: DataFrame with available data files
        flare_df: DataFrame with flare events
        forecast_hours: Forecast window (default 24h)
        threshold_class: Minimum flare class (default M1.0)
    
    Returns:
        DataFrame with labels
    """
    logger.info(f"🏷️  Creating labels (forecast window: {forecast_hours}h, threshold: {threshold_class})")
    
    labels = []
    
    for idx, row in files_df.iterrows():
        ts = row['timestamp']
        future_start = ts
        future_end = ts + timedelta(hours=forecast_hours)
        
        # Check if any flare >= threshold occurs in forecast window
        flares_in_window = flare_df[
            (flare_df['timestamp'] >= future_start) &
            (flare_df['timestamp'] < future_end)
        ]
        
        # Simple threshold: any M-class or X-class flare
        has_flare = False
        max_class = 'A0.0'
        
        if len(flares_in_window) > 0:
            # Check if any flare >= M1.0
            for _, flare in flares_in_window.iterrows():
                goes_class = flare.get('goes_class', 'C1.0')
                if goes_class.startswith('M') or goes_class.startswith('X'):
                    has_flare = True
                    max_class = goes_class
                    break
        
        labels.append({
            'timestamp': ts,
            'filepath': row['filepath'],
            'filename': row['filename'],
            'label': 1 if has_flare else 0,
            'max_class_in_window': max_class,
            'num_flares_in_window': len(flares_in_window)
        })
    
    labels_df = pd.DataFrame(labels)
    
    logger.info(f"✓ Created {len(labels_df)} samples")
    logger.info(f"  - Positive samples (flare): {labels_df['label'].sum()}")
    logger.info(f"  - Negative samples (no flare): {(labels_df['label'] == 0).sum()}")
    logger.info(f"  - Positive ratio: {labels_df['label'].mean():.2%}")
    
    return labels_df


def split_dataset(labels_df, train_end='2012-08-30', val_end='2012-09-31'):
    """
    Split dataset into train/val/test by date
    
    Args:
        labels_df: DataFrame with labels
        train_end: End date for training set
        val_end: End date for validation set
    """
    logger.info("📊 Splitting dataset by date...")
    
    train_end_dt = pd.to_datetime(train_end)
    val_end_dt = pd.to_datetime(val_end)
    
    train_df = labels_df[labels_df['timestamp'] <= train_end_dt]
    val_df = labels_df[(labels_df['timestamp'] > train_end_dt) & 
                       (labels_df['timestamp'] <= val_end_dt)]
    test_df = labels_df[labels_df['timestamp'] > val_end_dt]
    
    logger.info(f"  Train: {len(train_df)} samples (up to {train_end})")
    logger.info(f"  Val:   {len(val_df)} samples ({train_end} to {val_end})")
    logger.info(f"  Test:  {len(test_df)} samples (after {val_end})")
    
    return train_df, val_df, test_df


def main(args):
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # 1. Scan data files
    files_df = scan_data_files(args.data_dir)
    
    if len(files_df) == 0:
        logger.error("❌ No data files found! Please download data first.")
        return
    
    # 2. Load flare catalog
    flare_df = load_flare_catalog(args.flare_csv)
    
    # 3. Create labels
    labels_df = create_labels(
        files_df, 
        flare_df, 
        forecast_hours=args.forecast_hours,
        threshold_class=args.threshold
    )
    
    # 4. Split dataset
    train_df, val_df, test_df = split_dataset(
        labels_df,
        train_end=args.train_end,
        val_end=args.val_end
    )
    
    # 5. Save CSVs
    train_csv = output_dir / 'train.csv'
    val_csv = output_dir / 'val.csv'
    test_csv = output_dir / 'test.csv'
    
    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    test_df.to_csv(test_csv, index=False)
    
    logger.info(f"\n✅ Dataset preparation complete!")
    logger.info(f"  📁 Train CSV: {train_csv}")
    logger.info(f"  📁 Val CSV:   {val_csv}")
    logger.info(f"  📁 Test CSV:  {test_csv}")
    
    # Print statistics
    logger.info(f"\n📈 Dataset Statistics:")
    logger.info(f"  Train - Total: {len(train_df)}, Positive: {train_df['label'].sum()} ({train_df['label'].mean():.2%})")
    logger.info(f"  Val   - Total: {len(val_df)}, Positive: {val_df['label'].sum()} ({val_df['label'].mean():.2%})")
    logger.info(f"  Test  - Total: {len(test_df)}, Positive: {test_df['label'].sum()} ({test_df['label'].mean():.2%})")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare dataset for training')
    
    parser.add_argument('--data-dir', type=str, required=True,
                        help='Directory containing downloaded .nc files')
    parser.add_argument('--flare-csv', type=str, default='flare_catalog_2010-2024.csv',
                        help='Path to flare catalog CSV')
    parser.add_argument('--output', type=str, default='./data/processed',
                        help='Output directory for train/val/test CSVs')
    
    # Dataset split parameters
    parser.add_argument('--train-end', type=str, default='2012-08-31',
                        help='End date for training set (YYYY-MM-DD)')
    parser.add_argument('--val-end', type=str, default='2012-09-30',
                        help='End date for validation set (YYYY-MM-DD)')
    
    # Labeling parameters
    parser.add_argument('--forecast-hours', type=int, default=24,
                        help='Forecast window in hours (default: 24)')
    parser.add_argument('--threshold', type=str, default='M1.0',
                        help='Minimum flare class threshold (default: M1.0)')
    
    args = parser.parse_args()
    
    main(args)
