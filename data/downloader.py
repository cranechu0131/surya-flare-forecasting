"""
AWS S3 Downloader for SuryaBench
Real structure: /nasa-surya-bench/YYYY/MM/YYYYMMDD_HHMM.nc (12-minute cadence)
"""

import boto3
from botocore import UNSIGNED
from botocore.config import Config
from pathlib import Path
from tqdm import tqdm
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SuryaBenchDownloader:
    """Download SuryaBench data from AWS S3"""
    
    def __init__(self, bucket_name='nasa-surya-bench', local_dir='./data'):
        self.bucket_name = bucket_name
        self.local_dir = Path(local_dir)
        self.local_dir.mkdir(exist_ok=True, parents=True)
        
        self.s3_client = boto3.client(
            's3',
            config=Config(signature_version=UNSIGNED),
            region_name='us-west-2'
        )
        logger.info(f"✓ S3 client initialized for bucket: {bucket_name}")

    def download_file(self, s3_key):
        """Download a single file"""
        local_path = self.local_dir / s3_key
        local_path.parent.mkdir(parents=True, exist_ok=True)
        
        if local_path.exists():
            logger.debug(f"⊘ Skipping existing: {local_path.name}")
            return True

        try:
            response = self.s3_client.head_object(Bucket=self.bucket_name, Key=s3_key)
            size = response.get('ContentLength', 0)
            
            with tqdm(total=size, unit='B', unit_scale=True, 
                     desc=local_path.name, leave=False) as pbar:
                
                def callback(bytes_amount):
                    pbar.update(bytes_amount)
                
                self.s3_client.download_file(
                    Bucket=self.bucket_name,
                    Key=s3_key,
                    Filename=str(local_path),
                    Callback=callback
                )
            
            logger.info(f"✓ {local_path.name}")
            return True
            
        except Exception as e:
            logger.error(f"✗ Failed {s3_key}: {e}")
            return False

    def download_by_date_range(self, start_date_str, end_date_str, cadence_hours=12):
        """
        Download files for date range with cadence filtering
        
        注意：S3 上存储的是 12 分钟采样的原始数据
        cadence_hours 参数用来筛选：只下载符合采样间隔的文件
        
        Args:
            start_date_str: "YYYY-MM-DD"
            end_date_str: "YYYY-MM-DD"
            cadence_hours: 采样间隔，单位小时 (1, 3, 6, 12, 24)
        """
        start_date = datetime.strptime(start_date_str, '%Y-%m-%d')
        end_date = datetime.strptime(end_date_str, '%Y-%m-%d')
        
        logger.info(f"📅 Date range: {start_date_str} to {end_date_str}")
        logger.info(f"⏱️  Cadence: {cadence_hours}h (will filter from 12-min raw data)")
        
        # Generate timestamps with desired cadence
        current = start_date
        target_timestamps = []
        
        while current <= end_date:
            target_timestamps.append(current)
            current += timedelta(hours=cadence_hours)
        
        logger.info(f"📊 Target samples: {len(target_timestamps)}")
        
        # Get all available files from S3 for the date range
        logger.info("🔍 Listing available files from S3...")
        available_files = self._list_files_by_date_range(start_date, end_date)
        logger.info(f"📦 Total files available: {len(available_files)}")
        
        # Filter files by cadence
        files_to_download = self._filter_by_cadence(available_files, target_timestamps, cadence_hours)
        logger.info(f"📥 Files to download after cadence filter: {len(files_to_download)}")
        
        # Download
        success_count = 0
        for i, s3_key in enumerate(files_to_download, 1):
            logger.info(f"[{i}/{len(files_to_download)}] {s3_key.split('/')[-1]}")
            if self.download_file(s3_key):
                success_count += 1
        
        logger.info(f"\n✅ Complete! Downloaded {success_count}/{len(files_to_download)} files")
        return success_count

    def _list_files_by_date_range(self, start_date, end_date):
        """List all .nc files for date range"""
        files = []
        current = start_date
        
        while current <= end_date:
            year = current.strftime('%Y')
            month = current.strftime('%m')
            prefix = f"{year}/{month}/"
            
            try:
                paginator = self.s3_client.get_paginator('list_objects_v2')
                pages = paginator.paginate(
                    Bucket=self.bucket_name,
                    Prefix=prefix
                )
                
                for page in pages:
                    if 'Contents' in page:
                        for obj in page['Contents']:
                            key = obj['Key']
                            if key.endswith('.nc'):
                                # Parse timestamp from filename
                                filename = key.split('/')[-1]  # e.g., "20221031_1548.nc"
                                if len(filename) >= 13:  # YYYYMMDD_HHMM
                                    try:
                                        ts = datetime.strptime(filename[:13], '%Y%m%d_%H%M')
                                        # Only keep files in date range
                                        if start_date <= ts <= end_date:
                                            files.append((key, ts))
                                    except:
                                        pass
            except Exception as e:
                logger.warning(f"Error listing {prefix}: {e}")
            
            # Move to next month
            if current.month == 12:
                current = current.replace(year=current.year + 1, month=1)
            else:
                current = current.replace(month=current.month + 1)
        
        return files

    def _filter_by_cadence(self, available_files, target_timestamps, cadence_hours):
        """
        Filter available files to match cadence
        Match each target timestamp to nearest available file
        """
        cadence_minutes = cadence_hours * 60
        selected_keys = []
        
        for target_ts in target_timestamps:
            # Find closest file to this timestamp
            best_match = None
            best_diff = timedelta(hours=1)  # Accept within 1 hour
            
            for s3_key, file_ts in available_files:
                diff = abs((file_ts - target_ts).total_seconds())
                if diff < best_diff.total_seconds():
                    best_diff = timedelta(seconds=diff)
                    best_match = s3_key
            
            if best_match and best_match not in selected_keys:
                selected_keys.append(best_match)
        
        return selected_keys

    def download_single_year(self, year):
        """Download entire year (fallback)"""
        logger.info(f"⚠️  Downloading full year {year}")
        
        start_date = datetime(year, 1, 1)
        end_date = datetime(year, 12, 31)
        
        return self.download_by_date_range(
            start_date.strftime('%Y-%m-%d'),
            end_date.strftime('%Y-%m-%d'),
            cadence_hours=24  # Download daily samples to save space
        )
