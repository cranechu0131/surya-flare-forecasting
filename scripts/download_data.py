#!/usr/bin/env python3
"""
Download SuryaBench data from AWS S3
Usage: python scripts/download_data.py --start-date 2012-01-01 --end-date 2012-06-30 --cadence 12
"""

import sys
from pathlib import Path
import argparse

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from data import SuryaBenchDownloader


def main(args):
    downloader = SuryaBenchDownloader(
        bucket_name=args.bucket,
        local_dir=args.output
    )

    if args.year:
        # Download single year
        downloader.download_single_year(args.year)
    else:
        # Download by date range
        downloader.download_by_date_range(
            args.start_date,
            args.end_date,
            args.cadence
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Download SuryaBench data')
    parser.add_argument('--year', type=int, default=None,
                        help='Year to download (e.g., 2020)')
    parser.add_argument('--start-date', type=str, default='2020-01-01',
                        help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str, default='2020-12-31',
                        help='End date (YYYY-MM-DD)')
    parser.add_argument('--cadence', type=int, default=12,
                        help='Time cadence in hours (1, 3, 6, 12, 24)')
    parser.add_argument('--bucket', type=str, default='nasa-surya-bench',
                        help='AWS S3 bucket name')
    parser.add_argument('--output', type=str, default='./data',
                        help='Output directory')
    args = parser.parse_args()

    main(args)
