"""Orchestrator: Run all data processing steps."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger

from src.processing import business_timeline, rent_timeseries, merge


def main():
    logger.info("=" * 60)
    logger.info("STARTING DATA PROCESSING PIPELINE")
    logger.info("=" * 60)

    # 1. Build business timelines from raw license + Yelp data
    logger.info("\n--- Building Business Timelines ---")
    try:
        biz_df = business_timeline.build_timeline()
        logger.info(f"Business timeline: {len(biz_df)} records")
    except Exception as e:
        logger.error(f"Business timeline processing failed: {e}")

    # 2. Build rent time series from Census + Zillow
    logger.info("\n--- Building Rent Time Series ---")
    try:
        rent_df = rent_timeseries.build_rent_timeseries()
        logger.info(f"Rent time series: {len(rent_df)} monthly records")
    except Exception as e:
        logger.error(f"Rent time series processing failed: {e}")

    # 3. Merge business + rent data
    logger.info("\n--- Merging Datasets ---")
    try:
        merge.merge_all()
    except Exception as e:
        logger.error(f"Merge failed: {e}")

    logger.info("\n" + "=" * 60)
    logger.info("DATA PROCESSING COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
