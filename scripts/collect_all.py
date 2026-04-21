"""Orchestrator: Run all data collectors."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger

from src.collectors import city_licenses, census_rent, yelp_api, la_closed_businesses, bls_qcew


def main():
    logger.info("=" * 60)
    logger.info("STARTING DATA COLLECTION PIPELINE")
    logger.info("=" * 60)

    # 1. LA City closed businesses (primary survival data — no key required)
    logger.info("\n--- LA City Closed Businesses ---")
    try:
        la_closed_businesses.collect()
    except Exception as e:
        logger.error(f"LA City closed business collection failed: {e}")

    # 2. Santa Monica active business licenses (no key required)
    logger.info("\n--- Santa Monica Active Licenses ---")
    try:
        city_licenses.collect()
    except Exception as e:
        logger.error(f"City license collection failed: {e}")

    # 3. Census rent + income data
    logger.info("\n--- Census Bureau Rent & Income Data ---")
    try:
        census_rent.collect()
    except Exception as e:
        logger.error(f"Census collection failed: {e}")

    # 4. BLS QCEW employment/wages by industry (no key required)
    logger.info("\n--- BLS QCEW Industry Employment & Wages ---")
    try:
        bls_qcew.collect()
    except Exception as e:
        logger.error(f"BLS QCEW collection failed: {e}")

    # 5. Yelp (optional — needs API key)
    logger.info("\n--- Yelp Business Data ---")
    try:
        yelp_api.collect()
    except Exception as e:
        logger.error(f"Yelp collection failed: {e}")

    logger.info("\n" + "=" * 60)
    logger.info("DATA COLLECTION COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
