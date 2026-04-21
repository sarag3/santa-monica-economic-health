"""Collect business license data from Santa Monica Open Data portal.

The portal is at data.santamonica.gov (CKAN). The active business licenses
dataset has ~14,800 records covering all businesses with a license in Santa Monica.
"""

import json
from collections import Counter
from pathlib import Path

import requests
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import (
    RAW_DIR,
    MONTANA_AVE_KEYWORDS,
    RETAIL_CATEGORIES_KEYWORDS,
)

OUTPUT_DIR = RAW_DIR / "city_licenses"

CKAN_BASE = "https://data.santamonica.gov"
RESOURCE_ID = "484fe63d-a388-43fa-9714-8601254afcf0"
PAGE_SIZE = 5000  # CKAN datastore_search max is typically 32000


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30))
def _fetch_page(offset: int = 0, limit: int = PAGE_SIZE) -> dict:
    """Fetch a page of records from the CKAN datastore API."""
    url = f"{CKAN_BASE}/api/3/action/datastore_search"
    params = {
        "resource_id": RESOURCE_ID,
        "limit": limit,
        "offset": offset,
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()
    if not data.get("success"):
        raise ValueError(f"CKAN API returned success=false: {data.get('error')}")

    result = data["result"]
    if not isinstance(result.get("records"), list):
        raise ValueError("CKAN response missing 'records' list")

    return result


def fetch_all_records() -> list[dict]:
    """Fetch all records from the CKAN datastore, paginating automatically."""
    # Get total count first
    first_page = _fetch_page(offset=0, limit=1)
    total = first_page["total"]
    logger.info(f"Dataset has {total:,} total records")

    all_records = []
    offset = 0

    while offset < total:
        result = _fetch_page(offset=offset)
        records = result["records"]

        if not records:
            break

        all_records.extend(records)
        offset += len(records)
        logger.info(f"  Fetched {len(all_records):,}/{total:,} records")

    logger.info(f"Fetched {len(all_records):,} total records")
    return all_records


def filter_retail(records: list[dict]) -> list[dict]:
    """Filter to retail-relevant businesses based on business_type field."""
    if not records:
        return records

    filtered = []
    for record in records:
        biz_type = (record.get("business_type") or "").lower()
        if any(kw in biz_type for kw in RETAIL_CATEGORIES_KEYWORDS):
            filtered.append(record)

    logger.info(f"Retail filter: {len(filtered):,} retail businesses (from {len(records):,} total)")
    return filtered


def flag_montana_ave(records: list[dict]) -> list[dict]:
    """Add Montana Ave flag to records."""
    for record in records:
        address = (record.get("address") or "").lower()
        record["is_montana_ave"] = any(kw in address for kw in MONTANA_AVE_KEYWORDS)

    montana_count = sum(1 for r in records if r["is_montana_ave"])
    logger.info(f"Montana Ave businesses: {montana_count:,}")
    return records


def save_records(records, filename: str):
    """Save records to JSON file."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / filename

    with open(output_path, "w") as f:
        json.dump(records, f, indent=2, default=str)

    count = len(records) if isinstance(records, list) else "N/A"
    logger.info(f"Saved {count} records to {output_path}")
    return output_path


def collect():
    """Main collection entrypoint.

    Fetches all ~14,800 business licenses from the Santa Monica open data portal,
    filters to retail-relevant businesses, and flags Montana Ave.
    """
    logger.info("Fetching from Santa Monica Open Data (data.santamonica.gov)...")

    try:
        all_records = fetch_all_records()
    except Exception as e:
        logger.error(f"Failed to fetch from CKAN portal: {e}")
        return []

    save_records(all_records, "all_business_licenses.json")

    # Log business type distribution
    types = Counter(r.get("business_type", "unknown") for r in all_records)
    logger.info(f"Business types ({len(types)} unique). Top 15:")
    for btype, count in types.most_common(15):
        logger.info(f"  {count:5d} {btype}")

    # Log status distribution
    statuses = Counter(r.get("business_status", "unknown") for r in all_records)
    logger.info(f"Business statuses:")
    for status, count in statuses.most_common():
        logger.info(f"  {count:5d} {status}")

    # Filter to retail
    retail = filter_retail(all_records)
    if retail:
        retail = flag_montana_ave(retail)
        save_records(retail, "retail_business_licenses.json")

        # Montana Ave subset
        montana = [r for r in retail if r.get("is_montana_ave")]
        if montana:
            save_records(montana, "montana_ave_licenses.json")

    return retail


if __name__ == "__main__":
    collect()
