"""Collect closed/historical business data from LA City Open Data (Socrata).

Dataset: All Businesses Filed and Closed Since January 2013
Endpoint: data.lacity.org, dataset ID tkh9-tssh

This is the critical dataset for survival analysis — it has location_start_date
and location_end_date for businesses, filtered to city='SANTA MONICA'.
"""

import json
from pathlib import Path

import requests
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import RAW_DIR, ANALYSIS_START_YEAR

OUTPUT_DIR = RAW_DIR / "la_closed_businesses"

SOCRATA_BASE = "https://data.lacity.org/resource/tkh9-tssh.json"
PAGE_SIZE = 5000  # Socrata allows up to 50,000 with $limit


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30))
def _fetch_page(offset: int = 0, limit: int = PAGE_SIZE) -> list[dict]:
    """Fetch a page of Santa Monica business records."""
    params = {
        "$where": "city = 'SANTA MONICA'",
        "$limit": limit,
        "$offset": offset,
        "$order": "location_start_date DESC",
    }

    response = requests.get(SOCRATA_BASE, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()
    if not isinstance(data, list):
        raise ValueError(f"Expected list from Socrata, got {type(data).__name__}")

    return data


def fetch_all_santa_monica() -> list[dict]:
    """Fetch all Santa Monica business records, paginating through results."""
    all_records = []
    offset = 0

    logger.info("Fetching Santa Monica businesses from LA City data...")

    while True:
        batch = _fetch_page(offset=offset)
        if not batch:
            break

        all_records.extend(batch)
        offset += len(batch)
        logger.info(f"  Fetched {len(all_records):,} records...")

        if len(batch) < PAGE_SIZE:
            break

    logger.info(f"Total Santa Monica records: {len(all_records):,}")
    return all_records


def save_records(records: list[dict], filename: str) -> Path:
    """Save records to JSON."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / filename

    with open(output_path, "w") as f:
        json.dump(records, f, indent=2, default=str)

    logger.info(f"Saved {len(records):,} records to {output_path}")
    return output_path


def collect():
    """Main collection entrypoint.

    Pulls all Santa Monica business records from LA City open data.
    These have location_start_date and location_end_date — exactly
    what survival analysis needs.
    """
    records = fetch_all_santa_monica()

    if not records:
        logger.error("No records fetched")
        return []

    save_records(records, "santa_monica_businesses.json")

    # Stats
    has_end_date = sum(1 for r in records if r.get("location_end_date"))
    has_start_date = sum(1 for r in records if r.get("location_start_date"))
    has_naics = sum(1 for r in records if r.get("primary_naics_description"))

    logger.info(f"Records with start date: {has_start_date:,}")
    logger.info(f"Records with end date (closed): {has_end_date:,}")
    logger.info(f"Records with NAICS description: {has_naics:,}")

    # Check for Montana Ave
    montana = [r for r in records if "montana" in (r.get("street_address") or "").lower()]
    logger.info(f"Montana Ave records: {len(montana)}")

    return records


if __name__ == "__main__":
    collect()
