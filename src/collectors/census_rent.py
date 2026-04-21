"""Collect rent and income data from the Census Bureau American Community Survey.

Pulls median gross rent AND median household income / earnings for Santa Monica
from ACS 1-year and 5-year estimates, 2015+. The income data captures the
economic impact of tech companies leaving Santa Monica.
"""

import json
from pathlib import Path

import requests
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import (
    CENSUS_API_KEY,
    RAW_DIR,
    SANTA_MONICA_FIPS_STATE,
    SANTA_MONICA_FIPS_PLACE,
    ANALYSIS_START_YEAR,
    ANALYSIS_END_YEAR,
    INCOME_TABLES,
)

OUTPUT_DIR = RAW_DIR / "census_rent"

# Rent tables
RENT_TABLES = {
    "B25064_001E": "Median Gross Rent",
    "B25058_001E": "Median Contract Rent",
    "B25071_001E": "Median Gross Rent as Percentage of Household Income",
}

# Combined: rent + income in one request to minimize API calls
ALL_TABLES = {**RENT_TABLES, **INCOME_TABLES}

# Only pull years within our analysis window (2015+)
ACS_1YR_YEARS = list(range(ANALYSIS_START_YEAR, ANALYSIS_END_YEAR))
ACS_5YR_YEARS = list(range(ANALYSIS_START_YEAR, ANALYSIS_END_YEAR))

BASE_URL = "https://api.census.gov/data"


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30))
def _fetch_acs(year: int, tables: dict, dataset: str = "acs/acs1") -> dict | None:
    """Fetch ACS data for Santa Monica for a given year.

    Args:
        year: The survey year
        tables: Dict of table_code -> description to fetch
        dataset: 'acs/acs1' for 1-year estimates, 'acs/acs5' for 5-year

    Returns:
        Dict with variables or None if not available
    """
    variables = ",".join(tables.keys()) + ",NAME"
    url = f"{BASE_URL}/{year}/{dataset}"
    params = {
        "get": variables,
        "for": f"place:{SANTA_MONICA_FIPS_PLACE}",
        "in": f"state:{SANTA_MONICA_FIPS_STATE}",
    }
    if CENSUS_API_KEY:
        params["key"] = CENSUS_API_KEY

    try:
        response = requests.get(url, params=params, timeout=30)
        if response.status_code == 404:
            logger.debug(f"No {dataset} data available for {year}")
            return None
        if response.status_code == 204:
            logger.debug(f"No content for {dataset} {year}")
            return None
        response.raise_for_status()

        data = response.json()

        # Validate: Census API returns list-of-lists, first row = headers
        if not isinstance(data, list) or len(data) < 2:
            return None
        headers = data[0]
        values = data[1]
        if not isinstance(headers, list) or not isinstance(values, list):
            logger.warning(f"Unexpected Census response structure for {dataset} {year}")
            return None
        if len(headers) != len(values):
            logger.warning(f"Header/value length mismatch for {dataset} {year}")
            return None

        record = dict(zip(headers, values))
        record["year"] = year
        record["dataset"] = dataset

        return record

    except requests.exceptions.HTTPError as e:
        if e.response.status_code in (400, 404):
            logger.debug(f"Data not available for {dataset} {year}: {e}")
            return None
        raise


def fetch_timeseries(dataset: str = "acs/acs1") -> list[dict]:
    """Fetch ACS rent + income data for all years in the analysis window."""
    years = ACS_1YR_YEARS if "acs1" in dataset else ACS_5YR_YEARS
    records = []

    for year in years:
        logger.info(f"Fetching {dataset} data for {year}...")
        record = _fetch_acs(year, ALL_TABLES, dataset)
        if record:
            records.append(record)
            rent = record.get("B25064_001E", "N/A")
            income = record.get("B19013_001E", "N/A")
            earnings = record.get("B08121_001E", "N/A")
            logger.info(f"  {year}: Rent=${rent}, HH Income=${income}, Earnings=${earnings}")
        else:
            logger.debug(f"  {year}: No data available")

    logger.info(f"Fetched {len(records)} years of {dataset} data")
    return records


def save_records(records: list[dict], filename: str) -> Path:
    """Save records to JSON in the raw data directory."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / filename

    with open(output_path, "w") as f:
        json.dump(records, f, indent=2, default=str)

    logger.info(f"Saved {len(records)} records to {output_path}")
    return output_path


def collect():
    """Main collection entrypoint.

    Fetches both 1-year and 5-year ACS estimates for rent and income
    in Santa Monica, 2015-present.
    """
    if not CENSUS_API_KEY:
        logger.warning(
            "No CENSUS_API_KEY set. Requests will be rate-limited. "
            "Get a free key at https://api.census.gov/data/key_signup.html"
        )

    # Fetch 1-year estimates (more current, less stable)
    logger.info("Fetching ACS 1-year estimates (rent + income)...")
    acs_1yr = fetch_timeseries("acs/acs1")
    save_records(acs_1yr, "acs_1yr_rent.json")

    # Fetch 5-year estimates (more stable, slight lag)
    logger.info("Fetching ACS 5-year estimates (rent + income)...")
    acs_5yr = fetch_timeseries("acs/acs5")
    save_records(acs_5yr, "acs_5yr_rent.json")

    logger.info("Census collection complete!")
    return {"acs_1yr": acs_1yr, "acs_5yr": acs_5yr}


if __name__ == "__main__":
    collect()
