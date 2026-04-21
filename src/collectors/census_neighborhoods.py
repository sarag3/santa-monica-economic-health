"""Collect income data for Santa Monica and surrounding neighborhoods.

If the "Census measures residents not workers" hypothesis is correct, then
neighborhoods where SM tech workers actually lived should show income dips
after the 2022-2024 tech layoffs, even if SM's own resident income held steady.

Uses two Census geographies:
- Place (city): SM, Culver City, West Hollywood, Beverly Hills
- ZCTA (zip code): Venice 90291, Mar Vista 90066, Playa Vista 90094,
  Palms/West LA 90034, Brentwood 90049, Ocean Park/SM 90405

ACS 5-year estimates used for ZCTAs (1-year not available for small geographies).
ACS 1-year estimates used for incorporated cities (larger populations).
"""

import json
from pathlib import Path

import requests
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import (
    CENSUS_API_KEY,
    RAW_DIR,
    ANALYSIS_START_YEAR,
    ANALYSIS_END_YEAR,
    INCOME_TABLES,
)

OUTPUT_DIR = RAW_DIR / "census_neighborhoods"

# Tables: income + employment (same as main collector)
TABLES = {
    "B19013_001E": "Median Household Income",
    "B08121_001E": "Median Earnings for Workers",
    "B23025_003E": "Employed",
    "B23025_005E": "Unemployed",
}

# Incorporated cities — can use ACS 1-year estimates (pop > 65K)
# Smaller cities (West Hollywood ~35K) need 5-year
PLACES = {
    "70000": "Santa Monica",
    "17568": "Culver City",
    "84410": "West Hollywood",
    "06308": "Beverly Hills",
    "44000": "Los Angeles (citywide)",
}

# ZCTAs (zip codes) — must use ACS 5-year (too small for 1-year)
# These are the neighborhoods where SM tech workers likely lived
ZCTAS = {
    "90401": "Santa Monica (Downtown/Promenade)",
    "90403": "Santa Monica (North of Montana)",
    "90405": "Santa Monica (Ocean Park/Sunset Park)",
    "90291": "Venice",
    "90066": "Mar Vista",
    "90094": "Playa Vista (Silicon Beach)",
    "90034": "Palms / West LA",
    "90049": "Brentwood",
    "90024": "Westwood / UCLA",
    "90025": "West LA",
    "90232": "Culver City (zip)",
    "90046": "West Hollywood / Hollywood Hills",
}

BASE_URL = "https://api.census.gov/data"
STATE_FIPS = "06"  # California


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30))
def _fetch_place(year: int, place_fips: str, dataset: str = "acs/acs1") -> dict | None:
    """Fetch ACS data for an incorporated city (place)."""
    variables = ",".join(TABLES.keys()) + ",NAME"
    url = f"{BASE_URL}/{year}/{dataset}"
    params = {
        "get": variables,
        "for": f"place:{place_fips}",
        "in": f"state:{STATE_FIPS}",
    }
    if CENSUS_API_KEY:
        params["key"] = CENSUS_API_KEY

    try:
        response = requests.get(url, params=params, timeout=30)
        if response.status_code in (404, 204, 400):
            return None
        response.raise_for_status()

        data = response.json()
        if not isinstance(data, list) or len(data) < 2:
            return None

        headers, values = data[0], data[1]
        if len(headers) != len(values):
            return None

        record = dict(zip(headers, values))
        record["year"] = year
        record["dataset"] = dataset
        return record

    except requests.exceptions.HTTPError:
        return None


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30))
def _fetch_zcta(year: int, zcta: str, dataset: str = "acs/acs5") -> dict | None:
    """Fetch ACS data for a ZCTA (zip code tabulation area)."""
    variables = ",".join(TABLES.keys()) + ",NAME"
    url = f"{BASE_URL}/{year}/{dataset}"

    # ZCTA query format differs from place
    params = {
        "get": variables,
        "for": f"zip code tabulation area:{zcta}",
    }
    if CENSUS_API_KEY:
        params["key"] = CENSUS_API_KEY

    try:
        response = requests.get(url, params=params, timeout=30)
        if response.status_code in (404, 204, 400):
            return None
        response.raise_for_status()

        data = response.json()
        if not isinstance(data, list) or len(data) < 2:
            return None

        headers, values = data[0], data[1]
        if len(headers) != len(values):
            return None

        record = dict(zip(headers, values))
        record["year"] = year
        record["dataset"] = dataset
        return record

    except requests.exceptions.HTTPError:
        return None


def collect_places() -> list[dict]:
    """Fetch income data for all comparison cities."""
    records = []
    years = list(range(ANALYSIS_START_YEAR, ANALYSIS_END_YEAR))

    for place_fips, place_name in PLACES.items():
        logger.info(f"Fetching data for {place_name}...")
        for year in years:
            # Try 1-year first (more current), fall back to 5-year
            record = _fetch_place(year, place_fips, "acs/acs1")
            if record is None:
                record = _fetch_place(year, place_fips, "acs/acs5")

            if record:
                record["place_name"] = place_name
                record["place_fips"] = place_fips
                records.append(record)
                income = record.get("B19013_001E", "N/A")
                logger.debug(f"  {year}: {place_name} HH Income=${income}")

        count = sum(1 for r in records if r.get("place_fips") == place_fips)
        logger.info(f"  {place_name}: {count} years collected")

    return records


def collect_zctas() -> list[dict]:
    """Fetch income data for comparison zip codes (5-year estimates only)."""
    records = []
    years = list(range(ANALYSIS_START_YEAR, ANALYSIS_END_YEAR))

    for zcta, neighborhood in ZCTAS.items():
        logger.info(f"Fetching data for {neighborhood} ({zcta})...")
        for year in years:
            record = _fetch_zcta(year, zcta, "acs/acs5")

            if record:
                record["zcta"] = zcta
                record["neighborhood"] = neighborhood
                records.append(record)

        count = sum(1 for r in records if r.get("zcta") == zcta)
        logger.info(f"  {neighborhood}: {count} years collected")

    return records


def collect():
    """Main collection entrypoint."""
    if not CENSUS_API_KEY:
        logger.warning(
            "No CENSUS_API_KEY set. Requests will be rate-limited. "
            "Get a free key at https://api.census.gov/data/key_signup.html"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Collect city-level data
    logger.info("=" * 50)
    logger.info("Collecting city-level income data...")
    logger.info("=" * 50)
    place_records = collect_places()

    place_path = OUTPUT_DIR / "neighborhood_places.json"
    with open(place_path, "w") as f:
        json.dump(place_records, f, indent=2, default=str)
    logger.info(f"Saved {len(place_records)} place records to {place_path}")

    # Collect ZCTA-level data
    logger.info("\n" + "=" * 50)
    logger.info("Collecting zip-code-level income data...")
    logger.info("=" * 50)
    zcta_records = collect_zctas()

    zcta_path = OUTPUT_DIR / "neighborhood_zctas.json"
    with open(zcta_path, "w") as f:
        json.dump(zcta_records, f, indent=2, default=str)
    logger.info(f"Saved {len(zcta_records)} ZCTA records to {zcta_path}")

    logger.info(f"\nNeighborhood collection complete: "
                f"{len(place_records)} place + {len(zcta_records)} ZCTA records")


if __name__ == "__main__":
    collect()
