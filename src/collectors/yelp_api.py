"""Collect business data from the Yelp Fusion API.

Supplements city license data with categories, ratings, price levels,
and the valuable `is_closed` flag for permanently closed businesses.

Only stores analysis-relevant fields — no raw API payloads.
"""

import json
import time
from pathlib import Path

import requests
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import RAW_DIR, YELP_API_KEY

OUTPUT_DIR = RAW_DIR / "yelp"

YELP_BASE_URL = "https://api.yelp.com/v3"
SEARCH_LIMIT = 50  # Max per Yelp API request
MAX_RESULTS_PER_QUERY = 1000  # Yelp hard limit

# Search parameters — focused on retail/street-level businesses in Santa Monica only
SEARCH_CONFIGS = [
    {
        "name": "montana_ave_retail",
        "params": {
            "location": "Montana Ave, Santa Monica, CA",
            "categories": "shopping,food,restaurants,nightlife,beautysvc,fitness",
            "limit": SEARCH_LIMIT,
            "sort_by": "best_match",
        },
    },
    {
        "name": "santa_monica_retail",
        "params": {
            "location": "Santa Monica, CA",
            "categories": "shopping,food,restaurants,nightlife,beautysvc,fitness",
            "limit": SEARCH_LIMIT,
            "sort_by": "best_match",
        },
    },
]

# Fields we actually need for analysis — everything else is dropped
REQUIRED_FIELDS = {"name", "is_closed"}
EXPECTED_RESPONSE_KEYS = {"businesses", "total"}


class YelpValidationError(ValueError):
    """Raised when Yelp API response doesn't match expected schema."""


def _get_headers():
    """Build authorization headers."""
    if not YELP_API_KEY:
        raise ValueError(
            "YELP_API_KEY not set. Get one at "
            "https://www.yelp.com/developers/v3/manage_app"
        )
    return {"Authorization": f"Bearer {YELP_API_KEY}"}


def _validate_search_response(data: dict) -> list[dict]:
    """Validate a Yelp search response and return the businesses list.

    Fails closed: raises on unexpected structure rather than silently
    returning partial/corrupt data.
    """
    if not isinstance(data, dict):
        raise YelpValidationError(f"Expected dict response, got {type(data).__name__}")

    missing_keys = EXPECTED_RESPONSE_KEYS - set(data.keys())
    if missing_keys:
        raise YelpValidationError(f"Response missing expected keys: {missing_keys}")

    businesses = data["businesses"]
    if not isinstance(businesses, list):
        raise YelpValidationError(f"'businesses' should be list, got {type(businesses).__name__}")

    # Validate each business has minimum required fields
    valid = []
    for i, biz in enumerate(businesses):
        if not isinstance(biz, dict):
            logger.warning(f"Skipping non-dict business at index {i}")
            continue
        missing = REQUIRED_FIELDS - set(biz.keys())
        if missing:
            logger.warning(f"Business at index {i} missing fields {missing}, skipping")
            continue
        valid.append(biz)

    if len(valid) < len(businesses):
        logger.warning(f"Dropped {len(businesses) - len(valid)}/{len(businesses)} invalid records")

    return valid


def _extract_fields(business: dict) -> dict:
    """Extract only analysis-relevant fields from a Yelp business record.

    No raw payloads — only the fields needed for matching and enrichment.
    """
    location = business.get("location") or {}
    coordinates = business.get("coordinates") or {}
    categories = business.get("categories") or []

    if not isinstance(categories, list):
        categories = []

    return {
        "yelp_id": business.get("id"),
        "name": business.get("name"),
        "address": location.get("address1"),
        "city": location.get("city"),
        "zip_code": location.get("zip_code"),
        "latitude": coordinates.get("latitude"),
        "longitude": coordinates.get("longitude"),
        "categories": [c.get("alias") for c in categories if isinstance(c, dict)],
        "category_titles": [c.get("title") for c in categories if isinstance(c, dict)],
        "rating": business.get("rating"),
        "review_count": business.get("review_count"),
        "price": business.get("price"),
        "is_closed": business.get("is_closed", False),
    }


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30))
def _search_businesses(params: dict, offset: int = 0) -> list[dict]:
    """Execute a single Yelp business search request.

    Returns validated list of business dicts (not raw response).
    """
    url = f"{YELP_BASE_URL}/businesses/search"
    params = {**params, "offset": offset}

    response = requests.get(url, headers=_get_headers(), params=params, timeout=30)
    response.raise_for_status()

    data = response.json()
    return _validate_search_response(data), data.get("total", 0)


def fetch_all_for_config(config: dict) -> list[dict]:
    """Fetch all businesses for a search configuration, paginating through results.

    Gracefully handles rate limits and errors — saves whatever was collected
    rather than losing everything on a mid-pagination failure.
    """
    name = config["name"]
    params = config["params"]
    all_businesses = []
    offset = 0

    logger.info(f"Searching Yelp for '{name}'...")

    while offset < MAX_RESULTS_PER_QUERY:
        try:
            businesses, total = _search_businesses(params, offset=offset)
        except Exception as e:
            logger.warning(f"  Yelp request failed at offset {offset}: {e}")
            logger.info(f"  Keeping {len(all_businesses)} businesses collected so far")
            break

        if not businesses:
            break

        all_businesses.extend(businesses)
        offset += len(businesses)
        logger.info(f"  Fetched {len(all_businesses)}/{min(total, MAX_RESULTS_PER_QUERY)} businesses")

        if offset >= total or offset >= MAX_RESULTS_PER_QUERY:
            break

        # Be generous with rate limiting to avoid 429s
        time.sleep(1.0)

    logger.info(f"  Total for '{name}': {len(all_businesses)} businesses")
    return all_businesses


def deduplicate_businesses(businesses: list[dict]) -> list[dict]:
    """Deduplicate businesses by Yelp ID."""
    seen = set()
    unique = []
    for biz in businesses:
        biz_id = biz.get("id")
        if biz_id and biz_id not in seen:
            seen.add(biz_id)
            unique.append(biz)

    logger.info(f"Deduplicated {len(businesses)} -> {len(unique)} unique businesses")
    return unique


def save_records(records: list, filename: str) -> Path:
    """Save records to JSON in the raw data directory."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / filename

    with open(output_path, "w") as f:
        json.dump(records, f, indent=2, default=str)

    logger.info(f"Saved {len(records)} records to {output_path}")
    return output_path


def collect():
    """Main collection entrypoint.

    Runs all search configurations, extracts only analysis-relevant fields,
    and saves the cleaned result. No raw API payloads are stored.
    """
    if not YELP_API_KEY:
        logger.error(
            "YELP_API_KEY not set. Skipping Yelp collection. "
            "Get a free key at https://www.yelp.com/developers/v3/manage_app"
        )
        return None

    all_raw = []

    for config in SEARCH_CONFIGS:
        businesses = fetch_all_for_config(config)
        all_raw.extend(businesses)

    # Deduplicate across all searches
    unique = deduplicate_businesses(all_raw)

    # Extract only the fields we need — no raw payloads stored
    cleaned = [_extract_fields(b) for b in unique]

    # Final validation: drop any records that failed extraction
    cleaned = [r for r in cleaned if r.get("name") and r.get("yelp_id")]

    save_records(cleaned, "all_businesses_cleaned.json")

    # Stats
    closed_count = sum(1 for b in cleaned if b["is_closed"])
    logger.info(f"Total unique businesses: {len(cleaned)}")
    logger.info(f"  Currently closed: {closed_count}")
    logger.info(f"  Currently open: {len(cleaned) - closed_count}")

    logger.info("Yelp collection complete!")
    return cleaned


if __name__ == "__main__":
    collect()
