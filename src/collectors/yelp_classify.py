"""Classify businesses by looking them up individually on Yelp.

For each unclassified business in the closed business dataset, search Yelp
by name + Santa Monica location. Yelp returns categories even for closed
businesses, giving us retail/non-retail classification.

This uses ~3,000 API calls (within the 5K/day free tier limit).
"""

import json
import time
from pathlib import Path

import requests
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from config.settings import RAW_DIR, YELP_API_KEY

OUTPUT_DIR = RAW_DIR / "yelp"

YELP_BASE_URL = "https://api.yelp.com/v3"


def _get_headers():
    if not YELP_API_KEY:
        raise ValueError("YELP_API_KEY not set")
    return {"Authorization": f"Bearer {YELP_API_KEY}"}


class YelpRateLimitError(Exception):
    pass


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=5, max=60),
    retry=retry_if_exception_type(YelpRateLimitError),
)
def _search_single(business_name: str, location: str = "Santa Monica, CA") -> dict | None:
    """Search Yelp for a single business by name.

    Returns the best match with categories, or None if no match found.
    """
    url = f"{YELP_BASE_URL}/businesses/search"
    params = {
        "term": business_name,
        "location": location,
        "limit": 1,
    }

    response = requests.get(url, headers=_get_headers(), params=params, timeout=15)

    if response.status_code == 429:
        raise YelpRateLimitError("Rate limited")
    if response.status_code != 200:
        return None

    data = response.json()
    businesses = data.get("businesses", [])

    if not businesses:
        return None

    biz = businesses[0]
    categories = biz.get("categories", [])

    return {
        "yelp_name": biz.get("name"),
        "yelp_id": biz.get("id"),
        "categories": [c.get("alias") for c in categories if isinstance(c, dict)],
        "category_titles": [c.get("title") for c in categories if isinstance(c, dict)],
        "is_closed": biz.get("is_closed", False),
        "rating": biz.get("rating"),
        "review_count": biz.get("review_count"),
        "price": biz.get("price"),
    }


def classify_businesses(businesses: list[dict], save_interval: int = 100) -> list[dict]:
    """Look up each business on Yelp to get category classification.

    Args:
        businesses: List of dicts with at least 'business_name' key
        save_interval: Save progress every N lookups

    Returns:
        List of dicts with original data + yelp classification
    """
    results = []
    total = len(businesses)
    found = 0
    not_found = 0

    logger.info(f"Classifying {total:,} businesses via Yelp API...")

    for i, biz in enumerate(businesses):
        name = biz.get("business_name", "").strip()
        if not name or len(name) < 3:
            results.append({**biz, "yelp_match": None})
            not_found += 1
            continue

        try:
            match = _search_single(name)
        except Exception as e:
            logger.warning(f"  Failed to look up '{name}': {e}")
            match = None

        results.append({**biz, "yelp_match": match})

        if match:
            found += 1
        else:
            not_found += 1

        # Progress logging
        if (i + 1) % 50 == 0:
            logger.info(f"  {i+1:,}/{total:,} — found: {found}, not found: {not_found}")

        # Save progress periodically
        if (i + 1) % save_interval == 0:
            _save_progress(results)

        # Rate limiting — ~3 requests/second to stay safe
        time.sleep(0.35)

    logger.info(f"Classification complete: {found:,} matched, {not_found:,} unmatched")
    return results


def _save_progress(results: list[dict]):
    """Save intermediate results."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "yelp_classifications_progress.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)


def collect():
    """Main entrypoint: classify all closed Santa Monica businesses via Yelp.

    Loads the closed business data, filters to those without NAICS,
    and looks each one up on Yelp to get categories.
    """
    # Load closed businesses
    closed_path = RAW_DIR / "la_closed_businesses" / "santa_monica_businesses.json"
    if not closed_path.exists():
        logger.error("No closed business data found. Run la_closed_businesses collector first.")
        return

    with open(closed_path) as f:
        closed = json.load(f)

    # Only look up businesses that don't already have NAICS
    unclassified = [
        r for r in closed
        if not r.get("primary_naics_description")
    ]
    logger.info(f"Total closed businesses: {len(closed):,}")
    logger.info(f"Already have NAICS: {len(closed) - len(unclassified):,}")
    logger.info(f"Need Yelp classification: {len(unclassified):,}")

    if not YELP_API_KEY:
        logger.error("YELP_API_KEY not set. Cannot classify.")
        return

    # Classify
    results = classify_businesses(unclassified)

    # Save final results
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "yelp_classifications.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Saved classifications to {output_path}")

    # Summary
    matched = [r for r in results if r.get("yelp_match")]
    logger.info(f"\nClassification summary:")
    logger.info(f"  Matched on Yelp: {len(matched):,}")

    # Count retail matches
    retail_kw = ["food", "restaurant", "shopping", "beauty", "fitness",
                 "nightlife", "coffee", "bakeries", "grocery"]
    retail_count = 0
    for r in matched:
        cats = r["yelp_match"].get("categories", [])
        if any(any(kw in c for kw in retail_kw) for c in cats):
            retail_count += 1
    logger.info(f"  Of which retail-relevant: {retail_count:,}")

    return results


if __name__ == "__main__":
    collect()
