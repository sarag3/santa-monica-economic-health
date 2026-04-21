"""OpenCorporates collector for CA-jurisdiction business entity data.

Two modes:
  1. "enrich"  — look up known chains in chain_openings.csv and attach CA SoS
                 formation dates (~60 requests, done in one day on free tier).
  2. "bulk"    — fetch EVERY CA entity registered with a Santa Monica address.
                 Expected ~7-15K entities = 70-150 API calls. At free-tier 50/day,
                 plan for 2-3 days. Supports resume via cached state.

Known gaps (neither mode captures):
  - Sole proprietors & DBAs (don't file with CA SoS — register only with SM)
  - Entities registered in other states/jurisdictions but operating in SM
  - Address filter is fuzzy (matches "Santa Monica" anywhere in registered address)

Rate limits (free tier):
  - 200 requests per month, 50 per day
  - Free "open-data project" tier: unlimited if project is open-licensed with
    attribution. Register at https://opencorporates.com/api_accounts

Usage:
  python3 -m src.collectors.opencorporates enrich              # enrich chains
  python3 -m src.collectors.opencorporates bulk                # full SM pull
  python3 -m src.collectors.opencorporates bulk 10             # first 10 pages only

API docs: https://api.opencorporates.com/documentation/API-Reference
"""

import json
import os
import time
from pathlib import Path

import pandas as pd
import requests
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import RAW_DIR, PROCESSED_DIR, MANUAL_DIR

OUTPUT_DIR = RAW_DIR / "opencorporates"
BASE_URL = "https://api.opencorporates.com/v0.4"
JURISDICTION = "us_ca"  # California

# Be conservative: 1 request per second. Free tier allows 50/day = plenty of headroom.
REQUEST_DELAY_SECONDS = 1.2


def _api_token() -> str | None:
    """Read OpenCorporates API token from env."""
    return os.getenv("OPENCORPORATES_API_TOKEN")


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=4, max=30))
def _get(path: str, params: dict | None = None) -> dict:
    """Single API call with retries."""
    params = dict(params or {})
    token = _api_token()
    if token:
        params["api_token"] = token

    url = f"{BASE_URL}{path}"
    response = requests.get(url, params=params, timeout=30)

    # 401/403/429 indicate auth or rate-limit issues
    if response.status_code == 401:
        raise RuntimeError("OpenCorporates API: 401 Unauthorized — invalid/missing API token")
    if response.status_code == 429:
        retry_after = int(response.headers.get("Retry-After", "60"))
        logger.warning(f"Rate limited — waiting {retry_after}s before retry")
        time.sleep(retry_after)
        response.raise_for_status()

    response.raise_for_status()
    time.sleep(REQUEST_DELAY_SECONDS)
    return response.json()


def search_company(name: str, jurisdiction: str = JURISDICTION,
                   address_hint: str | None = None) -> list[dict]:
    """Search for companies by name, restricted to California.

    Returns list of matching company summaries.
    """
    params = {
        "q": name,
        "jurisdiction_code": jurisdiction,
        "per_page": 30,
    }
    if address_hint:
        params["registered_address"] = address_hint

    try:
        result = _get("/companies/search", params)
    except Exception as e:
        logger.warning(f"Search failed for '{name}': {e}")
        return []

    companies = result.get("results", {}).get("companies", [])
    return [c.get("company", {}) for c in companies]


def fetch_company_details(company_number: str,
                          jurisdiction: str = JURISDICTION) -> dict | None:
    """Fetch full details for a specific company (gives formation date, status, addresses)."""
    try:
        result = _get(f"/companies/{jurisdiction}/{company_number}")
    except Exception as e:
        logger.warning(f"Fetch failed for {jurisdiction}/{company_number}: {e}")
        return None

    return result.get("results", {}).get("company")


def _santa_monica_match(company: dict) -> bool:
    """Check if a company's registered address looks like Santa Monica."""
    addr = (company.get("registered_address_in_full") or "").upper()
    return "SANTA MONICA" in addr or ", SM " in addr or "90401" in addr or \
           "90402" in addr or "90403" in addr or "90404" in addr or "90405" in addr


def enrich_chain_openings() -> pd.DataFrame:
    """Look up each chain in chain_openings.csv against OpenCorporates.

    Finds the CA entity registered at a Santa Monica address matching the chain,
    and pulls its formation date. This gives us date-verified chain arrivals.
    """
    chains_path = MANUAL_DIR / "chain_openings.csv"
    if not chains_path.exists():
        logger.error(f"{chains_path} not found")
        return pd.DataFrame()

    chains = pd.read_csv(chains_path)
    logger.info(f"Enriching {len(chains)} chain openings via OpenCorporates...")
    logger.info(f"Free tier allows 50 req/day, 200 req/month — this will use ~{len(chains)} requests")

    if not _api_token():
        logger.warning("No OPENCORPORATES_API_TOKEN set — requests will be unauthenticated "
                       "and rate-limited aggressively. Sign up at https://opencorporates.com/api_accounts")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = OUTPUT_DIR / "chain_entity_cache.json"
    cache = {}
    if cache_path.exists():
        with open(cache_path) as f:
            cache = json.load(f)
        logger.info(f"Loaded {len(cache)} cached lookups")

    enriched = []
    for _, row in chains.iterrows():
        name = row["chain_name"]

        if name in cache:
            enriched.append({**row.to_dict(), **cache[name]})
            continue

        # Search CA for this chain name, filter for SM addresses
        matches = search_company(name, address_hint="santa monica")
        sm_matches = [c for c in matches if _santa_monica_match(c)]

        result = {
            "oc_search_matches_total": len(matches),
            "oc_sm_matches": len(sm_matches),
            "oc_company_number": None,
            "oc_company_name": None,
            "oc_incorporation_date": None,
            "oc_dissolution_date": None,
            "oc_company_type": None,
            "oc_registered_address": None,
            "oc_current_status": None,
        }

        if sm_matches:
            # Take the earliest incorporation (most likely the SM location)
            sorted_matches = sorted(
                sm_matches,
                key=lambda c: c.get("incorporation_date") or "9999",
            )
            best = sorted_matches[0]
            result.update({
                "oc_company_number": best.get("company_number"),
                "oc_company_name": best.get("name"),
                "oc_incorporation_date": best.get("incorporation_date"),
                "oc_dissolution_date": best.get("dissolution_date"),
                "oc_company_type": best.get("company_type"),
                "oc_registered_address": best.get("registered_address_in_full"),
                "oc_current_status": best.get("current_status"),
            })
            logger.info(f"  Matched: {name} → {best.get('name')} ({best.get('incorporation_date')})")
        else:
            logger.debug(f"  No SM match for: {name}")

        cache[name] = result
        enriched.append({**row.to_dict(), **result})

        # Persist cache after every lookup (in case of rate-limit interruption)
        with open(cache_path, "w") as f:
            json.dump(cache, f, indent=2, default=str)

    df = pd.DataFrame(enriched)
    out_path = PROCESSED_DIR / "chain_openings_enriched.parquet"
    df.to_parquet(out_path, index=False)
    logger.info(f"Saved enriched chain openings to {out_path}")

    matched = df["oc_incorporation_date"].notna().sum()
    logger.info(f"  Matched {matched}/{len(df)} chains to CA SoS filings")
    return df


def fetch_all_sm_entities(max_pages: int | None = None,
                           per_page: int = 100,
                           resume: bool = True) -> pd.DataFrame:
    """Bulk-fetch all CA SoS entities with a Santa Monica registered address.

    Uses pagination with caching so the job is resumable across runs
    (important given rate limits: 50 requests/day on free tier).

    Args:
        max_pages: stop after N pages (None = fetch all). Useful for dry-runs.
        per_page: results per API call (up to 100).
        resume: if True, pick up where a previous run left off.

    Returns:
        DataFrame with one row per entity, including incorporation_date.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = OUTPUT_DIR / "sm_entities_cache.json"
    state_path = OUTPUT_DIR / "sm_entities_state.json"

    # Resume state
    cached_entities: dict[str, dict] = {}
    start_page = 1
    total_pages = None
    if resume and cache_path.exists():
        with open(cache_path) as f:
            cached_entities = json.load(f)
        logger.info(f"Resumed with {len(cached_entities)} cached entities")
    if resume and state_path.exists():
        with open(state_path) as f:
            state = json.load(f)
        start_page = state.get("next_page", 1)
        total_pages = state.get("total_pages")
        logger.info(f"Resume from page {start_page} (total {total_pages} pages known)")

    if not _api_token():
        logger.warning("No OPENCORPORATES_API_TOKEN set — rate limits will be tight")

    page = start_page
    pages_fetched = 0

    while True:
        logger.info(f"Fetching page {page}...")
        try:
            result = _get("/companies/search", {
                "registered_address": "santa monica",
                "jurisdiction_code": JURISDICTION,
                "per_page": per_page,
                "page": page,
            })
        except Exception as e:
            logger.error(f"Page {page} failed: {e}")
            # Persist state so we can resume
            with open(state_path, "w") as f:
                json.dump({"next_page": page, "total_pages": total_pages}, f)
            raise

        results = result.get("results", {})
        total_count = results.get("total_count", 0)
        total_pages = results.get("total_pages", 0)
        companies = results.get("companies", [])

        if page == 1:
            logger.info(f"Total SM entities in CA SoS: {total_count:,} across {total_pages} pages")

        # Unwrap and store
        new_count = 0
        for item in companies:
            c = item.get("company", {})
            key = f"{c.get('jurisdiction_code')}/{c.get('company_number')}"
            if key and key not in cached_entities:
                cached_entities[key] = c
                new_count += 1

        # Persist after every page
        with open(cache_path, "w") as f:
            json.dump(cached_entities, f, default=str)
        with open(state_path, "w") as f:
            json.dump({"next_page": page + 1, "total_pages": total_pages}, f)

        logger.info(f"  Page {page}: +{new_count} new entities (total: {len(cached_entities):,})")

        pages_fetched += 1
        if page >= total_pages:
            logger.info("Reached last page")
            break
        if max_pages and pages_fetched >= max_pages:
            logger.info(f"Stopped at max_pages={max_pages} (will resume next run)")
            break

        page += 1

    # Build final dataframe
    df = pd.DataFrame(list(cached_entities.values()))
    out_path = PROCESSED_DIR / "sm_entities_all.parquet"
    df.to_parquet(out_path, index=False)
    logger.info(f"Saved {len(df):,} SM entities to {out_path}")

    # Quick stats
    if "incorporation_date" in df.columns:
        df["incorporation_year"] = pd.to_datetime(
            df["incorporation_date"], errors="coerce"
        ).dt.year
        yearly = df["incorporation_year"].value_counts().sort_index()
        logger.info("Entities by incorporation year (top 15 recent):")
        for yr, n in yearly.tail(15).items():
            logger.info(f"  {int(yr)}: {n}")

    return df


RETAIL_COMPANY_TYPE_KEYWORDS = [
    # OpenCorporates `company_type` is usually generic (LLC, Corporation, etc.)
    # so real retail filtering is by company name keywords
]

RETAIL_NAME_KEYWORDS = [
    "restaurant", "cafe", "coffee", "bar ", "grill", "pizza", "sushi",
    "taco", "burger", "bakery", "deli", "ice cream", "juice",
    "salon", "spa", "beauty", "hair", "nails", "barber",
    "boutique", "shop", "store", "market", "gallery",
    "fitness", "gym", "yoga", "pilates",
    "clothing", "apparel", "jewelry", "florist",
    "wine", "liquor", "pharmacy",
]

NON_RETAIL_KEYWORDS = [
    # Filter out what clearly isn't storefront retail
    "holdings", "holding", "investments", "investment",
    "properties", "property", "real estate", "realty",
    "capital", "fund", "partners", "equity",
    "management", "consulting", "consultants",
    "law", "legal", "attorney",
    "medical", "health", "physician", "dental",
    "accounting", "tax",
]


def filter_retail_entities(df: pd.DataFrame) -> pd.DataFrame:
    """Filter SM entities to likely retail/storefront businesses by name heuristic."""
    if df.empty:
        return df

    names = df["name"].fillna("").str.lower()
    has_retail_kw = names.apply(lambda n: any(k in n for k in RETAIL_NAME_KEYWORDS))
    has_non_retail_kw = names.apply(lambda n: any(k in n for k in NON_RETAIL_KEYWORDS))

    retail = df[has_retail_kw & ~has_non_retail_kw].copy()
    logger.info(f"Filtered {len(retail):,} retail-like entities from {len(df):,} total")

    out_path = PROCESSED_DIR / "sm_entities_retail.parquet"
    retail.to_parquet(out_path, index=False)
    return retail


def collect(mode: str = "enrich", max_pages: int | None = None):
    """Main entrypoint.

    Args:
        mode: "enrich" to enrich chain_openings.csv, "bulk" to fetch all SM entities.
        max_pages: for bulk mode, stop after N pages (useful for rate-limited runs).
    """
    if mode == "enrich":
        enrich_chain_openings()
    elif mode == "bulk":
        df = fetch_all_sm_entities(max_pages=max_pages)
        filter_retail_entities(df)
    else:
        raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "enrich"
    max_pages = int(sys.argv[2]) if len(sys.argv) > 2 else None
    collect(mode=mode, max_pages=max_pages)
