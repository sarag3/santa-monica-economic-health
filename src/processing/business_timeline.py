"""Build business timelines from LA City closed data + SM active licenses + Yelp.

Primary survival data comes from the LA City dataset (data.lacity.org) which has
location_start_date and location_end_date for 3,474 Santa Monica businesses.

Active licenses from data.santamonica.gov provide right-censored observations
(businesses still alive) and business_type classification.

Yelp provides categories, ratings, and geocoding.
"""

import json
from datetime import datetime

import pandas as pd
import numpy as np
from loguru import logger
from thefuzz import fuzz

from config.settings import (
    RAW_DIR,
    PROCESSED_DIR,
    MANUAL_DIR,
    MONTANA_AVE_KEYWORDS,
    RETAIL_CATEGORIES_KEYWORDS,
    MIN_BUSINESS_DURATION_DAYS,
    CURRENT_DATE,
)


def load_la_closed_businesses() -> pd.DataFrame:
    """Load the LA City closed business dataset — primary survival data."""
    path = RAW_DIR / "la_closed_businesses" / "santa_monica_businesses.json"
    if not path.exists():
        logger.error(f"LA City data not found at {path}. Run la_closed_businesses collector.")
        return pd.DataFrame()

    with open(path) as f:
        records = json.load(f)

    df = pd.DataFrame(records)
    logger.info(f"Loaded {len(df)} LA City closed business records")

    # Parse dates
    df["open_date"] = pd.to_datetime(df["location_start_date"], errors="coerce")
    df["close_date"] = pd.to_datetime(df["location_end_date"], errors="coerce")

    # These are all closed businesses
    df["event_observed"] = 1

    # Business name
    df["business_name"] = df["business_name"].fillna(df.get("dba_name", ""))
    df["address"] = df["street_address"]

    # NAICS if available
    df["naics_description"] = df.get("primary_naics_description", pd.Series(dtype=str))

    # Duration
    df["duration_days"] = (df["close_date"] - df["open_date"]).dt.days
    df["duration_months"] = df["duration_days"] / 30.44

    # Filter invalid durations
    before = len(df)
    df = df[df["duration_days"] >= MIN_BUSINESS_DURATION_DAYS]
    df = df[df["duration_days"].notna()]
    after = len(df)
    if before != after:
        logger.info(f"Filtered {before - after} records with invalid duration")

    logger.info(f"LA City data: {len(df)} closed businesses with valid durations")
    return df


def load_la_active_businesses() -> pd.DataFrame:
    """Load active Santa Monica businesses from LA City data (r4uk-afju).

    These have location_start_date but no end date — right-censored observations.
    """
    path = RAW_DIR / "la_active_businesses" / "santa_monica_active.json"
    if not path.exists():
        logger.warning(f"LA City active business data not found at {path}")
        return pd.DataFrame()

    with open(path) as f:
        records = json.load(f)

    df = pd.DataFrame(records)
    logger.info(f"Loaded {len(df)} LA City active business records")

    df["open_date"] = pd.to_datetime(df["location_start_date"], errors="coerce")
    df["close_date"] = pd.Timestamp(CURRENT_DATE)
    df["event_observed"] = 0  # Right-censored — still alive
    df["business_name"] = df["business_name"].fillna(df.get("dba_name", ""))
    df["address"] = df.get("street_address", "")
    df["naics_description"] = df.get("primary_naics_description", pd.Series(dtype=str))

    # Duration = time alive so far
    df["duration_days"] = (df["close_date"] - df["open_date"]).dt.days
    df["duration_months"] = df["duration_days"] / 30.44

    # Filter invalid
    df = df[df["duration_days"] >= MIN_BUSINESS_DURATION_DAYS]
    df = df[df["duration_days"].notna()]

    logger.info(f"LA City active data: {len(df)} businesses with valid start dates")
    return df


def load_sm_active_licenses() -> pd.DataFrame:
    """Load Santa Monica active license data (for business_type classification only)."""
    manual_csvs = sorted(MANUAL_DIR.glob("active_business_licenses*.csv"))
    if manual_csvs:
        df = pd.read_csv(manual_csvs[-1])
        logger.info(f"Loaded {len(df)} SM active licenses from {manual_csvs[-1].name}")
        return df
    return pd.DataFrame()


def load_naics_lookup() -> pd.DataFrame:
    """Load NAICS classification data from the LA City active businesses dataset.

    This gives us primary_naics_description for businesses that we can match
    by location_account, name, or address to the closed business dataset.
    """
    path = RAW_DIR / "la_naics_lookup" / "santa_monica_naics.json"
    if not path.exists():
        logger.warning("NAICS lookup data not found. Run NAICS collection or skip.")
        return pd.DataFrame()

    with open(path) as f:
        records = json.load(f)

    df = pd.DataFrame(records)
    logger.info(f"Loaded {len(df)} NAICS lookup records")
    return df


def enrich_with_naics(closed_df: pd.DataFrame, naics_df: pd.DataFrame) -> pd.DataFrame:
    """Enrich closed business data with NAICS descriptions from the lookup dataset.

    Matches by: 1) location_account, 2) business name + address, 3) business name only.
    """
    if naics_df.empty or closed_df.empty:
        return closed_df

    already_has = closed_df["naics_description"].notna().sum()
    logger.info(f"Before NAICS enrichment: {already_has} records already have NAICS")

    # Build lookups
    naics_df["name_norm"] = naics_df["business_name"].str.upper().str.strip()
    naics_df["addr_norm"] = naics_df["street_address"].str.upper().str.strip()
    closed_df["name_norm"] = closed_df["business_name"].str.upper().str.strip()
    closed_df["addr_norm"] = closed_df["address"].str.upper().str.strip()

    # Lookup by location_account
    acct_lookup = naics_df.drop_duplicates("location_account").set_index("location_account")["primary_naics_description"]

    # Lookup by name+address
    na_lookup = naics_df.drop_duplicates(subset=["name_norm", "addr_norm"])
    na_lookup = na_lookup.set_index(["name_norm", "addr_norm"])["primary_naics_description"]

    # Lookup by name only
    name_lookup = naics_df.drop_duplicates("name_norm").set_index("name_norm")["primary_naics_description"]

    filled = 0
    for idx, row in closed_df.iterrows():
        if pd.notna(row.get("naics_description")) and row["naics_description"] != "":
            continue

        # Try location_account
        acct = row.get("location_account")
        if acct and acct in acct_lookup.index:
            closed_df.at[idx, "naics_description"] = acct_lookup[acct]
            filled += 1
            continue

        # Try name + address
        key = (row["name_norm"], row["addr_norm"])
        if key in na_lookup.index:
            closed_df.at[idx, "naics_description"] = na_lookup[key]
            filled += 1
            continue

        # Try name only
        if row["name_norm"] in name_lookup.index:
            closed_df.at[idx, "naics_description"] = name_lookup[row["name_norm"]]
            filled += 1

    closed_df = closed_df.drop(columns=["name_norm", "addr_norm"], errors="ignore")
    after = closed_df["naics_description"].notna().sum()
    logger.info(f"NAICS enrichment: filled {filled} records ({already_has} -> {after} with NAICS)")
    return closed_df


def load_yelp_classifications() -> dict:
    """Load Yelp classifications for individual business lookups.

    Returns a dict of business_name (upper) -> yelp_match dict.
    """
    path = RAW_DIR / "yelp" / "yelp_classifications.json"
    if not path.exists():
        logger.warning("Yelp classifications not found. Run yelp_classify collector first.")
        return {}

    with open(path) as f:
        records = json.load(f)

    lookup = {}
    for r in records:
        match = r.get("yelp_match")
        if match:
            name = (r.get("business_name") or "").upper().strip()
            if name:
                lookup[name] = match

    logger.info(f"Loaded {len(lookup)} Yelp classifications")
    return lookup


def enrich_with_yelp_classifications(
    closed_df: pd.DataFrame, yelp_lookup: dict
) -> pd.DataFrame:
    """Enrich closed businesses with Yelp categories from individual lookups.

    This gives us retail classification for businesses that lack NAICS codes.
    """
    if not yelp_lookup or closed_df.empty:
        closed_df["yelp_categories"] = None
        closed_df["yelp_category_titles"] = None
        closed_df["yelp_rating"] = None
        closed_df["yelp_is_closed"] = None
        return closed_df

    matched = 0
    cats_list = []
    cat_titles_list = []
    ratings = []
    yelp_closed = []

    for _, row in closed_df.iterrows():
        name = (row.get("business_name") or "").upper().strip()
        match = yelp_lookup.get(name)

        if match:
            matched += 1
            cats_list.append(match.get("categories", []))
            cat_titles_list.append(match.get("category_titles", []))
            ratings.append(match.get("rating"))
            yelp_closed.append(match.get("is_closed"))
        else:
            cats_list.append(None)
            cat_titles_list.append(None)
            ratings.append(None)
            yelp_closed.append(None)

    closed_df["yelp_categories"] = cats_list
    closed_df["yelp_category_titles"] = cat_titles_list
    closed_df["yelp_rating"] = ratings
    closed_df["yelp_is_closed"] = yelp_closed

    logger.info(f"Yelp classification enrichment: {matched}/{len(closed_df)} matched")
    return closed_df


def load_yelp_data() -> pd.DataFrame:
    """Load cleaned Yelp business data (from search-based collection)."""
    yelp_path = RAW_DIR / "yelp" / "all_businesses_cleaned.json"
    if not yelp_path.exists():
        logger.warning("Yelp search data not found.")
        return pd.DataFrame()

    with open(yelp_path) as f:
        records = json.load(f)

    df = pd.DataFrame(records)
    logger.info(f"Loaded {len(df)} Yelp search records")
    return df


def _classify_retail_row(row, retail_categories_keywords) -> tuple[bool, str, int]:
    """Classify whether a business row is retail-relevant.

    Returns (is_retail, classification_method, confidence_score).
    Confidence: 3 = NAICS/Yelp category match (structured data),
                2 = business_type keyword match,
                1 = business name keyword match only (lowest confidence).
    """
    name = str(row.get("business_name", "")).lower()
    btype = str(row.get("business_type", "")).lower()
    naics = str(row.get("naics_description", "")).lower()

    name_retail_kw = [
        "restaurant", "cafe", "coffee", "bar ", "grill", "pizza", "sushi",
        "taco", "burger", "ramen", "thai", "italian", "mexican",
        "salon", "spa", "beauty", "hair", "nail", "barber",
        "boutique", "shop", "store", "gallery", "market",
        "fitness", "gym", "yoga", "pilates", "crossfit",
        "bakery", "deli", "ice cream", "juice", "smoothie",
        "clothing", "apparel", "jewelry", "florist",
        "pet ", "wine", "liquor", "pharmacy", "optical",
        "tattoo", "massage", "dry clean", "laundry",
        "studio", " art ", "photo",
    ]

    exclude_kw = [
        "construction", "contractor", "plumbing", "electric", "roofing",
        "law ", "attorney", "legal", "esq",
        "physician", "doctor", " md", " dds", "dental", "medical", "health",
        "accounting", "cpa", "tax prep",
        "real estate", "property manage", "rental", "lessor",
        "insurance", "investment", "financ",
        "architect", "engineer",
        "consulting", "management",
        "janitorial", "cleaning service",
    ]

    naics_retail_kw = [
        "retail", "food", "restaurant", "accommodation", "store",
        "salon", "barber", "beauty", "fitness", "coffee", "bakery",
        "caterer", "drinking place", "florist", "gift", "novelty",
        "clothing", "shoe", "jewelry", "book", "hobby", "toy",
        "sporting good", "pet ", "grocery", "pharmacy", "optical",
        "cosmetic", "furniture", "home furnish", "art dealer",
        "used merchandise", "gasoline", "convenience",
        "laundry", "dry clean", "personal care", "snack",
        "mobile food", "limited-service", "full-service",
    ]

    yelp_retail_aliases = [
        "food", "restaurant", "shopping", "beauty", "fitness",
        "nightlife", "coffee", "bakeries", "grocery", "bars",
        "salons", "barbers", "gyms", "yoga", "retail",
        "fashion", "jewelry", "florists", "pets", "galleries",
    ]

    # Exclude obvious non-retail first
    for field in [name, btype, naics]:
        if any(kw in field for kw in exclude_kw):
            return False, "excluded", 0

    # Check NAICS description (highest confidence — structured industry code)
    if any(kw in naics for kw in naics_retail_kw):
        return True, "naics", 3

    # Check Yelp categories (high confidence — structured categories)
    yelp_cats_raw = row.get("yelp_categories")
    if isinstance(yelp_cats_raw, list):
        cats_str = " ".join(str(c) for c in yelp_cats_raw).lower()
    else:
        cats_str = str(yelp_cats_raw or "").lower()

    if any(kw in cats_str for kw in yelp_retail_aliases):
        return True, "yelp", 3

    # Check business_type (medium confidence — city license category)
    if any(kw in btype for kw in retail_categories_keywords):
        return True, "business_type", 2

    # Check business name (lowest confidence — keyword heuristic)
    if any(kw in name for kw in name_retail_kw):
        return True, "name_keyword", 1

    return False, "not_retail", 0


def _is_retail_row(row, retail_categories_keywords) -> bool:
    """Determine if a single business row is retail-relevant.

    Wrapper for backward compatibility.
    """
    is_retail, _, _ = _classify_retail_row(row, retail_categories_keywords)
    return is_retail


def filter_retail(df: pd.DataFrame) -> pd.DataFrame:
    """Filter DataFrame to retail-relevant businesses only."""
    if df.empty:
        return df

    mask = df.apply(lambda row: _is_retail_row(row, RETAIL_CATEGORIES_KEYWORDS), axis=1)
    filtered = df[mask]
    logger.info(f"Retail filter: {len(filtered):,} retail (from {len(df):,} total)")
    return filtered


def flag_montana_ave(df: pd.DataFrame) -> pd.DataFrame:
    """Add a boolean flag for businesses on Montana Ave."""
    if "address" not in df.columns:
        df["is_montana_ave"] = False
        return df

    df["is_montana_ave"] = df["address"].astype(str).str.lower().apply(
        lambda a: any(kw in a for kw in MONTANA_AVE_KEYWORDS)
    )

    montana_count = df["is_montana_ave"].sum()
    logger.info(f"Flagged {montana_count} businesses on Montana Ave")
    return df


def match_yelp_to_closed(closed_df: pd.DataFrame, yelp_df: pd.DataFrame) -> pd.DataFrame:
    """Fuzzy-match Yelp businesses to closed business records for enrichment."""
    if yelp_df.empty or closed_df.empty:
        for col in ["yelp_rating", "yelp_review_count", "yelp_price", "yelp_categories",
                     "latitude", "longitude"]:
            closed_df[col] = None
        return closed_df

    logger.info("Matching Yelp data to closed business records...")

    yelp_lookup = []
    for _, row in yelp_df.iterrows():
        yelp_lookup.append({
            "name": str(row.get("name", "")).lower().strip(),
            "address": str(row.get("address", "")).lower().strip(),
            "rating": row.get("rating"),
            "review_count": row.get("review_count"),
            "price": row.get("price"),
            "categories": row.get("category_titles"),
            "latitude": row.get("latitude"),
            "longitude": row.get("longitude"),
        })

    matches = 0
    yelp_data = {col: [] for col in ["yelp_rating", "yelp_review_count", "yelp_price",
                                      "yelp_categories", "latitude", "longitude"]}

    for _, row in closed_df.iterrows():
        biz_name = str(row.get("business_name", "")).lower().strip()
        biz_addr = str(row.get("address", "")).lower().strip()

        best_score = 0
        best_match = None

        for yelp_biz in yelp_lookup:
            name_score = fuzz.token_sort_ratio(biz_name, yelp_biz["name"])
            addr_score = fuzz.token_sort_ratio(biz_addr, yelp_biz["address"])
            combined = name_score * 0.6 + addr_score * 0.4

            if combined > best_score:
                best_score = combined
                best_match = yelp_biz

        if best_score >= 70 and best_match:
            matches += 1
            yelp_data["yelp_rating"].append(best_match["rating"])
            yelp_data["yelp_review_count"].append(best_match["review_count"])
            yelp_data["yelp_price"].append(best_match["price"])
            yelp_data["yelp_categories"].append(best_match["categories"])
            yelp_data["latitude"].append(best_match["latitude"])
            yelp_data["longitude"].append(best_match["longitude"])
        else:
            for col in yelp_data:
                yelp_data[col].append(None)

    for col, values in yelp_data.items():
        closed_df[col] = values

    logger.info(f"Matched {matches}/{len(closed_df)} records to Yelp data")
    return closed_df


def build_timeline() -> pd.DataFrame:
    """Main processing entrypoint: build the business survival dataset.

    Combines:
    1. LA City closed businesses (event_observed=1, have start+end dates)
    2. SM active licenses (event_observed=0, right-censored, no dates but have types)

    The LA City data is the primary survival dataset.
    """
    # Load all sources
    closed_df = load_la_closed_businesses()
    active_df = load_la_active_businesses()
    naics_df = load_naics_lookup()
    yelp_classifications = load_yelp_classifications()
    yelp_df = load_yelp_data()

    if closed_df.empty:
        logger.error("No LA City closed business data. Cannot build survival dataset.")
        return pd.DataFrame()

    # Enrich closed with NAICS + Yelp
    closed_df = enrich_with_naics(closed_df, naics_df)
    closed_df = enrich_with_yelp_classifications(closed_df, yelp_classifications)
    closed_df = match_yelp_to_closed(closed_df, yelp_df)

    # Enrich active with Yelp classifications too
    if not active_df.empty:
        active_df = enrich_with_yelp_classifications(active_df, yelp_classifications)

    # Combine closed (events) + active (censored) into one survival dataset
    # Use common columns
    common_cols = [
        "location_account", "business_name", "address", "open_date", "close_date",
        "event_observed", "duration_days", "duration_months",
        "naics_description", "yelp_categories", "yelp_category_titles",
        "yelp_rating", "yelp_is_closed",
    ]

    def safe_select(df, cols):
        available = [c for c in cols if c in df.columns]
        result = df[available].copy()
        for c in cols:
            if c not in result.columns:
                result[c] = None
        return result

    combined = pd.concat([
        safe_select(closed_df, common_cols),
        safe_select(active_df, common_cols),
    ], ignore_index=True)

    logger.info(f"\nCombined dataset: {len(combined):,} businesses")
    logger.info(f"  Closed (events): {(combined['event_observed'] == 1).sum():,}")
    logger.info(f"  Active (censored): {(combined['event_observed'] == 0).sum():,}")

    # Flag Montana Ave and retail on combined dataset
    combined = flag_montana_ave(combined)
    combined["open_year"] = combined["open_date"].dt.year
    combined["close_year"] = combined["close_date"].dt.year

    classification = combined.apply(
        lambda row: _classify_retail_row(row, RETAIL_CATEGORIES_KEYWORDS), axis=1
    )
    combined["is_retail"] = classification.apply(lambda x: int(x[0]))
    combined["retail_classification_method"] = classification.apply(lambda x: x[1])
    combined["retail_classification_confidence"] = classification.apply(lambda x: x[2])

    # Log classification breakdown to detect differential misclassification
    closed_mask = combined["event_observed"] == 1
    active_mask = combined["event_observed"] == 0
    retail_mask = combined["is_retail"] == 1
    for label, mask in [("Closed", closed_mask), ("Active", active_mask)]:
        subset = combined[mask & retail_mask]
        if not subset.empty:
            method_counts = subset["retail_classification_method"].value_counts()
            logger.info(f"  {label} retail classification methods: {method_counts.to_dict()}")
            avg_conf = subset["retail_classification_confidence"].mean()
            logger.info(f"  {label} retail avg confidence: {avg_conf:.2f}/3")

    # Check for informative censoring: businesses marked as active in city data
    # but closed on Yelp. These may bias survival estimates upward.
    if "yelp_is_closed" in combined.columns:
        active_but_yelp_closed = combined[
            (combined["event_observed"] == 0) &
            (combined["yelp_is_closed"] == True)
        ]
        if len(active_but_yelp_closed) > 0:
            logger.warning(f"\n  INFORMATIVE CENSORING CHECK:")
            logger.warning(f"  {len(active_but_yelp_closed)} businesses are marked ACTIVE in "
                          f"city data but CLOSED on Yelp")
            logger.warning(f"  These may be 'zombie' licenses biasing survival upward")
            pct = len(active_but_yelp_closed) / (combined["event_observed"] == 0).sum() * 100
            logger.warning(f"  = {pct:.1f}% of all right-censored observations")

            # Flag them for sensitivity analysis
            combined["potentially_informative_censored"] = (
                (combined["event_observed"] == 0) &
                (combined["yelp_is_closed"] == True)
            )
        else:
            combined["potentially_informative_censored"] = False
            logger.info("  Informative censoring check: No active-but-Yelp-closed businesses found")
    else:
        combined["potentially_informative_censored"] = False

    # Summary
    retail_count = combined["is_retail"].sum()
    montana = combined["is_montana_ave"].sum()
    closed_retail = combined[(combined["is_retail"] == 1) & (combined["event_observed"] == 1)]
    active_retail = combined[(combined["is_retail"] == 1) & (combined["event_observed"] == 0)]

    logger.info(f"\nFinal survival dataset: {len(combined):,} total businesses")
    logger.info(f"  Retail: {retail_count:,} ({len(closed_retail):,} closed + {len(active_retail):,} active)")
    logger.info(f"  Montana Ave: {montana}")

    if not closed_retail.empty:
        logger.info(f"  Retail closed median survival: {closed_retail['duration_months'].median():.1f} months")

    # Closures by year (for closed businesses)
    closed_only = combined[combined["event_observed"] == 1]
    if not closed_only.empty:
        logger.info(f"  Closures by year:")
        yearly = closed_only["close_year"].value_counts().sort_index()
        for year, count in yearly.items():
            if year >= 2015:
                logger.info(f"    {int(year)}: {count}")

    # Save
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Full dataset (closed + active, all business types)
    all_path = PROCESSED_DIR / "all_businesses.parquet"
    combined.to_parquet(all_path, index=False)
    logger.info(f"Saved {len(combined):,} all businesses to {all_path}")

    # Retail-only subset (closed + active retail)
    retail_df = combined[combined["is_retail"] == 1].copy()
    retail_path = PROCESSED_DIR / "businesses.parquet"
    retail_df.to_parquet(retail_path, index=False)
    logger.info(f"Saved {len(retail_df):,} retail businesses to {retail_path}")

    return retail_df


if __name__ == "__main__":
    build_timeline()
