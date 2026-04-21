"""Daily snapshot collector for SM Active Business Licenses dataset.

The dataset at data.santamonica.gov is updated daily but CKAN does NOT preserve
history — each update replaces the data. To get opening/closing dates, we
snapshot the dataset ourselves daily and diff consecutive snapshots.

- New license_number in today's snapshot but not yesterday's => OPENING
- License_number in yesterday's snapshot but not today's => CLOSURE (or status change)

Over time this gives us the authoritative SM opening/closing time series that
LA City data can't provide.

Dataset: https://data.santamonica.gov/dataset/49490cc7-d9b8-40ea-afe9-ae58f5876608
Resource: 484fe63d-a388-43fa-9714-8601254afcf0
"""

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import RAW_DIR, PROCESSED_DIR

SNAPSHOTS_DIR = RAW_DIR / "sm_snapshots"
DATASTORE_API = "https://data.santamonica.gov/api/3/action/datastore_search"
RESOURCE_ID = "484fe63d-a388-43fa-9714-8601254afcf0"


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30))
def _fetch_page(offset: int, limit: int = 32000) -> dict:
    """Fetch a page from the SM datastore API."""
    params = {
        "resource_id": RESOURCE_ID,
        "limit": limit,
        "offset": offset,
    }
    response = requests.get(DATASTORE_API, params=params, timeout=60)
    response.raise_for_status()
    data = response.json()
    if not data.get("success"):
        raise ValueError(f"API returned success=False: {data}")
    return data["result"]


def fetch_all_records() -> pd.DataFrame:
    """Fetch the complete current dataset via pagination."""
    logger.info("Fetching SM active business licenses...")
    all_records = []
    offset = 0
    limit = 32000

    while True:
        result = _fetch_page(offset, limit)
        records = result.get("records", [])
        if not records:
            break

        all_records.extend(records)
        total = result.get("total", 0)
        logger.info(f"  Fetched {len(all_records)} / {total} records")

        if len(all_records) >= total:
            break
        offset += limit

    df = pd.DataFrame(all_records)
    logger.info(f"Fetched {len(df)} total records")
    return df


def save_snapshot() -> Path:
    """Download and save today's snapshot of SM active licenses."""
    df = fetch_all_records()
    if df.empty:
        logger.error("Empty snapshot — not saving")
        return None

    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    path = SNAPSHOTS_DIR / f"{today}.parquet"

    df.to_parquet(path, index=False)
    logger.info(f"Saved snapshot ({len(df)} records) to {path}")

    # Also save metadata sidecar
    meta_path = SNAPSHOTS_DIR / f"{today}.meta.json"
    meta = {
        "snapshot_date": today,
        "fetched_at": datetime.now().isoformat(),
        "record_count": len(df),
        "source": f"https://data.santamonica.gov/dataset/active-business-licenses",
        "resource_id": RESOURCE_ID,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    return path


def list_snapshots() -> list[Path]:
    """List all available snapshots, sorted chronologically."""
    if not SNAPSHOTS_DIR.exists():
        return []
    return sorted(SNAPSHOTS_DIR.glob("*.parquet"))


def diff_snapshots(earlier_path: Path, later_path: Path) -> dict:
    """Compute openings (new licenses) and closures (removed licenses) between snapshots."""
    earlier = pd.read_parquet(earlier_path)
    later = pd.read_parquet(later_path)

    earlier_ids = set(earlier["license_number"].astype(str))
    later_ids = set(later["license_number"].astype(str))

    # Openings: in later but not earlier
    opened_ids = later_ids - earlier_ids
    opened = later[later["license_number"].astype(str).isin(opened_ids)].copy()

    # Closures: in earlier but not later
    closed_ids = earlier_ids - later_ids
    closed = earlier[earlier["license_number"].astype(str).isin(closed_ids)].copy()

    # Infer date range from filenames
    earlier_date = earlier_path.stem
    later_date = later_path.stem

    opened["detected_window_start"] = earlier_date
    opened["detected_window_end"] = later_date
    closed["detected_window_start"] = earlier_date
    closed["detected_window_end"] = later_date

    logger.info(f"Diff {earlier_date} → {later_date}: "
                f"+{len(opened)} openings, -{len(closed)} closures")

    return {
        "openings": opened,
        "closures": closed,
        "window_start": earlier_date,
        "window_end": later_date,
    }


def build_diff_timeseries() -> pd.DataFrame:
    """Build a time series of detected openings and closures from all snapshots."""
    snapshots = list_snapshots()
    if len(snapshots) < 2:
        logger.warning(f"Need at least 2 snapshots for diff. Have: {len(snapshots)}")
        return pd.DataFrame()

    logger.info(f"Building diffs across {len(snapshots)} snapshots...")

    all_openings = []
    all_closures = []

    for i in range(len(snapshots) - 1):
        result = diff_snapshots(snapshots[i], snapshots[i + 1])
        if not result["openings"].empty:
            all_openings.append(result["openings"])
        if not result["closures"].empty:
            all_closures.append(result["closures"])

    opens_df = pd.concat(all_openings, ignore_index=True) if all_openings else pd.DataFrame()
    closes_df = pd.concat(all_closures, ignore_index=True) if all_closures else pd.DataFrame()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if not opens_df.empty:
        opens_df.to_parquet(PROCESSED_DIR / "sm_detected_openings.parquet", index=False)
        logger.info(f"Saved {len(opens_df)} detected openings")
    if not closes_df.empty:
        closes_df.to_parquet(PROCESSED_DIR / "sm_detected_closures.parquet", index=False)
        logger.info(f"Saved {len(closes_df)} detected closures")

    return opens_df, closes_df


def collect():
    """Main entrypoint: save today's snapshot and rebuild diff time series."""
    save_snapshot()
    build_diff_timeseries()


if __name__ == "__main__":
    collect()
