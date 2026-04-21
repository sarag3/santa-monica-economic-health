"""Collect employment and wage data from BLS Quarterly Census of Employment and Wages.

Pulls quarterly employment counts and average wages by industry for LA County.
Key sectors:
  - NAICS 51 (Information) — covers Snap, Hulu, Activision, etc.
  - NAICS 54 (Professional/Technical Services)
  - NAICS 44-45 (Retail Trade)
  - NAICS 72 (Accommodation & Food Services)
  - NAICS 10 (Total, all industries)

This shows whether the tech sector actually shrank in LA County,
even if overall income went up.

API docs: https://www.bls.gov/cew/downloadable-data-files.htm
No API key required.
"""

import csv
import io
import json
from pathlib import Path

import requests
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import RAW_DIR, ANALYSIS_START_YEAR, ANALYSIS_END_YEAR

OUTPUT_DIR = RAW_DIR / "bls_qcew"

# LA County FIPS
LA_COUNTY_FIPS = "06037"

# Industries to track
# agglvl_code 74 = NAICS sector level, own_code 5 = private
TARGET_NAICS = {
    "10": "Total, All Industries",
    "51": "Information (Tech)",
    "54": "Professional & Technical Services",
    "44-45": "Retail Trade",
    "72": "Accommodation & Food Services",
    "52": "Finance & Insurance",
    "71": "Arts, Entertainment & Recreation",
}

# BLS QCEW API URL pattern
# Annual: /cew/data/api/{year}/a/area/{fips}.csv
# Quarterly: /cew/data/api/{year}/{qtr}/area/{fips}.csv
BLS_BASE = "https://data.bls.gov/cew/data/api"


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30))
def _fetch_annual(year: int) -> list[dict]:
    """Fetch annual QCEW data for LA County for a given year."""
    url = f"{BLS_BASE}/{year}/a/area/{LA_COUNTY_FIPS}.csv"

    response = requests.get(url, timeout=30)
    if response.status_code == 404:
        logger.debug(f"No QCEW data for {year}")
        return []
    response.raise_for_status()

    reader = csv.DictReader(io.StringIO(response.text))
    rows = list(reader)

    if not rows:
        return []

    # Filter to private sector, NAICS sector level
    filtered = []
    for row in rows:
        # own_code 5 = private, 0 = total all ownerships
        # agglvl_code 74 = NAICS sector (private), 70 = total (all)
        is_private_sector = row.get("own_code") == "5" and row.get("agglvl_code") == "74"
        is_total = row.get("own_code") == "0" and row.get("agglvl_code") == "70"

        if is_private_sector or is_total:
            naics = row.get("industry_code", "").strip()
            if naics in TARGET_NAICS:
                filtered.append({
                    "year": int(row.get("year", year)),
                    "naics_code": naics,
                    "naics_description": TARGET_NAICS.get(naics, naics),
                    "annual_avg_employees": _safe_int(row.get("annual_avg_emplvl")),
                    "avg_annual_pay": _safe_int(row.get("avg_annual_pay")),
                    "avg_weekly_wage": _safe_int(row.get("annual_avg_wkly_wage")),
                    "total_annual_wages": _safe_int(row.get("total_annual_wages")),
                    "annual_avg_establishments": _safe_int(row.get("annual_avg_estabs")),
                    "ownership": "private" if row.get("own_code") == "5" else "all",
                })

    return filtered


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30))
def _fetch_quarterly(year: int, qtr: int) -> list[dict]:
    """Fetch quarterly QCEW data for LA County."""
    url = f"{BLS_BASE}/{year}/{qtr}/area/{LA_COUNTY_FIPS}.csv"

    response = requests.get(url, timeout=30)
    if response.status_code == 404:
        logger.debug(f"No QCEW data for {year} Q{qtr}")
        return []
    response.raise_for_status()

    reader = csv.DictReader(io.StringIO(response.text))
    rows = list(reader)

    filtered = []
    for row in rows:
        is_private_sector = row.get("own_code") == "5" and row.get("agglvl_code") == "74"
        is_total = row.get("own_code") == "0" and row.get("agglvl_code") == "70"

        if is_private_sector or is_total:
            naics = row.get("industry_code", "").strip()
            if naics in TARGET_NAICS:
                filtered.append({
                    "year": int(row.get("year", year)),
                    "quarter": int(row.get("qtr", qtr)),
                    "naics_code": naics,
                    "naics_description": TARGET_NAICS.get(naics, naics),
                    "month1_emplvl": _safe_int(row.get("month1_emplvl")),
                    "month2_emplvl": _safe_int(row.get("month2_emplvl")),
                    "month3_emplvl": _safe_int(row.get("month3_emplvl")),
                    "total_qtrly_wages": _safe_int(row.get("total_qtrly_wages")),
                    "avg_wkly_wage": _safe_int(row.get("avg_wkly_wage")),
                    "qtrly_estabs": _safe_int(row.get("qtrly_estabs")),
                    "ownership": "private" if row.get("own_code") == "5" else "all",
                })

    return filtered


def _safe_int(val) -> int | None:
    """Safely convert a value to int, returning None for missing/invalid."""
    if val is None or val == "":
        return None
    try:
        return int(val)
    except (ValueError, TypeError):
        return None


def fetch_annual_timeseries() -> list[dict]:
    """Fetch annual QCEW data for all years in the analysis window."""
    all_records = []

    for year in range(ANALYSIS_START_YEAR, ANALYSIS_END_YEAR):
        logger.info(f"Fetching QCEW annual data for {year}...")
        records = _fetch_annual(year)
        if records:
            all_records.extend(records)

            # Log key sectors
            for r in records:
                if r["naics_code"] == "51":
                    logger.info(f"  {year} Information (Tech): "
                                f"{r['annual_avg_employees']:,} employees, "
                                f"avg pay ${r['avg_annual_pay']:,}")
                elif r["naics_code"] == "72":
                    logger.info(f"  {year} Food & Accommodation: "
                                f"{r['annual_avg_employees']:,} employees, "
                                f"avg pay ${r['avg_annual_pay']:,}")
        else:
            logger.debug(f"  {year}: No data")

    logger.info(f"Fetched {len(all_records)} annual QCEW records")
    return all_records


def fetch_quarterly_timeseries() -> list[dict]:
    """Fetch quarterly QCEW data for more granular trends."""
    all_records = []

    for year in range(ANALYSIS_START_YEAR, ANALYSIS_END_YEAR):
        for qtr in range(1, 5):
            logger.info(f"Fetching QCEW Q{qtr} {year}...")
            records = _fetch_quarterly(year, qtr)
            if records:
                all_records.extend(records)
            else:
                logger.debug(f"  {year} Q{qtr}: No data")

    logger.info(f"Fetched {len(all_records)} quarterly QCEW records")
    return all_records


def save_records(records: list[dict], filename: str) -> Path:
    """Save records to JSON."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / filename

    with open(output_path, "w") as f:
        json.dump(records, f, indent=2, default=str)

    logger.info(f"Saved {len(records)} records to {output_path}")
    return output_path


def collect():
    """Main collection entrypoint.

    Fetches annual and quarterly employment/wage data for LA County
    by industry, focused on tech (NAICS 51) and retail (NAICS 44-45, 72).
    """
    logger.info("Fetching BLS QCEW data for LA County (no API key required)...")

    # Annual data (broader coverage, simpler)
    annual = fetch_annual_timeseries()
    save_records(annual, "qcew_annual.json")

    # Quarterly data (more granular, shows within-year trends)
    quarterly = fetch_quarterly_timeseries()
    save_records(quarterly, "qcew_quarterly.json")

    # Summary
    if annual:
        tech_records = [r for r in annual if r["naics_code"] == "51"]
        if len(tech_records) >= 2:
            first = tech_records[0]
            last = tech_records[-1]
            emp_change = last["annual_avg_employees"] - first["annual_avg_employees"]
            pay_change = last["avg_annual_pay"] - first["avg_annual_pay"]
            logger.info(f"\nInformation (Tech) sector, LA County:")
            logger.info(f"  {first['year']}: {first['annual_avg_employees']:,} employees, "
                        f"${first['avg_annual_pay']:,} avg pay")
            logger.info(f"  {last['year']}: {last['annual_avg_employees']:,} employees, "
                        f"${last['avg_annual_pay']:,} avg pay")
            logger.info(f"  Change: {emp_change:+,} employees, ${pay_change:+,} avg pay")

    logger.info("BLS QCEW collection complete!")
    return {"annual": annual, "quarterly": quarterly}


if __name__ == "__main__":
    collect()
