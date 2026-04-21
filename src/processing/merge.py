"""Merge business and rent datasets for analysis.

Creates the final analysis-ready dataset by joining business survival data
with rent levels at key timepoints, and builds the person-period format
needed for time-varying Cox models.
"""

import pandas as pd
import numpy as np
from loguru import logger

from config.settings import PROCESSED_DIR


def load_businesses() -> pd.DataFrame:
    """Load processed business timeline data."""
    path = PROCESSED_DIR / "businesses.parquet"
    if not path.exists():
        logger.error(f"Business data not found at {path}. Run business_timeline.py first.")
        return pd.DataFrame()
    return pd.read_parquet(path)


def load_rent() -> pd.DataFrame:
    """Load processed rent time series."""
    path = PROCESSED_DIR / "rent_residential.parquet"
    if not path.exists():
        logger.error(f"Rent data not found at {path}. Run rent_timeseries.py first.")
        return pd.DataFrame()
    return pd.read_parquet(path)


def get_rent_at_date(rent_df: pd.DataFrame, date: pd.Timestamp) -> float | None:
    """Look up the rent level closest to a given date."""
    if rent_df.empty or pd.isna(date):
        return None

    rent_df = rent_df.sort_values("date")
    # Find closest date
    idx = rent_df["date"].searchsorted(date)
    if idx == 0:
        return rent_df.iloc[0]["median_rent"]
    if idx >= len(rent_df):
        return rent_df.iloc[-1]["median_rent"]

    # Return closest of the two neighboring dates
    before = rent_df.iloc[idx - 1]
    after = rent_df.iloc[idx]
    if abs(before["date"] - date) <= abs(after["date"] - date):
        return before["median_rent"]
    return after["median_rent"]


def attach_rent_to_businesses(biz_df: pd.DataFrame, rent_df: pd.DataFrame) -> pd.DataFrame:
    """Attach rent levels at open and close dates to each business."""
    if biz_df.empty or rent_df.empty:
        logger.warning("Cannot attach rent — one or both datasets empty")
        return biz_df

    logger.info("Attaching rent levels to business records...")

    biz_df["rent_at_open"] = biz_df["open_date"].apply(
        lambda d: get_rent_at_date(rent_df, d)
    )
    biz_df["rent_at_close"] = biz_df["close_date"].apply(
        lambda d: get_rent_at_date(rent_df, d)
    )

    # Rent change during business lifetime
    biz_df["rent_change_abs"] = biz_df["rent_at_close"] - biz_df["rent_at_open"]
    biz_df["rent_change_pct"] = np.where(
        biz_df["rent_at_open"] > 0,
        (biz_df["rent_change_abs"] / biz_df["rent_at_open"]) * 100,
        np.nan,
    )

    # Classify rent environment at opening
    median_rent_at_open = biz_df["rent_at_open"].median()
    biz_df["high_rent_entry"] = (biz_df["rent_at_open"] > median_rent_at_open).astype(int)

    matched = biz_df["rent_at_open"].notna().sum()
    logger.info(f"Attached rent to {matched}/{len(biz_df)} businesses")

    return biz_df


def build_person_period(biz_df: pd.DataFrame, rent_df: pd.DataFrame) -> pd.DataFrame:
    """Build person-period dataset for time-varying Cox regression.

    Creates one row per business per QUARTER (3 months), with the rent level
    for that quarter. Quarterly intervals (vs annual) reduce immortal time bias:
    with annual intervals a business closing in month 2 of year N has 10 months
    of immortal time coded as event=0. Quarterly reduces this to at most ~2 months.

    Format:
    - id: business identifier
    - start: period start (months from business open)
    - stop: period end (months from business open)
    - event: 1 if business closed in this period, 0 otherwise
    - rent_level: median rent during this period
    - (other covariates carried forward)
    """
    if biz_df.empty or rent_df.empty:
        logger.warning("Cannot build person-period — one or both datasets empty")
        return pd.DataFrame()

    logger.info("Building person-period dataset (quarterly intervals) for time-varying Cox model...")

    records = []
    for idx, biz in biz_df.iterrows():
        open_date = biz.get("open_date")
        close_date = biz.get("close_date")
        event = biz.get("event_observed", 0)

        if pd.isna(open_date) or pd.isna(close_date):
            continue

        # Create quarterly intervals (3-month periods)
        current = open_date
        period_start_months = 0

        while current < close_date:
            next_quarter = current + pd.DateOffset(months=3)
            period_end = min(next_quarter, close_date)
            period_end_months = (period_end - open_date).days / 30.44

            # Avoid zero-length periods from rounding
            if period_end_months <= period_start_months:
                break

            # Is this the final period?
            is_final = period_end >= close_date

            # Get rent level at midpoint of this period
            midpoint = current + (period_end - current) / 2
            rent_level = get_rent_at_date(rent_df, midpoint)

            # Get YoY rent change
            rent_yoy = None
            if not rent_df.empty:
                closest_idx = (rent_df["date"] - midpoint).abs().idxmin()
                rent_row = rent_df.loc[closest_idx]
                rent_yoy = rent_row.get("yoy_change_pct")

            records.append({
                "business_id": idx,
                "business_name": biz.get("business_name"),
                "start": period_start_months,
                "stop": period_end_months,
                "event": event if is_final else 0,
                "rent_level": rent_level,
                "rent_yoy_change": rent_yoy,
                "is_montana_ave": biz.get("is_montana_ave", False),
                "is_retail": biz.get("is_retail", 0),
                "year": current.year,
                "quarter": f"{current.year}Q{(current.month - 1) // 3 + 1}",
            })

            current = next_quarter
            period_start_months = period_end_months

    result = pd.DataFrame(records)
    logger.info(f"Built person-period dataset: {len(result):,} quarterly records "
                f"from {biz_df.shape[0]:,} businesses")
    return result


def build_monthly_closure_rate(biz_df: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly business closure rate for time series analysis.

    This aggregated series can be used for Granger causality testing
    against the rent time series.
    """
    if biz_df.empty:
        return pd.DataFrame()

    closures = biz_df[biz_df["event_observed"] == 1].copy()
    if closures.empty or "close_date" not in closures.columns:
        return pd.DataFrame()

    closures["close_month"] = closures["close_date"].dt.to_period("M").dt.to_timestamp()
    monthly = closures.groupby("close_month").size().reset_index(name="closure_count")
    monthly = monthly.rename(columns={"close_month": "date"})

    # Also compute openings
    openings = biz_df[biz_df["open_date"].notna()].copy()
    openings["open_month"] = openings["open_date"].dt.to_period("M").dt.to_timestamp()
    monthly_open = openings.groupby("open_month").size().reset_index(name="opening_count")
    monthly_open = monthly_open.rename(columns={"open_month": "date"})

    # Merge
    monthly = monthly.merge(monthly_open, on="date", how="outer").fillna(0)
    monthly["net_change"] = monthly["opening_count"] - monthly["closure_count"]
    monthly = monthly.sort_values("date").reset_index(drop=True)

    logger.info(f"Monthly closure/opening rate: {len(monthly)} months")
    return monthly


def merge_all():
    """Main merge entrypoint: build all analysis-ready datasets."""
    biz_df = load_businesses()
    rent_df = load_rent()

    if biz_df.empty:
        logger.error("No business data. Cannot proceed with merge.")
        return

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Attach rent to retail businesses (cross-sectional)
    biz_with_rent = attach_rent_to_businesses(biz_df, rent_df)
    biz_with_rent.to_parquet(PROCESSED_DIR / "businesses_with_rent.parquet", index=False)
    logger.info("Saved businesses_with_rent.parquet")

    # 2. Build person-period from FULL dataset (for time-varying Cox with is_retail covariate)
    all_biz_path = PROCESSED_DIR / "all_businesses.parquet"
    if all_biz_path.exists():
        all_biz_df = pd.read_parquet(all_biz_path)
        all_biz_with_rent = attach_rent_to_businesses(all_biz_df, rent_df)
        person_period = build_person_period(all_biz_with_rent, rent_df)
        if not person_period.empty:
            person_period.to_parquet(PROCESSED_DIR / "person_period.parquet", index=False)
            logger.info(f"Saved person_period.parquet ({len(person_period):,} records from {len(all_biz_df):,} businesses)")
    else:
        # Fallback: build from retail only
        person_period = build_person_period(biz_df, rent_df)
        if not person_period.empty:
            person_period.to_parquet(PROCESSED_DIR / "person_period.parquet", index=False)
            logger.info("Saved person_period.parquet (retail only)")

    # 3. Build monthly closure rate (for Granger causality)
    monthly_rates = build_monthly_closure_rate(biz_df)
    if not monthly_rates.empty:
        monthly_rates.to_parquet(PROCESSED_DIR / "monthly_closure_rate.parquet", index=False)
        logger.info("Saved monthly_closure_rate.parquet")

    logger.info("Merge complete!")


if __name__ == "__main__":
    merge_all()
