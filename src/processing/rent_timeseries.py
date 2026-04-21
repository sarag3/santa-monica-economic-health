"""Build rent and income time series from Census ACS and tech departure data.

Uses annual Census ACS data (rent + income) and tech company departure events
to create economic time series for Santa Monica.
"""

import json

import numpy as np
import pandas as pd
from loguru import logger

from config.settings import RAW_DIR, PROCESSED_DIR, MANUAL_DIR


def load_census_data() -> pd.DataFrame:
    """Load and parse Census ACS rent + income data."""
    records = []

    for filename, dataset_label in [
        ("acs_1yr_rent.json", "acs_1yr"),
        ("acs_5yr_rent.json", "acs_5yr"),
    ]:
        path = RAW_DIR / "census_rent" / filename
        if not path.exists():
            logger.warning(f"Census data not found at {path}")
            continue

        with open(path) as f:
            data = json.load(f)

        for record in data:
            year = record.get("year")
            median_gross_rent = record.get("B25064_001E")
            median_contract_rent = record.get("B25058_001E")
            rent_as_pct_income = record.get("B25071_001E")

            # Census returns -666666666 or similar for missing data
            def parse_value(v):
                if v is None:
                    return np.nan
                try:
                    val = float(v)
                    return val if val > 0 else np.nan
                except (ValueError, TypeError):
                    return np.nan

            # Income/employment fields
            median_hh_income = record.get("B19013_001E")
            median_earnings = record.get("B08121_001E")
            employed = record.get("B23025_003E")
            unemployed = record.get("B23025_005E")

            records.append({
                "year": int(year),
                "date": pd.Timestamp(f"{year}-07-01"),  # Mid-year for annual data
                "median_gross_rent": parse_value(median_gross_rent),
                "median_contract_rent": parse_value(median_contract_rent),
                "rent_pct_income": parse_value(rent_as_pct_income),
                "median_hh_income": parse_value(median_hh_income),
                "median_earnings": parse_value(median_earnings),
                "employed": parse_value(employed),
                "unemployed": parse_value(unemployed),
                "source": dataset_label,
            })

    if not records:
        logger.warning("No Census data loaded")
        return pd.DataFrame()

    df = pd.DataFrame(records)

    # Prefer 1-year estimates; fill gaps with 5-year
    acs_1yr = df[df["source"] == "acs_1yr"].set_index("year")
    acs_5yr = df[df["source"] == "acs_5yr"].set_index("year")

    combined = acs_1yr.copy()
    for year in acs_5yr.index:
        if year not in combined.index:
            combined.loc[year] = acs_5yr.loc[year]

    combined = combined.sort_index().reset_index()
    combined["source"] = "census_combined"

    logger.info(f"Census data: {len(combined)} years, "
                f"{combined['year'].min()}-{combined['year'].max()}")

    income_years = combined["median_hh_income"].dropna()
    if not income_years.empty:
        logger.info(f"  Income data available for {len(income_years)} years")
        latest = combined.dropna(subset=["median_hh_income"]).iloc[-1]
        logger.info(f"  Latest HH income: ${latest['median_hh_income']:,.0f}, "
                    f"earnings: ${latest.get('median_earnings', 0):,.0f}")

    return combined


def build_rent_timeseries_from_census(census_df: pd.DataFrame) -> pd.DataFrame:
    """Build a rent time series from Census annual data.

    Interpolates annual Census data to monthly for use in time series analysis.
    """
    if census_df.empty:
        logger.error("No Census data available")
        return pd.DataFrame()

    # Interpolate annual to monthly
    monthly = census_df.set_index("date")[["median_gross_rent"]].resample("MS").interpolate(
        method="linear"
    )
    monthly = monthly.rename(columns={"median_gross_rent": "median_rent"})
    monthly["source"] = "census_interpolated"

    # Compute derived features
    monthly["yoy_change_pct"] = monthly["median_rent"].pct_change(periods=12) * 100
    monthly["rolling_12m_avg"] = monthly["median_rent"].rolling(window=12, min_periods=6).mean()
    monthly["mom_change_pct"] = monthly["median_rent"].pct_change(periods=1) * 100
    monthly["yoy_acceleration"] = monthly["yoy_change_pct"].diff(periods=12)

    monthly = monthly.reset_index().rename(columns={"index": "date"})

    logger.info(f"Rent time series: {len(monthly)} months")
    if not monthly.empty:
        logger.info(f"  Range: {monthly['date'].min().strftime('%Y-%m')} to "
                    f"{monthly['date'].max().strftime('%Y-%m')}")
        latest = monthly.dropna(subset=["median_rent"]).iloc[-1]
        logger.info(f"  Latest rent: ${latest['median_rent']:.0f}")

    return monthly


def load_tech_departures() -> pd.DataFrame:
    """Load manually curated tech company departure/layoff events."""
    path = MANUAL_DIR / "tech_departures.csv"
    if not path.exists():
        logger.warning(f"Tech departures file not found at {path}")
        return pd.DataFrame()

    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df["estimated_jobs_affected"] = pd.to_numeric(df["estimated_jobs_affected"], errors="coerce")

    logger.info(f"Loaded {len(df)} tech departure events")
    logger.info(f"  Total estimated jobs affected: {df['estimated_jobs_affected'].sum():,.0f}")
    return df


def build_tech_impact_timeseries(departures_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate tech departures into a monthly cumulative job loss time series.

    Uses SM-specific estimates when available, falls back to company-wide numbers.
    Reports both for transparency.
    """
    if departures_df.empty:
        return pd.DataFrame()

    monthly = departures_df.copy()
    monthly["month"] = monthly["date"].dt.to_period("M").dt.to_timestamp()

    # Use SM-specific estimates if available, fall back to company-wide
    has_sm = "estimated_sm_jobs" in monthly.columns and monthly["estimated_sm_jobs"].notna().any()
    jobs_col = "estimated_sm_jobs" if has_sm else "estimated_jobs_affected"

    agg = monthly.groupby("month").agg(
        jobs_lost_month=(jobs_col, "sum"),
        jobs_lost_company_wide=("estimated_jobs_affected", "sum"),
        departures_count=("company", "count"),
        companies=("company", lambda x: ", ".join(x.unique())),
    ).reset_index().rename(columns={"month": "date"})

    agg["cumulative_jobs_lost"] = agg["jobs_lost_month"].cumsum()
    agg["cumulative_company_wide"] = agg["jobs_lost_company_wide"].cumsum()
    agg = agg.sort_values("date").reset_index(drop=True)

    if has_sm:
        total_sm = agg["cumulative_jobs_lost"].iloc[-1]
        total_wide = agg["cumulative_company_wide"].iloc[-1]
        logger.info(f"Tech impact time series: {len(agg)} months with events")
        logger.info(f"  SM-specific estimate: {total_sm:,.0f} jobs lost")
        logger.info(f"  Company-wide total: {total_wide:,.0f} jobs (SM is {total_sm/total_wide:.0%})")
    else:
        logger.info(f"Tech impact time series: {len(agg)} months with events (company-wide numbers)")

    return agg


def build_income_timeseries(census_df: pd.DataFrame) -> pd.DataFrame:
    """Extract income/employment data from Census into its own time series."""
    if census_df.empty:
        return pd.DataFrame()

    income_cols = ["year", "date", "median_hh_income", "median_earnings", "employed", "unemployed"]
    available = [c for c in income_cols if c in census_df.columns]
    income_df = census_df[available].dropna(subset=["median_hh_income"]).copy()

    if income_df.empty:
        logger.warning("No income data available from Census")
        return pd.DataFrame()

    income_df = income_df.sort_values("date").reset_index(drop=True)
    income_df["income_yoy_change_pct"] = income_df["median_hh_income"].pct_change() * 100
    income_df["earnings_yoy_change_pct"] = income_df["median_earnings"].pct_change() * 100

    if "employed" in income_df.columns and "unemployed" in income_df.columns:
        total_labor = income_df["employed"] + income_df["unemployed"]
        income_df["unemployment_rate"] = (income_df["unemployed"] / total_labor) * 100

    logger.info(f"Income time series: {len(income_df)} years")
    return income_df


def build_rent_timeseries() -> pd.DataFrame:
    """Main processing entrypoint: build rent, income, and tech impact time series."""
    census_df = load_census_data()

    # Rent time series (from Census only)
    rent_combined = build_rent_timeseries_from_census(census_df)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if not rent_combined.empty:
        rent_combined.to_parquet(PROCESSED_DIR / "rent_residential.parquet", index=False)
        logger.info("Saved rent_residential.parquet")

    # Income time series (annual from Census)
    income_df = build_income_timeseries(census_df)
    if not income_df.empty:
        income_df.to_parquet(PROCESSED_DIR / "income_timeseries.parquet", index=False)
        logger.info("Saved income_timeseries.parquet")

    # Tech departure impact (from manual CSV)
    departures_df = load_tech_departures()
    if not departures_df.empty:
        tech_impact = build_tech_impact_timeseries(departures_df)
        if not tech_impact.empty:
            tech_impact.to_parquet(PROCESSED_DIR / "tech_departures.parquet", index=False)
            logger.info("Saved tech_departures.parquet")
        departures_df.to_parquet(PROCESSED_DIR / "tech_departures_raw.parquet", index=False)

    return rent_combined


if __name__ == "__main__":
    build_rent_timeseries()
