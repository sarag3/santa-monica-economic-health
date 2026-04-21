"""Correlation and time series analysis: rent, income, tech departures vs closures.

Investigates the temporal relationships between Santa Monica's economic indicators
and retail attrition:
- Granger causality: does rent/income predict closures, or vice versa?
- Cross-correlation: at what lag are the series most correlated?
- Structural breaks: when did the decline accelerate?
- Tech departure impact: do layoff events precede spikes in closures/rent drops?
"""

import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.tsa.stattools import grangercausalitytests, adfuller
from loguru import logger

from config.settings import PROCESSED_DIR


def load_data():
    """Load monthly closure rate, rent, income, and tech departure data."""
    closure_path = PROCESSED_DIR / "monthly_closure_rate.parquet"
    rent_path = PROCESSED_DIR / "rent_residential.parquet"
    income_path = PROCESSED_DIR / "income_timeseries.parquet"
    tech_path = PROCESSED_DIR / "tech_departures.parquet"

    closures = pd.read_parquet(closure_path) if closure_path.exists() else pd.DataFrame()
    rent = pd.read_parquet(rent_path) if rent_path.exists() else pd.DataFrame()
    income = pd.read_parquet(income_path) if income_path.exists() else pd.DataFrame()
    tech = pd.read_parquet(tech_path) if tech_path.exists() else pd.DataFrame()

    if closures.empty:
        logger.error("No monthly closure data found")
    if rent.empty:
        logger.error("No rent data found")
    if income.empty:
        logger.warning("No income data found — income analysis will be skipped")
    if tech.empty:
        logger.warning("No tech departure data found — tech impact analysis will be skipped")

    return closures, rent, income, tech


def merge_monthly_series(closures: pd.DataFrame, rent: pd.DataFrame) -> pd.DataFrame:
    """Merge closure rates and rent into a single monthly DataFrame."""
    if closures.empty or rent.empty:
        return pd.DataFrame()

    closures["date"] = pd.to_datetime(closures["date"])
    rent["date"] = pd.to_datetime(rent["date"])

    merged = rent.merge(closures, on="date", how="outer")
    merged = merged.sort_values("date").set_index("date")

    # Fill missing closure months with 0 (no closures that month)
    merged["closure_count"] = merged["closure_count"].fillna(0)
    merged["opening_count"] = merged["opening_count"].fillna(0)
    merged["net_change"] = merged["net_change"].fillna(0)

    # Forward-fill rent for months without rent data
    merged["median_rent"] = merged["median_rent"].interpolate(method="linear")

    # Drop rows with no rent data at all
    merged = merged.dropna(subset=["median_rent"])

    logger.info(f"Merged monthly series: {len(merged)} months")
    return merged


def test_stationarity(series: pd.Series, name: str) -> dict:
    """Run Augmented Dickey-Fuller test for stationarity."""
    clean = series.dropna()
    if len(clean) < 20:
        logger.warning(f"Too few observations for ADF test on {name}")
        return {"stationary": None}

    result = adfuller(clean, autolag="AIC")
    adf_stat, p_value, lags, nobs = result[0], result[1], result[2], result[3]

    is_stationary = p_value < 0.05
    logger.info(f"ADF test for {name}: stat={adf_stat:.3f}, p={p_value:.4f}, "
                f"lags={lags} -> {'stationary' if is_stationary else 'NON-STATIONARY'}")

    return {
        "adf_statistic": adf_stat,
        "p_value": p_value,
        "lags": lags,
        "n_obs": nobs,
        "stationary": is_stationary,
    }


def _apply_bh_correction(p_values: list[float]) -> list[float]:
    """Apply Benjamini-Hochberg correction for multiple comparisons.

    Returns adjusted p-values (FDR-corrected).
    """
    n = len(p_values)
    if n == 0:
        return []

    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * n

    prev_adj = 1.0
    for rank_minus_1 in range(n - 1, -1, -1):
        orig_idx, p = indexed[rank_minus_1]
        rank = rank_minus_1 + 1
        adj_p = min(prev_adj, p * n / rank)
        adjusted[orig_idx] = adj_p
        prev_adj = adj_p

    return adjusted


def granger_causality(
    merged: pd.DataFrame,
    max_lag: int = 12,
) -> dict:
    """Test Granger causality between rent and closure rates.

    Tests both directions:
    1. Does rent Granger-cause closures? (rent changes predict future closures)
    2. Do closures Granger-cause rent changes? (closures predict future rent drops)

    IMPORTANT CAVEAT: The rent series is linearly interpolated from ~10 annual
    Census observations to monthly. This introduces artificial autocorrelation
    that can inflate Granger test significance. Results on monthly interpolated
    data should be treated as exploratory. The annual-frequency test below
    is more reliable but has very few observations.
    """
    if merged.empty:
        return {}

    results = {}

    # Ensure stationarity — use first differences if needed
    rent_stat = test_stationarity(merged["median_rent"], "Median Rent")
    closure_stat = test_stationarity(merged["closure_count"], "Closure Count")

    # Use first differences for non-stationary series
    df = merged[["median_rent", "closure_count"]].copy()

    if not rent_stat.get("stationary", True):
        df["median_rent"] = df["median_rent"].diff()
        logger.info("Using first-differenced rent (original was non-stationary)")

    if not closure_stat.get("stationary", True):
        df["closure_count"] = df["closure_count"].diff()
        logger.info("Using first-differenced closures (original was non-stationary)")

    df = df.dropna()

    if len(df) < max_lag * 3:
        logger.warning(f"Too few observations ({len(df)}) for Granger causality with {max_lag} lags")
        max_lag = max(2, len(df) // 3)

    logger.warning("NOTE: Rent data is interpolated from annual Census observations. "
                    "Monthly Granger results may be inflated by artificial autocorrelation.")

    # Direction 1: Rent -> Closures
    logger.info(f"\nGranger Causality: Rent -> Closures (max lag = {max_lag})")
    try:
        gc_rent_to_closures = grangercausalitytests(
            df[["closure_count", "median_rent"]],  # [y, x] format
            maxlag=max_lag,
            verbose=True,
        )
        results["rent_causes_closures"] = gc_rent_to_closures
    except Exception as e:
        logger.warning(f"Granger test (rent->closures) failed: {e}")

    # Direction 2: Closures -> Rent
    logger.info(f"\nGranger Causality: Closures -> Rent (max lag = {max_lag})")
    try:
        gc_closures_to_rent = grangercausalitytests(
            df[["median_rent", "closure_count"]],
            maxlag=max_lag,
            verbose=True,
        )
        results["closures_cause_rent"] = gc_closures_to_rent
    except Exception as e:
        logger.warning(f"Granger test (closures->rent) failed: {e}")

    # Summarize with BH correction across all tested lags
    logger.info("\nGranger Causality Summary (with Benjamini-Hochberg correction):")
    bh_summaries = {}
    for direction, gc_result in list(results.items()):
        if gc_result:
            # Collect all p-values across lags
            raw_p_values = [gc_result[lag][0]["ssr_ftest"][1] for lag in gc_result]
            adjusted_p_values = _apply_bh_correction(raw_p_values)
            lags = list(gc_result.keys())

            min_raw_p = min(raw_p_values)
            min_adj_p = min(adjusted_p_values)
            best_lag_idx = raw_p_values.index(min_raw_p)
            best_lag = lags[best_lag_idx]

            logger.info(f"  {direction}:")
            logger.info(f"    Best lag={best_lag}, raw p={min_raw_p:.4f}, "
                        f"BH-adjusted p={adjusted_p_values[best_lag_idx]:.4f}")
            if min_adj_p < 0.05:
                logger.info(f"    -> SIGNIFICANT after BH correction")
            elif min_raw_p < 0.05:
                logger.info(f"    -> Was significant (raw p<0.05) but NOT after "
                            f"BH correction for {len(lags)} lags tested")
            else:
                logger.info(f"    -> Not significant")

            bh_summaries[f"{direction}_bh_adjusted"] = {
                "best_lag": best_lag,
                "raw_p": min_raw_p,
                "adjusted_p": adjusted_p_values[best_lag_idx],
                "significant_after_correction": min_adj_p < 0.05,
                "n_lags_tested": len(lags),
            }

    results.update(bh_summaries)
    return results


def granger_causality_annual(
    closures_df: pd.DataFrame,
    rent_df: pd.DataFrame,
    max_lag: int = 3,
) -> dict:
    """Run Granger causality on annual data (no interpolation artifacts).

    More statistically valid than monthly test since rent data is natively annual.
    Trade-off: very few observations (~10 years) limits power.
    """
    if closures_df.empty or rent_df.empty:
        return {}

    closures_df = closures_df.copy()
    rent_df = rent_df.copy()
    closures_df["date"] = pd.to_datetime(closures_df["date"])
    rent_df["date"] = pd.to_datetime(rent_df["date"])

    # Aggregate closures to annual
    closures_df["year"] = closures_df["date"].dt.year
    annual_closures = closures_df.groupby("year")["closure_count"].sum().reset_index()

    # Get annual rent (original Census data, not interpolated)
    rent_df["year"] = rent_df["date"].dt.year
    annual_rent = rent_df.groupby("year")["median_rent"].mean().reset_index()

    merged = annual_closures.merge(annual_rent, on="year", how="inner").sort_values("year")
    merged = merged.dropna()

    if len(merged) < max_lag + 3:
        logger.warning(f"Only {len(merged)} annual observations — too few for annual Granger test")
        return {"skipped": True, "reason": f"Only {len(merged)} annual observations"}

    logger.info(f"\nAnnual Granger Causality (n={len(merged)} years, max_lag={max_lag}):")
    logger.info("  (Using native annual data — no interpolation artifacts)")

    results = {}
    df = merged[["median_rent", "closure_count"]].copy()

    # Check stationarity and difference if needed
    for col in ["median_rent", "closure_count"]:
        stat = test_stationarity(df[col], f"Annual {col}")
        if not stat.get("stationary", True):
            df[col] = df[col].diff()
            logger.info(f"  First-differenced annual {col}")

    df = df.dropna()

    if len(df) < max_lag + 3:
        logger.warning("Too few observations after differencing")
        return {"skipped": True, "reason": "Too few observations after differencing"}

    for direction, cols in [
        ("rent_causes_closures", ["closure_count", "median_rent"]),
        ("closures_cause_rent", ["median_rent", "closure_count"]),
    ]:
        try:
            gc = grangercausalitytests(df[cols], maxlag=max_lag, verbose=False)
            p_values = [gc[lag][0]["ssr_ftest"][1] for lag in gc]
            adjusted = _apply_bh_correction(p_values)
            best_idx = p_values.index(min(p_values))

            results[direction] = {
                "best_lag": list(gc.keys())[best_idx],
                "raw_p": min(p_values),
                "adjusted_p": adjusted[best_idx],
                "significant": adjusted[best_idx] < 0.05,
                "n_obs": len(df),
            }
            logger.info(f"  {direction}: lag={results[direction]['best_lag']}, "
                        f"raw p={results[direction]['raw_p']:.4f}, "
                        f"BH-adj p={results[direction]['adjusted_p']:.4f}")
        except Exception as e:
            logger.warning(f"  Annual Granger ({direction}) failed: {e}")

    return results


def cross_correlation(merged: pd.DataFrame, max_lag: int = 24) -> pd.DataFrame:
    """Compute cross-correlation between rent and closure rates at various lags.

    Positive lag = rent leads closures (rent change now predicts closures later)
    Negative lag = closures lead rent (closures now predict rent change later)
    """
    if merged.empty:
        return pd.DataFrame()

    rent = merged["median_rent"].dropna()
    closures = merged["closure_count"].dropna()

    # Align
    common_idx = rent.index.intersection(closures.index)
    rent = rent.loc[common_idx]
    closures = closures.loc[common_idx]

    if len(rent) < max_lag * 2:
        max_lag = len(rent) // 2

    results = []
    for lag in range(-max_lag, max_lag + 1):
        if lag > 0:
            r_shifted = rent.iloc[:-lag] if lag < len(rent) else pd.Series()
            c_shifted = closures.iloc[lag:]
        elif lag < 0:
            r_shifted = rent.iloc[-lag:]
            c_shifted = closures.iloc[:lag]
        else:
            r_shifted = rent
            c_shifted = closures

        if len(r_shifted) < 10:
            continue

        corr, p_value = stats.pearsonr(r_shifted.values, c_shifted.values)
        results.append({
            "lag_months": lag,
            "correlation": corr,
            "p_value": p_value,
            "significant": p_value < 0.05,
        })

    result_df = pd.DataFrame(results)

    if not result_df.empty:
        peak = result_df.loc[result_df["correlation"].abs().idxmax()]
        logger.info(f"\nCross-correlation peak: lag={peak['lag_months']:.0f} months, "
                    f"r={peak['correlation']:.3f}, p={peak['p_value']:.4f}")
        if peak["lag_months"] > 0:
            logger.info("  -> Rent changes LEAD closures")
        elif peak["lag_months"] < 0:
            logger.info("  -> Closures LEAD rent changes")
        else:
            logger.info("  -> Contemporaneous relationship")

    return result_df


def detect_structural_breaks(merged: pd.DataFrame) -> dict:
    """Detect structural breaks in closure rates and rent trends.

    Uses a simple rolling-window approach to identify when the closure rate
    or rent trend shifted significantly. More sophisticated methods (Bai-Perron,
    CUSUM) could be added later.
    """
    if merged.empty:
        return {}

    results = {}

    # Rolling closure rate — compare first half vs second half of each window
    if "closure_count" in merged.columns:
        closures = merged["closure_count"].rolling(window=12).mean().dropna()
        if len(closures) > 24:
            # Find the point of maximum change in rolling average
            changes = closures.diff(periods=12).dropna()
            if not changes.empty:
                max_increase_date = changes.idxmax()
                max_decrease_date = changes.idxmin()

                results["closure_acceleration"] = {
                    "max_increase": {
                        "date": str(max_increase_date),
                        "change": float(changes.loc[max_increase_date]),
                    },
                    "max_decrease": {
                        "date": str(max_decrease_date),
                        "change": float(changes.loc[max_decrease_date]),
                    },
                }

                logger.info(f"\nStructural Break Detection:")
                logger.info(f"  Closure rate accelerated most around: {max_increase_date}")
                logger.info(f"  Closure rate decelerated most around: {max_decrease_date}")

    # Rent trend breaks
    if "median_rent" in merged.columns:
        rent = merged["median_rent"].rolling(window=12).mean().dropna()
        if len(rent) > 24:
            yoy = rent.pct_change(periods=12).dropna()
            if not yoy.empty:
                max_drop_date = yoy.idxmin()
                max_rise_date = yoy.idxmax()

                results["rent_breaks"] = {
                    "max_drop": {
                        "date": str(max_drop_date),
                        "yoy_change": float(yoy.loc[max_drop_date]) * 100,
                    },
                    "max_rise": {
                        "date": str(max_rise_date),
                        "yoy_change": float(yoy.loc[max_rise_date]) * 100,
                    },
                }

                logger.info(f"  Rent dropped most (YoY) around: {max_drop_date} "
                            f"({yoy.loc[max_drop_date]*100:.1f}%)")
                logger.info(f"  Rent rose most (YoY) around: {max_rise_date} "
                            f"({yoy.loc[max_rise_date]*100:.1f}%)")

    return results


def analyze_tech_departure_impact(
    merged: pd.DataFrame,
    tech_df: pd.DataFrame,
    income_df: pd.DataFrame,
) -> dict:
    """Analyze the impact of tech company departures on closures and rent.

    Examines whether layoff/departure events precede:
    - Spikes in retail closures
    - Drops in rent
    - Changes in local income
    """
    results = {}

    if tech_df.empty:
        logger.info("No tech departure data — skipping tech impact analysis")
        return results

    logger.info(f"\nTech Departure Timeline:")
    tech_df = tech_df.sort_values("date")
    for _, row in tech_df.iterrows():
        logger.info(f"  {row['date'].strftime('%Y-%m')}: {row.get('companies', 'unknown')} "
                    f"({row['jobs_lost_month']:,.0f} jobs)")
    logger.info(f"  Cumulative: {tech_df['cumulative_jobs_lost'].iloc[-1]:,.0f} jobs lost")

    # Compare closure rates before/after major tech departure waves
    # FIXED: Exclude COVID period (Mar 2020 - Jun 2021) to avoid confounding.
    # COVID caused mass closures unrelated to tech exodus. Using 2018-2019 as
    # clean pre-period and 2023-2025 as clean post-period (2020-2022 contaminated
    # by COVID effects and transition).
    if not merged.empty and "closure_count" in merged.columns:
        # Clean comparison: pre-COVID pre-tech vs post-COVID post-tech
        pre_tech = merged.loc["2018":"2019", "closure_count"].mean()
        post_tech = merged.loc["2023":"2025", "closure_count"].mean()

        # Also compute the contaminated version for transparency
        pre_tech_with_covid = merged.loc["2018":"2021", "closure_count"].mean()
        post_tech_early = merged.loc["2022":"2025", "closure_count"].mean()

        if pd.notna(pre_tech) and pd.notna(post_tech) and pre_tech > 0:
            change_pct = ((post_tech - pre_tech) / pre_tech) * 100
            results["closure_rate_change"] = {
                "pre_tech_exodus_avg_monthly_closures": float(pre_tech),
                "pre_period": "2018-2019 (pre-COVID, pre-tech exodus)",
                "post_tech_exodus_avg_monthly_closures": float(post_tech),
                "post_period": "2023-2025 (post-COVID, post-tech exodus)",
                "change_pct": float(change_pct),
            }
            logger.info(f"\nClosure rate change around tech exodus (COVID-excluded):")
            logger.info(f"  Pre (2018-2019, clean baseline): {pre_tech:.1f} closures/month")
            logger.info(f"  Post (2023-2025, post-exodus):   {post_tech:.1f} closures/month")
            logger.info(f"  Change: {change_pct:+.1f}%")

        if pd.notna(pre_tech_with_covid) and pd.notna(post_tech_early):
            naive_pct = ((post_tech_early - pre_tech_with_covid) / pre_tech_with_covid) * 100
            logger.info(f"\n  For comparison, naive 2018-2021 vs 2022-2025:")
            logger.info(f"  Pre (with COVID): {pre_tech_with_covid:.1f}/month, "
                        f"Post: {post_tech_early:.1f}/month = {naive_pct:+.1f}%")
            logger.info(f"  (Naive comparison is confounded by COVID closures in pre-period)")

    # Income trajectory
    if not income_df.empty and "median_hh_income" in income_df.columns:
        income_df = income_df.sort_values("date")
        logger.info(f"\nIncome trajectory (Santa Monica):")
        for _, row in income_df.iterrows():
            yr = row.get("year", row["date"].year)
            inc = row["median_hh_income"]
            earn = row.get("median_earnings", None)
            yoy = row.get("income_yoy_change_pct", None)
            parts = [f"  {yr}: HH Income=${inc:,.0f}"]
            if pd.notna(earn):
                parts.append(f"Earnings=${earn:,.0f}")
            if pd.notna(yoy):
                parts.append(f"YoY={yoy:+.1f}%")
            logger.info(", ".join(parts))

        results["income_trajectory"] = income_df[
            ["year", "median_hh_income", "median_earnings", "income_yoy_change_pct"]
        ].to_dict(orient="records")

    return results


def run_correlation_analysis():
    """Run the full correlation/time series analysis pipeline."""
    closures, rent, income, tech = load_data()
    merged = merge_monthly_series(closures, rent)

    if merged.empty:
        logger.error("Cannot run correlation analysis — no merged data")
        return

    results = {}

    # 1. Granger causality (monthly — interpolated, treat as exploratory)
    logger.info("=" * 60)
    logger.info("1. GRANGER CAUSALITY TESTS (MONTHLY — EXPLORATORY)")
    logger.info("=" * 60)
    results["granger"] = granger_causality(merged)

    # 1b. Granger causality on annual data (no interpolation artifacts)
    logger.info("\n" + "=" * 60)
    logger.info("1b. GRANGER CAUSALITY TESTS (ANNUAL — NO INTERPOLATION)")
    logger.info("=" * 60)
    results["granger_annual"] = granger_causality_annual(closures, rent)

    # 2. Cross-correlation
    logger.info("\n" + "=" * 60)
    logger.info("2. CROSS-CORRELATION ANALYSIS")
    logger.info("=" * 60)
    results["cross_corr"] = cross_correlation(merged)

    # 3. Structural breaks
    logger.info("\n" + "=" * 60)
    logger.info("3. STRUCTURAL BREAK DETECTION")
    logger.info("=" * 60)
    results["breaks"] = detect_structural_breaks(merged)

    # 4. Tech departure impact
    logger.info("\n" + "=" * 60)
    logger.info("4. TECH DEPARTURE IMPACT ANALYSIS")
    logger.info("=" * 60)
    results["tech_impact"] = analyze_tech_departure_impact(merged, tech, income)

    logger.info("\n" + "=" * 60)
    logger.info("CORRELATION ANALYSIS COMPLETE")
    logger.info("=" * 60)

    return results


if __name__ == "__main__":
    run_correlation_analysis()
