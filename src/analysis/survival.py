"""Survival analysis of Santa Monica retail businesses.

Implements Kaplan-Meier estimation, Cox Proportional Hazards models,
time-varying Cox models, and parametric AFT models using the lifelines library.
"""

import pandas as pd
import numpy as np
from lifelines import (
    KaplanMeierFitter,
    CoxPHFitter,
    CoxTimeVaryingFitter,
    WeibullAFTFitter,
    LogNormalAFTFitter,
    LogLogisticAFTFitter,
)
from lifelines.statistics import logrank_test, multivariate_logrank_test
from loguru import logger

from config.settings import PROCESSED_DIR


def load_data():
    """Load all analysis-ready datasets."""
    datasets = {}

    biz_path = PROCESSED_DIR / "businesses_with_rent.parquet"
    if biz_path.exists():
        datasets["businesses"] = pd.read_parquet(biz_path)
        logger.info(f"Loaded {len(datasets['businesses'])} businesses")

    pp_path = PROCESSED_DIR / "person_period.parquet"
    if pp_path.exists():
        datasets["person_period"] = pd.read_parquet(pp_path)
        logger.info(f"Loaded {len(datasets['person_period'])} person-period records")

    return datasets


# ---------------------------------------------------------------------------
# Kaplan-Meier Analysis
# ---------------------------------------------------------------------------

def kaplan_meier_overall(df: pd.DataFrame) -> KaplanMeierFitter:
    """Fit overall Kaplan-Meier survival curve for all businesses."""
    kmf = KaplanMeierFitter()
    kmf.fit(
        durations=df["duration_months"],
        event_observed=df["event_observed"],
        label="All Santa Monica Businesses",
    )

    logger.info("Kaplan-Meier Overall Survival Estimates:")
    for t in [12, 36, 60, 120]:
        if t <= df["duration_months"].max():
            surv = kmf.predict(t)
            logger.info(f"  {t//12}-year survival: {surv:.1%}")

    median = kmf.median_survival_time_
    logger.info(f"  Median survival time: {median:.1f} months ({median/12:.1f} years)")

    return kmf


def kaplan_meier_stratified(
    df: pd.DataFrame,
    group_col: str,
    label: str = "Group",
) -> dict[str, KaplanMeierFitter]:
    """Fit Kaplan-Meier curves stratified by a categorical variable.

    When >2 groups, applies Bonferroni correction to pairwise log-rank tests
    and reports multivariate log-rank test.

    Returns dict of group_name -> fitted KaplanMeierFitter.
    """
    groups = df[group_col].dropna().unique()
    fitters = {}

    logger.info(f"\nKaplan-Meier Stratified by {label} ({len(groups)} groups):")

    for group in sorted(groups):
        mask = df[group_col] == group
        group_df = df[mask]

        if len(group_df) < 10:
            logger.debug(f"  Skipping {group} (n={len(group_df)}, too small)")
            continue

        kmf = KaplanMeierFitter()
        kmf.fit(
            durations=group_df["duration_months"],
            event_observed=group_df["event_observed"],
            label=str(group),
        )
        fitters[str(group)] = kmf

        median = kmf.median_survival_time_
        logger.info(f"  {group}: n={len(group_df)}, median survival={median:.1f} months")

    # Multivariate log-rank test across all groups
    valid_groups = list(fitters.keys())
    if len(valid_groups) >= 2:
        valid_mask = df[group_col].isin(valid_groups) & df[group_col].notna()
        valid_df = df[valid_mask]

        try:
            mv_result = multivariate_logrank_test(
                valid_df["duration_months"],
                valid_df[group_col],
                valid_df["event_observed"],
            )
            logger.info(f"\n  Multivariate log-rank test: p={mv_result.p_value:.4f}")
            if mv_result.p_value < 0.05:
                logger.info("  -> Groups differ significantly in survival")
            else:
                logger.info("  -> No significant difference between groups")
        except Exception as e:
            logger.warning(f"  Multivariate log-rank test failed: {e}")

        # Pairwise tests with Bonferroni correction
        if len(valid_groups) > 2:
            n_comparisons = len(valid_groups) * (len(valid_groups) - 1) // 2
            bonferroni_alpha = 0.05 / n_comparisons
            logger.info(f"\n  Pairwise log-rank tests (Bonferroni α={bonferroni_alpha:.4f} "
                        f"for {n_comparisons} comparisons):")
            for i, g1 in enumerate(valid_groups):
                for g2 in valid_groups[i + 1:]:
                    df1 = df[df[group_col] == g1]
                    df2 = df[df[group_col] == g2]
                    try:
                        result = logrank_test(
                            df1["duration_months"], df2["duration_months"],
                            df1["event_observed"], df2["event_observed"],
                        )
                        sig = "SIG" if result.p_value < bonferroni_alpha else "ns"
                        logger.info(f"    {g1} vs {g2}: p={result.p_value:.4f} [{sig}]")
                    except Exception:
                        pass

    return fitters


def kaplan_meier_montana_vs_rest(df: pd.DataFrame) -> dict[str, KaplanMeierFitter]:
    """Compare survival on Montana Ave vs rest of Santa Monica."""
    if "is_montana_ave" not in df.columns:
        logger.warning("No Montana Ave flag in data")
        return {}

    df = df.copy()
    df["location"] = df["is_montana_ave"].map({True: "Montana Ave", False: "Rest of Santa Monica"})
    fitters = kaplan_meier_stratified(df, "location", "Location")

    # Log-rank test
    montana = df[df["is_montana_ave"]]
    rest = df[~df["is_montana_ave"]]

    if len(montana) >= 10 and len(rest) >= 10:
        result = logrank_test(
            montana["duration_months"], rest["duration_months"],
            montana["event_observed"], rest["event_observed"],
        )
        logger.info(f"  Log-rank test (Montana vs Rest): p={result.p_value:.4f}")
        if result.p_value < 0.05:
            logger.info("  -> Statistically significant difference in survival")

    return fitters


def kaplan_meier_by_cohort(df: pd.DataFrame, year_bins: list[int] = None) -> dict:
    """Compare survival by opening year cohort.

    This reveals whether businesses opened in certain eras have different survival.
    """
    if "open_date" not in df.columns:
        return {}

    df = df.copy()
    df["open_year"] = df["open_date"].dt.year

    # Filter to 2000+ for cleaner analysis
    df = df[df["open_year"] >= 2000]

    if year_bins is None:
        year_bins = [1999, 2007, 2012, 2017, 2030]

    labels = [f"{year_bins[i]+1}-{year_bins[i+1]}" for i in range(len(year_bins) - 1)]
    df["cohort"] = pd.cut(df["open_year"], bins=year_bins, labels=labels, right=True)

    return kaplan_meier_stratified(df, "cohort", "Opening Cohort")


def kaplan_meier_by_rent_era(df: pd.DataFrame) -> dict:
    """Compare survival by rent environment at time of opening.

    Splits businesses into those that opened during high-rent vs low-rent periods.
    """
    if "rent_at_open" not in df.columns or df["rent_at_open"].isna().all():
        logger.warning("No rent_at_open data available")
        return {}

    df = df.copy()
    median_rent = df["rent_at_open"].median()
    df["rent_era"] = df["rent_at_open"].apply(
        lambda r: f"High rent (>${median_rent:.0f})" if r > median_rent
        else f"Low rent (<=${median_rent:.0f})"
    )

    return kaplan_meier_stratified(df, "rent_era", "Rent at Opening")


# ---------------------------------------------------------------------------
# Cox Proportional Hazards
# ---------------------------------------------------------------------------

def cox_ph_model(df: pd.DataFrame) -> dict:
    """Fit Cox Proportional Hazards model with PH assumption enforcement.

    If PH assumption is violated for any covariate, attempts a stratified Cox
    model (stratifying by the violating variable) and reports the violation.

    Returns a dict with:
    - "model": the fitted CoxPHFitter
    - "ph_satisfied": bool
    - "ph_violating_covariates": list of violating covariate names
    - "stratified_model": CoxPHFitter stratified by violating variable (if applicable)
    """
    covariates = ["duration_months", "event_observed"]
    optional_covariates = [
        "rent_at_open", "rent_change_pct", "is_montana_ave",
        "high_rent_entry",
    ]

    available = [c for c in optional_covariates if c in df.columns and df[c].notna().sum() > 50]
    if not available:
        logger.warning("Not enough covariates available for Cox model")
        return None

    model_df = df[covariates + available].dropna()

    for col in model_df.columns:
        if model_df[col].dtype == bool:
            model_df[col] = model_df[col].astype(int)

    if len(model_df) < 50:
        logger.warning(f"Only {len(model_df)} complete cases — too few for Cox model")
        return None

    logger.info(f"\nCox PH Model (n={len(model_df)}, covariates: {available}):")

    cph = CoxPHFitter()
    cph.fit(model_df, duration_col="duration_months", event_col="event_observed")
    cph.print_summary()

    # Check proportional hazards assumption
    logger.info("\nChecking proportional hazards assumption...")
    ph_satisfied = True
    violating_covariates = []

    try:
        ph_results = cph.check_assumptions(model_df, show_plots=False)
        if ph_results:
            ph_satisfied = False
            for covariate, _ in ph_results:
                violating_covariates.append(covariate)
            logger.warning(f"  PH ASSUMPTION VIOLATED for: {violating_covariates}")
            logger.warning("  Cox PH hazard ratios for these covariates are averaged over time "
                          "and may be misleading. Consider the AFT model results instead.")
        else:
            logger.info("  PH assumption satisfied for all covariates")
    except Exception as e:
        logger.warning(f"  PH assumption check raised exception: {e}")
        logger.info("  Treating as potentially violated — check AFT model results")

    result = {
        "model": cph,
        "ph_satisfied": ph_satisfied,
        "ph_violating_covariates": violating_covariates,
        "stratified_model": None,
    }

    # If PH violated for a binary covariate, try stratified Cox
    if not ph_satisfied:
        binary_violators = [c for c in violating_covariates
                           if c in model_df.columns and model_df[c].nunique() <= 5]
        if binary_violators:
            strata_col = binary_violators[0]
            logger.info(f"\n  Fitting stratified Cox model (stratifying by {strata_col})...")
            try:
                strat_covs = [c for c in available if c != strata_col]
                if strat_covs:
                    cph_strat = CoxPHFitter()
                    cph_strat.fit(
                        model_df,
                        duration_col="duration_months",
                        event_col="event_observed",
                        strata=[strata_col],
                    )
                    cph_strat.print_summary()
                    result["stratified_model"] = cph_strat
                    logger.info(f"  Stratified model fitted successfully (strata={strata_col})")
            except Exception as e:
                logger.warning(f"  Stratified Cox failed: {e}")

    return result


def cox_time_varying(pp_df: pd.DataFrame) -> CoxTimeVaryingFitter | None:
    """Fit Cox model with rent as a time-varying covariate.

    Uses person-period format where each business-year gets the
    rent level for that specific year.
    """
    required_cols = ["business_id", "start", "stop", "event", "rent_level"]
    missing = [c for c in required_cols if c not in pp_df.columns]
    if missing:
        logger.warning(f"Missing columns for time-varying Cox: {missing}")
        return None

    # Prepare data
    model_df = pp_df[["business_id", "start", "stop", "event", "rent_level"]].dropna()

    # Add optional covariates
    for col in ["rent_yoy_change", "is_montana_ave", "is_retail"]:
        if col in pp_df.columns:
            model_df[col] = pp_df[col]

    model_df = model_df.dropna()

    # Convert booleans
    for col in model_df.columns:
        if model_df[col].dtype == bool:
            model_df[col] = model_df[col].astype(int)

    if len(model_df) < 100:
        logger.warning(f"Only {len(model_df)} person-period records — too few")
        return None

    logger.info(f"\nTime-Varying Cox Model (n={len(model_df)} person-periods):")

    ctv = CoxTimeVaryingFitter()
    ctv.fit(
        model_df,
        id_col="business_id",
        event_col="event",
        start_col="start",
        stop_col="stop",
        show_progress=True,
    )

    ctv.print_summary()
    return ctv


# ---------------------------------------------------------------------------
# Parametric AFT Models
# ---------------------------------------------------------------------------

def parametric_aft_models(df: pd.DataFrame) -> dict:
    """Fit parametric AFT models for comparison.

    AFT models are an alternative to Cox PH — they model whether covariates
    accelerate or decelerate time-to-failure rather than hazard ratios.
    """
    covariates = []
    for col in ["rent_at_open", "is_montana_ave", "high_rent_entry"]:
        if col in df.columns and df[col].notna().sum() > 50:
            covariates.append(col)

    if not covariates:
        logger.warning("Not enough covariates for AFT models")
        return {}

    model_df = df[["duration_months", "event_observed"] + covariates].dropna()
    for col in model_df.columns:
        if model_df[col].dtype == bool:
            model_df[col] = model_df[col].astype(int)

    if len(model_df) < 50:
        return {}

    results = {}
    fitters = {
        "Weibull": WeibullAFTFitter(),
        "LogNormal": LogNormalAFTFitter(),
        "LogLogistic": LogLogisticAFTFitter(),
    }

    logger.info(f"\nParametric AFT Models (n={len(model_df)}):")

    for name, fitter in fitters.items():
        try:
            fitter.fit(
                model_df,
                duration_col="duration_months",
                event_col="event_observed",
            )
            results[name] = fitter
            logger.info(f"\n{name} AFT Model (AIC={fitter.AIC_:.1f}, BIC={fitter.BIC_:.1f}):")
            fitter.print_summary()
        except Exception as e:
            logger.warning(f"  {name} AFT failed: {e}")

    # Compare AIC/BIC
    if results:
        logger.info("\nModel Comparison:")
        for name, fitter in sorted(results.items(), key=lambda x: x[1].AIC_):
            logger.info(f"  {name}: AIC={fitter.AIC_:.1f}, BIC={fitter.BIC_:.1f}")

    return results


# ---------------------------------------------------------------------------
# Main Analysis Runner
# ---------------------------------------------------------------------------

def run_survival_analysis():
    """Run the full survival analysis pipeline."""
    data = load_data()

    if "businesses" not in data:
        logger.error("No business data loaded. Run processing pipeline first.")
        return

    df = data["businesses"]

    # Filter to businesses opened 2000+ and cap duration at 240 months (20 years)
    if "open_date" in df.columns:
        df = df[df["open_date"].dt.year >= 2000].copy()
    df["duration_months"] = df["duration_months"].clip(upper=240)
    logger.info(f"Filtered to {len(df)} businesses (opened 2000+, capped at 20yr)")

    results = {}

    # 1. Kaplan-Meier: Overall
    logger.info("=" * 60)
    logger.info("1. KAPLAN-MEIER: OVERALL SURVIVAL")
    logger.info("=" * 60)
    results["km_overall"] = kaplan_meier_overall(df)

    # 2. Kaplan-Meier: Montana Ave vs Rest
    logger.info("\n" + "=" * 60)
    logger.info("2. KAPLAN-MEIER: MONTANA AVE vs REST OF SANTA MONICA")
    logger.info("=" * 60)
    results["km_montana"] = kaplan_meier_montana_vs_rest(df)

    # 3. Kaplan-Meier: By cohort
    logger.info("\n" + "=" * 60)
    logger.info("3. KAPLAN-MEIER: BY OPENING YEAR COHORT")
    logger.info("=" * 60)
    results["km_cohort"] = kaplan_meier_by_cohort(df)

    # 4. Kaplan-Meier: By rent era
    logger.info("\n" + "=" * 60)
    logger.info("4. KAPLAN-MEIER: BY RENT ENVIRONMENT AT OPENING")
    logger.info("=" * 60)
    results["km_rent_era"] = kaplan_meier_by_rent_era(df)

    # 5. Cox PH Model (with PH assumption enforcement)
    logger.info("\n" + "=" * 60)
    logger.info("5. COX PROPORTIONAL HAZARDS MODEL")
    logger.info("=" * 60)
    cox_result = cox_ph_model(df)
    if cox_result:
        results["cox_ph"] = cox_result.get("model")
        results["cox_ph_meta"] = cox_result
    else:
        results["cox_ph"] = None

    # 6. Time-Varying Cox
    if "person_period" in data:
        logger.info("\n" + "=" * 60)
        logger.info("6. TIME-VARYING COX MODEL (RENT AS TIME-VARYING COVARIATE)")
        logger.info("=" * 60)
        results["cox_tv"] = cox_time_varying(data["person_period"])

    # 7. Parametric AFT Models
    logger.info("\n" + "=" * 60)
    logger.info("7. PARAMETRIC AFT MODELS")
    logger.info("=" * 60)
    results["aft"] = parametric_aft_models(df)

    logger.info("\n" + "=" * 60)
    logger.info("SURVIVAL ANALYSIS COMPLETE")
    logger.info("=" * 60)

    return results


if __name__ == "__main__":
    run_survival_analysis()
