"""Orchestrator: Run all analyses and generate visualizations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from loguru import logger

from config.settings import PROCESSED_DIR
from src.analysis import survival, correlation
from src.visualization import survival_plots, rent_plots, combined_dashboard, economic_health_dashboard


def main():
    logger.info("=" * 60)
    logger.info("STARTING ANALYSIS PIPELINE")
    logger.info("=" * 60)

    # 1. Survival Analysis
    logger.info("\n--- Survival Analysis ---")
    try:
        surv_results = survival.run_survival_analysis()
    except Exception as e:
        logger.error(f"Survival analysis failed: {e}")
        surv_results = {}

    # 2. Correlation / Time Series Analysis
    logger.info("\n--- Correlation Analysis ---")
    try:
        corr_results = correlation.run_correlation_analysis()
    except Exception as e:
        logger.error(f"Correlation analysis failed: {e}")
        corr_results = {}

    # 3. Generate Visualizations
    logger.info("\n--- Generating Visualizations ---")

    # Survival plots
    if surv_results:
        try:
            survival_plots.plot_all(surv_results)
        except Exception as e:
            logger.error(f"Survival plot generation failed: {e}")

    # Rent plots
    try:
        rent_path = PROCESSED_DIR / "rent_residential.parquet"
        closure_path = PROCESSED_DIR / "monthly_closure_rate.parquet"
        biz_path = PROCESSED_DIR / "businesses_with_rent.parquet"

        if rent_path.exists():
            rent_df = pd.read_parquet(rent_path)
            rent_plots.plot_rent_timeseries(rent_df)

            if closure_path.exists():
                closure_df = pd.read_parquet(closure_path)
                rent_plots.plot_rent_vs_closures(rent_df, closure_df)

        if biz_path.exists():
            biz_df = pd.read_parquet(biz_path)
            rent_plots.plot_opening_closing_heatmap(biz_df)

        # Cross-correlation plot
        if corr_results and "cross_corr" in corr_results:
            cc_df = corr_results["cross_corr"]
            if isinstance(cc_df, pd.DataFrame) and not cc_df.empty:
                rent_plots.plot_cross_correlation(cc_df)

    except Exception as e:
        logger.error(f"Rent plot generation failed: {e}")

    # 4. Combined dashboards (the story-telling charts)
    logger.info("\n--- Generating Combined Dashboards ---")
    try:
        combined_dashboard.generate_all_dashboards()
    except Exception as e:
        logger.error(f"Dashboard generation failed: {e}")

    # 5. Unified Economic Health Dashboard
    logger.info("\n--- Unified Economic Health Dashboard ---")
    try:
        economic_health_dashboard.generate_economic_health_dashboard()
    except Exception as e:
        logger.error(f"Economic health dashboard generation failed: {e}")

    logger.info("\n" + "=" * 60)
    logger.info("ANALYSIS COMPLETE")
    logger.info("=" * 60)
    logger.info("Check output/plots/ for generated visualizations")
    logger.info("Key outputs:")
    logger.info("  - decline_timeline.html  (interactive multi-panel timeline)")
    logger.info("  - tech_exodus_waterfall.html  (interactive waterfall chart)")
    logger.info("  - survival_by_era.png  (KM curves by pre/post tech exodus)")
    logger.info("  - income_vs_rent.png  (divergence chart)")
    logger.info("  - before_after.png  (snapshot comparison)")
    logger.info("  - economic_health_dashboard.html  (unified 12-panel narrative dashboard)")


if __name__ == "__main__":
    main()
