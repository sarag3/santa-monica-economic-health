"""Survival analysis visualizations.

Generates Kaplan-Meier curves, hazard ratio forest plots,
and diagnostic plots for the survival models.
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from lifelines import KaplanMeierFitter, CoxPHFitter
from loguru import logger

from config.settings import PROJECT_ROOT

OUTPUT_DIR = PROJECT_ROOT / "output" / "plots"


def setup_style():
    """Configure consistent plot styling."""
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update({
        "figure.figsize": (12, 7),
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
    })


def plot_km_overall(kmf: KaplanMeierFitter, save: bool = True) -> plt.Figure:
    """Plot overall Kaplan-Meier survival curve."""
    setup_style()
    fig, ax = plt.subplots(figsize=(12, 7))

    kmf.plot_survival_function(ax=ax, ci_show=True)

    ax.set_title("Retail Business Survival in Santa Monica", fontweight="bold")
    ax.set_xlabel("Months Since Opening")
    ax.set_ylabel("Survival Probability")
    ax.set_xlim(0, 240)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))

    # Add reference lines
    for years, alpha in [(1, 0.3), (3, 0.2), (5, 0.15), (10, 0.1)]:
        ax.axvline(x=years * 12, color="gray", linestyle="--", alpha=alpha)
        ax.text(years * 12 + 1, 0.02, f"{years}yr", fontsize=9, color="gray")

    # Annotate median
    median = kmf.median_survival_time_
    if median < float("inf"):
        ax.axhline(y=0.5, color="red", linestyle=":", alpha=0.3)
        ax.axvline(x=median, color="red", linestyle=":", alpha=0.3)
        ax.annotate(
            f"Median: {median:.0f} mo ({median/12:.1f} yr)",
            xy=(median, 0.5), xytext=(median + 20, 0.55),
            arrowprops=dict(arrowstyle="->", color="red", alpha=0.5),
            fontsize=10, color="red",
        )

    plt.tight_layout()

    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUTPUT_DIR / "km_overall.png", dpi=150, bbox_inches="tight")
        logger.info(f"Saved km_overall.png")

    return fig


def plot_km_stratified(
    fitters: dict[str, KaplanMeierFitter],
    title: str,
    filename: str,
    save: bool = True,
) -> plt.Figure:
    """Plot multiple Kaplan-Meier curves on the same axes."""
    setup_style()
    fig, ax = plt.subplots(figsize=(12, 7))

    for name, kmf in fitters.items():
        kmf.plot_survival_function(ax=ax, ci_show=True, label=name)

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Months Since Opening")
    ax.set_ylabel("Survival Probability")
    ax.set_xlim(0, 240)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.legend(loc="lower left")

    # Add note about tail instability
    ax.text(
        0.98, 0.02,
        "Note: Steep drops at curve tails reflect small sample sizes\n"
        "(few businesses at risk), not real trend changes.",
        transform=ax.transAxes, fontsize=8, color="gray",
        ha="right", va="bottom", style="italic",
    )

    plt.tight_layout()

    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUTPUT_DIR / filename, dpi=150, bbox_inches="tight")
        logger.info(f"Saved {filename}")

    return fig


def plot_cox_forest(cph: CoxPHFitter, save: bool = True) -> plt.Figure:
    """Plot forest plot of Cox model hazard ratios."""
    setup_style()
    fig, ax = plt.subplots(figsize=(10, max(4, len(cph.params_) * 0.8)))

    cph.plot(ax=ax, hazard_ratios=True)

    ax.set_title("Cox PH Model: Hazard Ratios for Business Closure", fontweight="bold")
    ax.axvline(x=1.0, color="red", linestyle="--", alpha=0.5)

    plt.tight_layout()

    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUTPUT_DIR / "cox_forest.png", dpi=150, bbox_inches="tight")
        logger.info("Saved cox_forest.png")

    return fig


def plot_all(analysis_results: dict, save: bool = True):
    """Generate all survival plots from analysis results."""
    if "km_overall" in analysis_results and analysis_results["km_overall"]:
        plot_km_overall(analysis_results["km_overall"], save=save)

    if "km_montana" in analysis_results and analysis_results["km_montana"]:
        plot_km_stratified(
            analysis_results["km_montana"],
            "Survival: Montana Ave vs Rest of Santa Monica",
            "km_montana_vs_rest.png",
            save=save,
        )

    if "km_cohort" in analysis_results and analysis_results["km_cohort"]:
        plot_km_stratified(
            analysis_results["km_cohort"],
            "Survival by Opening Year Cohort",
            "km_by_cohort.png",
            save=save,
        )

    if "km_rent_era" in analysis_results and analysis_results["km_rent_era"]:
        plot_km_stratified(
            analysis_results["km_rent_era"],
            "Survival by Rent Environment at Opening",
            "km_by_rent_era.png",
            save=save,
        )

    if "cox_ph" in analysis_results and analysis_results["cox_ph"]:
        plot_cox_forest(analysis_results["cox_ph"], save=save)

    logger.info("All survival plots generated.")
