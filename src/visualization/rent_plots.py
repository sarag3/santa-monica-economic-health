"""Rent trend and closure rate visualizations.

Generates time series plots of rent trends, dual-axis rent-vs-closures
plots, and heatmaps of business openings/closings.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from loguru import logger

from config.settings import PROJECT_ROOT, PROCESSED_DIR

OUTPUT_DIR = PROJECT_ROOT / "output" / "plots"


def setup_style():
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update({
        "figure.figsize": (14, 7),
        "font.size": 12,
    })


def plot_rent_timeseries(rent_df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Plot rent time series with YoY change."""
    setup_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True,
                                     gridspec_kw={"height_ratios": [2, 1]})

    rent_df = rent_df.copy()
    rent_df["date"] = pd.to_datetime(rent_df["date"])

    # Top: Rent level
    ax1.plot(rent_df["date"], rent_df["median_rent"], color="steelblue", linewidth=2)
    if "rolling_12m_avg" in rent_df.columns:
        ax1.plot(rent_df["date"], rent_df["rolling_12m_avg"],
                 color="navy", linewidth=1.5, linestyle="--", alpha=0.7, label="12-month avg")
    ax1.set_ylabel("Median Monthly Rent ($)")
    ax1.set_title("Santa Monica Median Rent Over Time", fontweight="bold")
    ax1.legend()

    # Add event annotations
    events = [
        ("2008-09-01", "2008 Crash"),
        ("2020-03-01", "COVID-19"),
    ]
    for date_str, label in events:
        event_date = pd.Timestamp(date_str)
        if rent_df["date"].min() <= event_date <= rent_df["date"].max():
            ax1.axvline(x=event_date, color="red", linestyle="--", alpha=0.4)
            ax1.text(event_date, ax1.get_ylim()[1] * 0.95, f" {label}",
                     fontsize=9, color="red", alpha=0.7)

    # Bottom: YoY change
    if "yoy_change_pct" in rent_df.columns:
        colors = ["green" if v >= 0 else "red" for v in rent_df["yoy_change_pct"]]
        ax2.bar(rent_df["date"], rent_df["yoy_change_pct"], color=colors, alpha=0.6, width=25)
        ax2.axhline(y=0, color="black", linewidth=0.5)
        ax2.set_ylabel("Year-over-Year Change (%)")
        ax2.set_xlabel("Date")

    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()

    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUTPUT_DIR / "rent_timeseries.png", dpi=150, bbox_inches="tight")
        logger.info("Saved rent_timeseries.png")

    return fig


def plot_rent_vs_closures(
    rent_df: pd.DataFrame,
    closure_df: pd.DataFrame,
    save: bool = True,
) -> plt.Figure:
    """Dual-axis plot: rent trend overlaid with business closure rate."""
    setup_style()
    fig, ax1 = plt.subplots(figsize=(14, 7))

    rent_df = rent_df.copy()
    closure_df = closure_df.copy()
    rent_df["date"] = pd.to_datetime(rent_df["date"])
    closure_df["date"] = pd.to_datetime(closure_df["date"])

    # Left axis: Rent
    color_rent = "steelblue"
    ax1.plot(rent_df["date"], rent_df["median_rent"], color=color_rent, linewidth=2, label="Median Rent")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Median Monthly Rent ($)", color=color_rent)
    ax1.tick_params(axis="y", labelcolor=color_rent)

    # Right axis: Closures (rolling average for smoothing)
    ax2 = ax1.twinx()
    color_close = "indianred"

    # Smooth with 6-month rolling average
    closure_smooth = closure_df.set_index("date")["closure_count"].rolling(
        window=6, min_periods=3
    ).mean()

    ax2.plot(closure_smooth.index, closure_smooth.values, color=color_close,
             linewidth=2, alpha=0.8, label="Closures (6-mo avg)")
    ax2.set_ylabel("Monthly Business Closures", color=color_close)
    ax2.tick_params(axis="y", labelcolor=color_close)

    # Also show net change
    if "net_change" in closure_df.columns:
        net_smooth = closure_df.set_index("date")["net_change"].rolling(
            window=6, min_periods=3
        ).mean()
        ax2.plot(net_smooth.index, net_smooth.values, color="orange",
                 linewidth=1.5, linestyle="--", alpha=0.7, label="Net change (6-mo avg)")

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    ax1.set_title("Rent Trends vs Business Closures in Santa Monica", fontweight="bold")
    ax1.xaxis.set_major_locator(mdates.YearLocator(2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()

    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUTPUT_DIR / "rent_vs_closures.png", dpi=150, bbox_inches="tight")
        logger.info("Saved rent_vs_closures.png")

    return fig


def plot_opening_closing_heatmap(biz_df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Heatmap of business openings and closings by year."""
    setup_style()

    biz_df = biz_df.copy()
    if "open_date" in biz_df.columns:
        biz_df["open_year"] = pd.to_datetime(biz_df["open_date"]).dt.year
    if "close_date" in biz_df.columns:
        biz_df["close_year"] = pd.to_datetime(biz_df["close_date"]).dt.year

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Openings by year
    if "open_year" in biz_df.columns:
        openings = biz_df["open_year"].value_counts().sort_index()
        openings = openings[openings.index > 1990]  # Filter out data artifacts
        ax1.bar(openings.index, openings.values, color="seagreen", alpha=0.7)
        ax1.set_title("Business Openings by Year", fontweight="bold")
        ax1.set_xlabel("Year")
        ax1.set_ylabel("Count")

    # Closings by year
    if "close_year" in biz_df.columns:
        closings_df = biz_df[biz_df["event_observed"] == 1]
        closings = closings_df["close_year"].value_counts().sort_index()
        closings = closings[closings.index > 1990]
        ax2.bar(closings.index, closings.values, color="indianred", alpha=0.7)
        ax2.set_title("Business Closings by Year", fontweight="bold")
        ax2.set_xlabel("Year")
        ax2.set_ylabel("Count")

    plt.tight_layout()

    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUTPUT_DIR / "openings_closings_by_year.png", dpi=150, bbox_inches="tight")
        logger.info("Saved openings_closings_by_year.png")

    return fig


def plot_cross_correlation(cc_df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Plot cross-correlation between rent and closures at various lags."""
    setup_style()
    fig, ax = plt.subplots(figsize=(12, 6))

    colors = ["steelblue" if sig else "lightgray" for sig in cc_df["significant"]]
    ax.bar(cc_df["lag_months"], cc_df["correlation"], color=colors, alpha=0.7)

    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.set_xlabel("Lag (months)\n← Closures lead rent | Rent leads closures →")
    ax.set_ylabel("Pearson Correlation")
    ax.set_title("Cross-Correlation: Rent vs Closure Rate", fontweight="bold")

    # Annotate peak
    peak_idx = cc_df["correlation"].abs().idxmax()
    peak = cc_df.iloc[peak_idx]
    ax.annotate(
        f"Peak: lag={peak['lag_months']:.0f}mo, r={peak['correlation']:.3f}",
        xy=(peak["lag_months"], peak["correlation"]),
        xytext=(peak["lag_months"] + 5, peak["correlation"] + 0.05),
        arrowprops=dict(arrowstyle="->"),
        fontsize=10,
    )

    plt.tight_layout()

    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUTPUT_DIR / "cross_correlation.png", dpi=150, bbox_inches="tight")
        logger.info("Saved cross_correlation.png")

    return fig
