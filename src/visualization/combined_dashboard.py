"""Combined visualizations that tell the Santa Monica decline story.

These are the "money charts" — the ones that make the case visually.
Built with Plotly for interactivity and matplotlib for publication-quality statics.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import seaborn as sns
from loguru import logger

from config.settings import PROJECT_ROOT, PROCESSED_DIR, MANUAL_DIR

OUTPUT_DIR = PROJECT_ROOT / "output" / "plots"


def _load_all():
    """Load all processed datasets."""
    data = {}
    files = {
        "businesses": "businesses_with_rent.parquet",
        "rent": "rent_residential.parquet",
        "closures": "monthly_closure_rate.parquet",
        "income": "income_timeseries.parquet",
        "tech": "tech_departures.parquet",
    }
    for key, filename in files.items():
        path = PROCESSED_DIR / filename
        if path.exists():
            data[key] = pd.read_parquet(path)
            if "date" in data[key].columns:
                data[key]["date"] = pd.to_datetime(data[key]["date"])
    return data


# ---------------------------------------------------------------------------
# 1. The "Death of Santa Monica" Timeline — stacked context chart
# ---------------------------------------------------------------------------

def plot_decline_timeline(data: dict, save: bool = True) -> go.Figure:
    """Interactive Plotly timeline showing all signals of decline together.

    Four vertically stacked panels sharing an x-axis:
    1. Rent trend
    2. Business closures vs openings
    3. Median income / earnings
    4. Tech departure events (annotated)

    This is the centerpiece visualization.
    """
    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.3, 0.25, 0.25, 0.2],
        subplot_titles=(
            "Median Rent",
            "Retail Openings & Closures",
            "Median Household Income",
            "Tech Job Losses (Cumulative)",
        ),
    )

    # Panel 1: Rent
    if "rent" in data:
        rent = data["rent"]
        fig.add_trace(
            go.Scatter(
                x=rent["date"], y=rent["median_rent"],
                mode="lines", name="Median Rent",
                line=dict(color="#2196F3", width=2),
                hovertemplate="$%{y:,.0f}<extra>Rent</extra>",
            ),
            row=1, col=1,
        )
        fig.update_yaxes(title_text="$/month", row=1, col=1)

    # Panel 2: Closures & Openings
    if "closures" in data:
        cl = data["closures"]
        # 3-month rolling average for readability
        cl_smooth = cl.set_index("date").rolling(window=3, min_periods=1).mean().reset_index()

        fig.add_trace(
            go.Bar(
                x=cl["date"], y=cl["closure_count"],
                name="Closures", marker_color="rgba(244,67,54,0.3)",
                hovertemplate="%{y} closures<extra></extra>",
            ),
            row=2, col=1,
        )
        fig.add_trace(
            go.Bar(
                x=cl["date"], y=cl["opening_count"],
                name="Openings", marker_color="rgba(76,175,80,0.3)",
                hovertemplate="%{y} openings<extra></extra>",
            ),
            row=2, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=cl_smooth["date"], y=cl_smooth["net_change"],
                mode="lines", name="Net Change (3mo avg)",
                line=dict(color="#FF9800", width=2),
                hovertemplate="%{y:+.1f} net<extra></extra>",
            ),
            row=2, col=1,
        )
        fig.update_yaxes(title_text="Businesses", row=2, col=1)

    # Panel 3: Income
    if "income" in data:
        inc = data["income"]
        fig.add_trace(
            go.Scatter(
                x=inc["date"], y=inc["median_hh_income"],
                mode="lines+markers", name="HH Income",
                line=dict(color="#9C27B0", width=2),
                marker=dict(size=6),
                hovertemplate="$%{y:,.0f}<extra>HH Income</extra>",
            ),
            row=3, col=1,
        )
        if "median_earnings" in inc.columns:
            fig.add_trace(
                go.Scatter(
                    x=inc["date"], y=inc["median_earnings"],
                    mode="lines+markers", name="Worker Earnings",
                    line=dict(color="#E91E63", width=2, dash="dash"),
                    marker=dict(size=5),
                    hovertemplate="$%{y:,.0f}<extra>Earnings</extra>",
                ),
                row=3, col=1,
            )
        fig.update_yaxes(title_text="$/year", row=3, col=1)

    # Panel 4: Tech job losses
    if "tech" in data:
        tech = data["tech"]
        fig.add_trace(
            go.Bar(
                x=tech["date"], y=tech["jobs_lost_month"],
                name="Jobs Lost (month)",
                marker_color="rgba(96,125,139,0.5)",
                hovertemplate="%{y:,.0f} jobs<br>%{text}<extra></extra>",
                text=tech.get("companies", ""),
            ),
            row=4, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=tech["date"], y=tech["cumulative_jobs_lost"],
                mode="lines", name="Cumulative Jobs Lost",
                line=dict(color="#F44336", width=2.5),
                hovertemplate="%{y:,.0f} total jobs lost<extra></extra>",
            ),
            row=4, col=1,
        )
        fig.update_yaxes(title_text="Jobs", row=4, col=1)

    # Add COVID annotation across all panels
    for row in range(1, 5):
        fig.add_vrect(
            x0="2020-03-01", x1="2021-06-01",
            fillcolor="gray", opacity=0.1, line_width=0,
            annotation_text="COVID" if row == 1 else None,
            annotation_position="top left",
            row=row, col=1,
        )

    fig.update_layout(
        title=dict(
            text="The Decline of Santa Monica: A Multi-Signal Timeline",
            font=dict(size=18),
        ),
        height=900,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.08, xanchor="center", x=0.5),
        hovermode="x unified",
        template="plotly_white",
    )

    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.write_html(OUTPUT_DIR / "decline_timeline.html")
        fig.write_image(OUTPUT_DIR / "decline_timeline.png", width=1400, height=900, scale=2)
        logger.info("Saved decline_timeline.html and .png")

    return fig


# ---------------------------------------------------------------------------
# 2. Survival curves with event annotations
# ---------------------------------------------------------------------------

def plot_annotated_survival(data: dict, save: bool = True) -> plt.Figure:
    """Kaplan-Meier survival curve with key events annotated on the time axis.

    Maps survival time back to calendar dates for businesses opened in
    different cohorts, then overlays tech departures and COVID.
    """
    from lifelines import KaplanMeierFitter

    if "businesses" not in data:
        return None

    biz = data["businesses"]
    if "duration_months" not in biz.columns or "open_date" not in biz.columns:
        return None

    biz = biz.copy()
    biz["open_date"] = pd.to_datetime(biz["open_date"])
    biz["open_year"] = biz["open_date"].dt.year

    # Filter to 2000+ and cap duration
    biz = biz[biz["open_year"] >= 2000]
    biz["duration_months"] = biz["duration_months"].clip(upper=240)

    # Define meaningful cohorts with enough data
    cohorts = {
        "2000-2007": (2000, 2007),
        "2008-2012": (2008, 2012),
        "2013-2017": (2013, 2017),
        "2018+": (2018, 2030),
    }

    colors = {"2000-2007": "#2196F3", "2008-2012": "#FF9800",
              "2013-2017": "#9C27B0", "2018+": "#F44336"}

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(14, 8))

    for label, (start, end) in cohorts.items():
        mask = (biz["open_year"] >= start) & (biz["open_year"] <= end)
        subset = biz[mask]
        if len(subset) < 10:
            continue

        kmf = KaplanMeierFitter()
        kmf.fit(subset["duration_months"], subset["event_observed"], label=f"{label} (n={len(subset)})")
        kmf.plot_survival_function(ax=ax, ci_show=True, color=colors[label], linewidth=2.5)

    ax.set_title("Do Newer Businesses Die Faster?", fontsize=16, fontweight="bold")
    ax.set_xlabel("Months Since Opening", fontsize=13)
    ax.set_ylabel("Survival Probability", fontsize=13)
    ax.set_xlim(0, 240)
    ax.set_ylim(0, 1.05)

    # Reference lines
    for yr in [1, 2, 3, 5]:
        ax.axvline(x=yr * 12, color="gray", linestyle=":", alpha=0.3)
        ax.text(yr * 12 + 0.5, 0.02, f"{yr}yr", fontsize=9, color="gray")

    ax.axhline(y=0.5, color="red", linestyle=":", alpha=0.2)
    ax.legend(fontsize=11, loc="lower left")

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
        fig.savefig(OUTPUT_DIR / "survival_by_era.png", dpi=150, bbox_inches="tight")
        logger.info("Saved survival_by_era.png")

    return fig


# ---------------------------------------------------------------------------
# 3. The "emptying out" map — Montana Ave business density over time
# ---------------------------------------------------------------------------

def plot_business_density_map(data: dict, save: bool = True) -> go.Figure | None:
    """Interactive Plotly map showing businesses on Montana Ave colored by status.

    Open businesses in green, closed in red. Hover for details.
    """
    if "businesses" not in data:
        return None

    biz = data["businesses"]
    if "latitude" not in biz.columns or "longitude" not in biz.columns:
        logger.warning("No lat/lon data — skipping map. (Needs Google Places or Yelp geocoding)")
        return None

    biz = biz.dropna(subset=["latitude", "longitude"]).copy()
    if biz.empty:
        return None

    biz["status_label"] = biz["event_observed"].map({1: "Closed", 0: "Open"})
    biz["color"] = biz["event_observed"].map({1: "red", 0: "green"})

    fig = go.Figure()

    for status, color in [("Open", "green"), ("Closed", "red")]:
        subset = biz[biz["status_label"] == status]
        fig.add_trace(go.Scattermapbox(
            lat=subset["latitude"],
            lon=subset["longitude"],
            mode="markers",
            marker=dict(size=8, color=color, opacity=0.7),
            name=status,
            text=subset.get("business_name", ""),
            hovertemplate="%{text}<extra>" + status + "</extra>",
        ))

    fig.update_layout(
        title="Santa Monica Retail: Open vs Closed",
        mapbox=dict(
            style="carto-positron",
            center=dict(lat=34.0259, lon=-118.5070),  # Montana Ave
            zoom=14,
        ),
        height=600,
        showlegend=True,
    )

    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.write_html(OUTPUT_DIR / "business_map.html")
        logger.info("Saved business_map.html")

    return fig


# ---------------------------------------------------------------------------
# 4. Income vs Rent divergence chart
# ---------------------------------------------------------------------------

def plot_income_rent_divergence(data: dict, save: bool = True) -> plt.Figure | None:
    """Shows whether rent and income moved together or diverged.

    Normalizes both to 100 at the start year so you can see relative movement.
    If rent stayed flat but income dropped, the affordability squeeze is real.
    """
    if "income" not in data or "rent" not in data:
        return None

    inc = data["income"].copy()
    rent = data["rent"].copy()

    if inc.empty or rent.empty or "median_hh_income" not in inc.columns:
        return None

    # Get annual rent to match income frequency
    rent["year"] = rent["date"].dt.year
    annual_rent = rent.groupby("year")["median_rent"].mean().reset_index()

    merged = inc.merge(annual_rent, left_on="year", right_on="year", how="inner")
    merged = merged.sort_values("year").dropna(subset=["median_hh_income", "median_rent"])

    if len(merged) < 3:
        return None

    # Normalize to index=100 at first year
    base_income = merged["median_hh_income"].iloc[0]
    base_rent = merged["median_rent"].iloc[0]
    merged["income_index"] = (merged["median_hh_income"] / base_income) * 100
    merged["rent_index"] = (merged["median_rent"] / base_rent) * 100

    if "median_earnings" in merged.columns:
        base_earnings = merged["median_earnings"].iloc[0]
        if pd.notna(base_earnings) and base_earnings > 0:
            merged["earnings_index"] = (merged["median_earnings"] / base_earnings) * 100

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(12, 7))

    ax.plot(merged["year"], merged["income_index"], "o-",
            color="#9C27B0", linewidth=2.5, markersize=8, label="Household Income")
    ax.plot(merged["year"], merged["rent_index"], "s-",
            color="#2196F3", linewidth=2.5, markersize=8, label="Median Rent")

    if "earnings_index" in merged.columns:
        ax.plot(merged["year"], merged["earnings_index"], "^--",
                color="#E91E63", linewidth=2, markersize=7, label="Worker Earnings")

    ax.axhline(y=100, color="gray", linestyle=":", alpha=0.5)
    ax.fill_between(
        merged["year"],
        merged["income_index"],
        merged["rent_index"],
        alpha=0.15,
        color="red" if merged["rent_index"].iloc[-1] > merged["income_index"].iloc[-1] else "green",
    )

    base_year = int(merged["year"].iloc[0])
    ax.set_title(f"Income vs Rent: Are They Diverging?\n(Indexed to {base_year} = 100)",
                 fontsize=15, fontweight="bold")
    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel(f"Index ({base_year} = 100)", fontsize=12)
    ax.legend(fontsize=11)

    # Annotate the gap at the end
    last = merged.iloc[-1]
    gap = last["income_index"] - last["rent_index"]
    ax.annotate(
        f"Gap: {gap:+.0f} pts",
        xy=(last["year"], (last["income_index"] + last["rent_index"]) / 2),
        fontsize=11, fontweight="bold",
        color="red" if gap < 0 else "green",
    )

    plt.tight_layout()

    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUTPUT_DIR / "income_vs_rent.png", dpi=150, bbox_inches="tight")
        logger.info("Saved income_vs_rent.png")

    return fig


# ---------------------------------------------------------------------------
# 5. Tech exodus job loss waterfall
# ---------------------------------------------------------------------------

def plot_tech_exodus_waterfall(save: bool = True) -> go.Figure | None:
    """Waterfall chart showing cumulative tech job losses by company.

    Each bar = one company/event, stacking down to show the total hemorrhage.
    """
    path = MANUAL_DIR / "tech_departures.csv"
    if not path.exists():
        return None

    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    labels = [f"{row['company']} ({row['date'].strftime('%b %Y')})" for _, row in df.iterrows()]
    values = [-row["estimated_jobs_affected"] for _, row in df.iterrows()]

    fig = go.Figure(go.Waterfall(
        orientation="v",
        x=labels,
        y=values,
        connector=dict(line=dict(color="rgba(0,0,0,0.3)", width=1)),
        decreasing=dict(marker=dict(color="#F44336")),
        totals=dict(marker=dict(color="#212121")),
        text=[f"{abs(v):,}" for v in values],
        textposition="outside",
        hovertemplate="%{x}<br>%{y:,.0f} jobs<extra></extra>",
    ))

    # Add total bar
    total = sum(abs(v) for v in values)
    fig.add_annotation(
        text=f"Total: {total:,} jobs lost",
        xref="paper", yref="paper",
        x=0.98, y=0.02,
        showarrow=False,
        font=dict(size=16, color="#F44336"),
        bgcolor="white",
        bordercolor="#F44336",
        borderwidth=1,
    )

    fig.update_layout(
        title=dict(
            text="Santa Monica Tech Exodus: Job Losses by Company",
            font=dict(size=16),
        ),
        yaxis_title="Jobs Lost",
        height=500,
        template="plotly_white",
        showlegend=False,
    )
    fig.update_xaxes(tickangle=-45)

    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.write_html(OUTPUT_DIR / "tech_exodus_waterfall.html")
        fig.write_image(OUTPUT_DIR / "tech_exodus_waterfall.png", width=1200, height=500, scale=2)
        logger.info("Saved tech_exodus_waterfall.html and .png")

    return fig


# ---------------------------------------------------------------------------
# 6. Before/After snapshot
# ---------------------------------------------------------------------------

def plot_before_after_snapshot(data: dict, save: bool = True) -> plt.Figure | None:
    """Side-by-side comparison: Santa Monica in 2018 vs 2025.

    Shows key metrics as a simple paired bar chart.
    """
    metrics = {}

    if "income" in data and not data["income"].empty:
        inc = data["income"]
        for year in [2018, 2019, 2024, 2025]:
            row = inc[inc["year"] == year]
            if not row.empty:
                if "before" not in metrics.get("HH Income", {}):
                    metrics["HH Income"] = {"before": row.iloc[0]["median_hh_income"], "before_yr": year}
                else:
                    metrics["HH Income"]["after"] = row.iloc[0]["median_hh_income"]
                    metrics["HH Income"]["after_yr"] = year

    if "rent" in data and not data["rent"].empty:
        rent = data["rent"]
        rent["year"] = rent["date"].dt.year
        for period, years in [("before", [2018, 2019]), ("after", [2024, 2025])]:
            subset = rent[rent["year"].isin(years)]
            if not subset.empty:
                if "Median Rent" not in metrics:
                    metrics["Median Rent"] = {}
                metrics["Median Rent"][period] = subset["median_rent"].mean()

    if not metrics or len(metrics) < 2:
        return None

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 6))
    if len(metrics) == 1:
        axes = [axes]

    colors_before = "#2196F3"
    colors_after = "#F44336"

    for ax, (name, vals) in zip(axes, metrics.items()):
        before = vals.get("before", 0)
        after = vals.get("after", 0)
        if before == 0:
            continue

        change_pct = ((after - before) / before) * 100

        bars = ax.bar(["~2018-19", "~2024-25"], [before, after],
                       color=[colors_before, colors_after], width=0.5, alpha=0.8)
        ax.set_title(name, fontsize=14, fontweight="bold")
        ax.set_ylabel("$" if "Income" in name or "Rent" in name else "")

        # Annotate values
        for bar, val in zip(bars, [before, after]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + bar.get_height() * 0.01,
                    f"${val:,.0f}", ha="center", fontsize=11, fontweight="bold")

        # Annotate change
        ax.text(0.5, 0.5, f"{change_pct:+.1f}%",
                transform=ax.transAxes, ha="center", fontsize=18, fontweight="bold",
                color="green" if change_pct > 0 else "red",
                alpha=0.3)

    fig.suptitle("Santa Monica: Before & After the Decline", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUTPUT_DIR / "before_after.png", dpi=150, bbox_inches="tight")
        logger.info("Saved before_after.png")

    return fig


# ---------------------------------------------------------------------------
# Master plot function
# ---------------------------------------------------------------------------

def generate_all_dashboards():
    """Generate all combined visualizations."""
    data = _load_all()

    logger.info("Generating combined dashboards...")

    # 1. The big timeline (interactive HTML + static PNG)
    plot_decline_timeline(data)

    # 2. Survival by era
    plot_annotated_survival(data)

    # 3. Business map (if geocoded)
    plot_business_density_map(data)

    # 4. Income vs Rent divergence
    plot_income_rent_divergence(data)

    # 5. Tech exodus waterfall
    plot_tech_exodus_waterfall()

    # 6. Before/after snapshot
    plot_before_after_snapshot(data)

    logger.info(f"All dashboards saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    generate_all_dashboards()
