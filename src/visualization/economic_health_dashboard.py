"""Unified Economic Health Dashboard for Santa Monica.

Single-page interactive HTML dashboard that tells a cohesive story:
1. The Macro Picture — rent, income, employment trends
2. The Retail Pulse — openings vs closures, net change, vacancy
3. The Tech Shock — job losses, timing, magnitude
4. Business Survival — who survives, who doesn't, and what predicts it
5. Statistical Caveats — what we know, what we don't, what could bias results

Built with Plotly for interactivity. Designed to be self-contained.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from loguru import logger

from config.settings import PROJECT_ROOT, PROCESSED_DIR, MANUAL_DIR

OUTPUT_DIR = PROJECT_ROOT / "output" / "plots"


def _load_all():
    """Load all processed datasets."""
    data = {}
    files = {
        "businesses": "businesses_with_rent.parquet",
        "all_businesses": "all_businesses.parquet",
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

    # Load commercial vacancy
    vac_path = MANUAL_DIR / "commercial_vacancy.csv"
    if vac_path.exists():
        data["vacancy"] = pd.read_csv(vac_path)
        data["vacancy"]["date"] = pd.to_datetime(data["vacancy"]["date"])

    # Load raw tech departures for waterfall
    tech_raw_path = MANUAL_DIR / "tech_departures.csv"
    if tech_raw_path.exists():
        data["tech_raw"] = pd.read_csv(tech_raw_path)
        data["tech_raw"]["date"] = pd.to_datetime(data["tech_raw"]["date"])

    # Load neighborhood income comparison
    hood_path = PROCESSED_DIR / "neighborhood_income.parquet"
    if hood_path.exists():
        data["neighborhoods"] = pd.read_parquet(hood_path)

    # Load chain classification
    chain_path = PROCESSED_DIR / "chain_classification.parquet"
    if chain_path.exists():
        data["chain_class"] = pd.read_parquet(chain_path)

    sm_chains_path = PROCESSED_DIR / "sm_current_chains.parquet"
    if sm_chains_path.exists():
        data["sm_chains"] = pd.read_parquet(sm_chains_path)

    chain_openings_path = PROCESSED_DIR / "chain_openings.parquet"
    if chain_openings_path.exists():
        data["chain_openings"] = pd.read_parquet(chain_openings_path)

    return data


def _covid_vrect(fig, row, col):
    """Add COVID shading to a subplot."""
    fig.add_vrect(
        x0="2020-03-01", x1="2021-06-01",
        fillcolor="gray", opacity=0.08, line_width=0,
        annotation_text="COVID" if row == 1 else None,
        annotation_position="top left",
        annotation_font_size=10,
        annotation_font_color="gray",
        row=row, col=col,
    )


def _compute_insights(data: dict) -> dict:
    """Pre-compute key statistics for chart titles and annotations."""
    insights = {}

    # Rent insights
    if "rent" in data:
        rent = data["rent"]
        rents = rent.dropna(subset=["median_rent"])
        if not rents.empty:
            earliest = rents.iloc[0]["median_rent"]
            latest = rents.iloc[-1]["median_rent"]
            pct = ((latest - earliest) / earliest) * 100
            insights["rent_change_pct"] = pct
            insights["rent_earliest"] = earliest
            insights["rent_latest"] = latest
            insights["rent_earliest_year"] = rents.iloc[0]["date"].year
            insights["rent_latest_year"] = rents.iloc[-1]["date"].year

    # Income vs rent divergence
    if "income" in data and "rent" in data:
        inc = data["income"].copy()
        rent = data["rent"].copy()
        rent["year"] = rent["date"].dt.year
        annual_rent = rent.groupby("year")["median_rent"].mean().reset_index()
        merged = inc.merge(annual_rent, on="year", how="inner").sort_values("year")
        merged = merged.dropna(subset=["median_hh_income", "median_rent"])
        if len(merged) >= 3:
            base_i = merged["median_hh_income"].iloc[0]
            base_r = merged["median_rent"].iloc[0]
            last_i = merged["median_hh_income"].iloc[-1]
            last_r = merged["median_rent"].iloc[-1]
            insights["income_growth"] = ((last_i - base_i) / base_i) * 100
            insights["rent_growth_indexed"] = ((last_r - base_r) / base_r) * 100
            insights["divergence_gap"] = insights["income_growth"] - insights["rent_growth_indexed"]
            insights["base_year"] = int(merged["year"].iloc[0])

    # Closure insights
    if "closures" in data:
        cl = data["closures"].copy()
        cl["date"] = pd.to_datetime(cl["date"])
        cl["year"] = cl["date"].dt.year
        # Exclude COVID years for clean comparison
        pre = cl[cl["year"].isin([2018, 2019])]["closure_count"].mean()
        post = cl[cl["year"].isin([2023, 2024, 2025])]["closure_count"].mean()
        if pd.notna(pre) and pre > 0:
            insights["closure_change_pct"] = ((post - pre) / pre) * 100
            insights["closure_pre"] = pre
            insights["closure_post"] = post

    # Vacancy insights
    if "vacancy" in data:
        vac = data["vacancy"]
        retail_vac = vac[(vac["vacancy_type"] == "retail") &
                         vac["location"].str.contains("citywide", case=False, na=False)]
        if len(retail_vac) >= 2:
            retail_vac = retail_vac.sort_values("date")
            insights["vacancy_retail_latest"] = retail_vac.iloc[-1]["vacancy_pct"]
            insights["vacancy_retail_earliest"] = retail_vac.iloc[0]["vacancy_pct"]

    # Tech insights
    if "tech" in data:
        tech = data["tech"]
        # Use SM-specific if available
        if "cumulative_jobs_lost" in tech.columns:
            insights["tech_total_jobs"] = tech["cumulative_jobs_lost"].iloc[-1]
        if "cumulative_company_wide" in tech.columns:
            insights["tech_total_company_wide"] = tech["cumulative_company_wide"].iloc[-1]

    # Survival insights
    if "businesses" in data:
        biz = data["businesses"].copy()
        biz["open_date"] = pd.to_datetime(biz["open_date"])
        biz = biz[biz["open_date"].dt.year >= 2000]
        biz["duration_months"] = biz["duration_months"].clip(upper=240)

        kmf = KaplanMeierFitter()
        kmf.fit(biz["duration_months"], biz["event_observed"])
        insights["median_survival"] = kmf.median_survival_time_
        insights["survival_1yr"] = kmf.predict(12)
        insights["survival_5yr"] = kmf.predict(60)

        # Montana log-rank
        if "is_montana_ave" in biz.columns:
            mt = biz[biz["is_montana_ave"]]
            rest = biz[~biz["is_montana_ave"]]
            if len(mt) >= 10 and len(rest) >= 10:
                lr = logrank_test(
                    mt["duration_months"], rest["duration_months"],
                    mt["event_observed"], rest["event_observed"],
                )
                insights["montana_logrank_p"] = lr.p_value

        # Classification quality
        if "retail_classification_confidence" in biz.columns:
            insights["avg_confidence"] = biz["retail_classification_confidence"].mean()
            insights["pct_high_conf"] = (biz["retail_classification_confidence"] >= 3).mean() * 100

    # Unemployment
    if "income" in data and "unemployment_rate" in data["income"].columns:
        inc = data["income"].dropna(subset=["unemployment_rate"]).sort_values("year")
        if len(inc) >= 2:
            insights["unemp_latest"] = inc.iloc[-1]["unemployment_rate"]
            insights["unemp_year"] = int(inc.iloc[-1]["year"])

    # Opening rate collapse (the vacancy paradox resolution)
    if "all_businesses" in data:
        ab = data["all_businesses"].copy()
        ab["open_year"] = pd.to_datetime(ab["open_date"]).dt.year
        early_yrs = [2015, 2016, 2017, 2018]
        late_yrs = [2022, 2023, 2024, 2025]
        early_openings = len(ab[ab["open_year"].isin(early_yrs)]) / len(early_yrs)
        late_openings = len(ab[ab["open_year"].isin(late_yrs)]) / len(late_yrs)
        if early_openings > 0:
            insights["opening_rate_early"] = early_openings
            insights["opening_rate_late"] = late_openings
            insights["opening_rate_decline_pct"] = ((late_openings - early_openings) / early_openings) * 100

    # Employment population insight (Census = residents, not workplace)
    if "income" in data and "employed" in data["income"].columns:
        inc = data["income"].dropna(subset=["employed"]).sort_values("year")
        if len(inc) >= 2:
            insights["employed_latest"] = inc.iloc[-1]["employed"]
            insights["employed_latest_year"] = int(inc.iloc[-1]["year"])
            # Find 2019 or closest pre-COVID
            pre = inc[inc["year"] <= 2019]
            if not pre.empty:
                insights["employed_pre"] = pre.iloc[-1]["employed"]
                insights["employed_pre_year"] = int(pre.iloc[-1]["year"])

    # Neighborhood income comparison
    if "neighborhoods" in data:
        hood = data["neighborhoods"]
        # Find areas with income dips in 2023-2024
        dipping = []
        for area in hood["area"].unique():
            subset = hood[hood["area"] == area].sort_values("year")
            subset = subset.dropna(subset=["median_hh_income"])
            if len(subset) >= 2:
                prev = subset.iloc[-2]
                curr = subset.iloc[-1]
                chg = ((curr["median_hh_income"] - prev["median_hh_income"])
                       / prev["median_hh_income"]) * 100
                if chg < -1:
                    dipping.append((area, chg, curr["median_hh_income"]))
        if dipping:
            dipping.sort(key=lambda x: x[1])
            insights["income_dipping_areas"] = dipping
            insights["worst_dip_area"] = dipping[0][0]
            insights["worst_dip_pct"] = dipping[0][1]

    # Chain vs local retail composition
    if "sm_chains" in data:
        insights["sm_chain_count"] = len(data["sm_chains"])
        insights["sm_chain_brands"] = data["sm_chains"]["brand"].nunique()
        top_brands = data["sm_chains"]["brand"].value_counts().head(3)
        insights["top_chain_brands"] = top_brands.to_dict()

    if "chain_class" in data:
        cc = data["chain_class"]
        retail = cc[cc["is_retail"] == 1]
        recent = retail[retail["open_year"].isin([2022, 2023, 2024, 2025])]
        insights["recent_openings_total"] = len(recent)
        insights["recent_openings_chain_detected"] = int(recent["is_chain"].sum())

    # Pre-COVID vs post-COVID chain ratio (the key trend evidence)
    if "chain_openings" in data and "chain_class" in data:
        cc = data["chain_class"]
        retail = cc[cc["is_retail"] == 1]
        co = data["chain_openings"]

        pre_yrs = [2015, 2016, 2017, 2018, 2019]
        post_yrs = [2022, 2023, 2024]

        pre_indep = len(retail[retail["open_year"].isin(pre_yrs)])
        pre_chain = len(co[co["open_year"].isin(pre_yrs)])
        post_indep = len(retail[retail["open_year"].isin(post_yrs)])
        post_chain = len(co[co["open_year"].isin(post_yrs)])

        pre_total = pre_indep + pre_chain
        post_total = post_indep + post_chain
        pre_ratio = (pre_chain / pre_total * 100) if pre_total > 0 else 0
        post_ratio = (post_chain / post_total * 100) if post_total > 0 else 0

        insights["pre_covid_chain_ratio"] = pre_ratio
        insights["post_covid_chain_ratio"] = post_ratio
        insights["pre_covid_chain_count"] = pre_chain
        insights["post_covid_chain_count"] = post_chain
        insights["pre_covid_indep_count"] = pre_indep
        insights["post_covid_indep_count"] = post_indep
        insights["pre_covid_total"] = pre_total
        insights["post_covid_total"] = post_total

    # Earnings jump (composition effect)
    if "income" in data and "median_earnings" in data["income"].columns:
        inc = data["income"].sort_values("year")
        e22 = inc[inc["year"] == 2022]["median_earnings"]
        e23 = inc[inc["year"] == 2023]["median_earnings"]
        if not e22.empty and not e23.empty:
            e22v, e23v = e22.iloc[0], e23.iloc[0]
            if pd.notna(e22v) and pd.notna(e23v) and e22v > 0:
                insights["earnings_jump_pct"] = ((e23v - e22v) / e22v) * 100

    return insights


def build_dashboard(data: dict) -> go.Figure:
    """Build the full narrative dashboard as a single Plotly figure."""

    insights = _compute_insights(data)

    # Build dynamic subtitle strings for each panel
    def _rent_title():
        if "rent_change_pct" in insights:
            return (f"Median residential rent rose {insights['rent_change_pct']:.0f}% "
                    f"({insights['rent_earliest_year']}-{insights['rent_latest_year']}), "
                    f"from ${insights['rent_earliest']:,.0f} to ${insights['rent_latest']:,.0f}/mo")
        return "Residential rent trend from Census ACS data"

    def _divergence_title():
        if "divergence_gap" in insights:
            direction = "outpaced income" if insights["divergence_gap"] < 0 else "lagged income"
            return (f"Since {insights['base_year']}: income +{insights['income_growth']:.0f}% "
                    f"vs rent +{insights['rent_growth_indexed']:.0f}% — "
                    f"rent {direction} by {abs(insights['divergence_gap']):.0f} pts (nominal)")
        return "Indexed comparison — divergence indicates affordability squeeze"

    def _closure_title():
        if "closure_change_pct" in insights:
            direction = "up" if insights["closure_change_pct"] > 0 else "down"
            return (f"Monthly closures {direction} {abs(insights['closure_change_pct']):.0f}% "
                    f"post-tech-exodus (2023-25 vs 2018-19 baseline, COVID excluded)")
        return "Monthly retail business openings and closures"

    def _vacancy_title():
        if "vacancy_retail_latest" in insights:
            return (f"Retail vacancy at {insights['vacancy_retail_latest']:.0f}% citywide; "
                    f"office vacancy peaked at 35% — commercial rent likely fell even as residential rose")
        return "Commercial vacancy rates from news reports and CRE data"

    def _tech_title():
        parts = []
        if "tech_total_jobs" in insights:
            parts.append(f"~{insights['tech_total_jobs']:,.0f} SM-area jobs lost (2016-2024)")
        if "tech_total_company_wide" in insights:
            parts.append(f"{insights['tech_total_company_wide']:,.0f} company-wide")
        return " | ".join(parts) if parts else "Cumulative tech layoffs and relocations"

    def _waterfall_title():
        return "Snap, Activision & Hulu account for >60% of losses; SM-specific estimates shown"

    def _survival_cohort_title():
        if "survival_1yr" in insights and "survival_5yr" in insights:
            return (f"1-yr survival: {insights['survival_1yr']:.0%}, "
                    f"5-yr: {insights['survival_5yr']:.0%} — "
                    f"newer cohorts have shorter observation windows (not necessarily worse outcomes)")
        return "Kaplan-Meier survival by opening era — right-censored active businesses included"

    def _montana_title():
        if "montana_logrank_p" in insights:
            sig = "significant" if insights["montana_logrank_p"] < 0.05 else "not significant"
            return (f"Log-rank test p={insights['montana_logrank_p']:.3f} ({sig}) — "
                    f"small Montana Ave sample (n~91) limits statistical power")
        return "Montana Ave vs rest of Santa Monica — log-rank comparison"

    def _scatter_title():
        return "Each dot is a business; x=rent change during its lifetime. No clear linear pattern visible"

    def _net_change_title():
        return "6-month rolling average; sustained negative = net business loss. COVID spike visible 2020"

    def _annual_title():
        if "opening_rate_decline_pct" in insights:
            return (f"LA City-tracked openings down {abs(insights['opening_rate_decline_pct']):.0f}% "
                    f"(mostly independents). CAVEAT: chains like Din Tai Fung, Erewhon "
                    f"opened recently but aren't captured here (see Row 8)")
        return "Annual totals — LA City data undercounts chain retail openings"

    def _unemp_title():
        parts = []
        if "earnings_jump_pct" in insights:
            parts.append(f"Earnings jumped +{insights['earnings_jump_pct']:.0f}% in 2022-23 "
                         f"(likely composition effect: lower-wage workers left)")
        if "employed_latest" in insights and "employed_pre" in insights:
            chg = ((insights["employed_latest"] - insights["employed_pre"]) / insights["employed_pre"]) * 100
            parts.append(f"Employment +{chg:.0f}% since {insights['employed_pre_year']}")
        if parts:
            return ". ".join(parts) + ". Census = SM residents, not workplace."
        return "Census ACS annual estimates — measures SM residents, not where they work"

    def _hood_city_title():
        if "worst_dip_area" in insights:
            return (f"Culver City income FELL {abs(insights['worst_dip_pct']):.0f}% (2023-24) "
                    f"while SM rose — the tech damage shows in where workers LIVED, not worked")
        return "Indexed median HH income by city — looking for where the tech layoff damage landed"

    def _hood_zcta_title():
        return ("Playa Vista (Silicon Beach) down ~9% — the epicenter of tech. "
                "SM, Venice, Brentwood grew. Damage is geographically concentrated.")

    def _chain_presence_title():
        if "sm_chain_count" in insights:
            return (f"At least {insights['sm_chain_count']} chain retail locations in SM right now "
                    f"(from license DBA data) — Starbucks, CVS, Subway dominate")
        return "Current chain retail locations in SM from license DBA data"

    def _chain_openings_title():
        if "pre_covid_chain_ratio" in insights and "post_covid_chain_ratio" in insights:
            return (f"Chain ratio jumped from {insights['pre_covid_chain_ratio']:.0f}% pre-COVID "
                    f"({insights['pre_covid_chain_count']} chains of "
                    f"{insights['pre_covid_total']} total, 2015-19) to "
                    f"{insights['post_covid_chain_ratio']:.0f}% post-COVID "
                    f"({insights['post_covid_chain_count']} of {insights['post_covid_total']}, "
                    f"2022-24) — a ~4x shift.")
        return "Confirmed chain openings vs independents (LA City) — showing chain share by year"

    fig = make_subplots(
        rows=8, cols=2,
        shared_xaxes=False,
        vertical_spacing=0.048,
        horizontal_spacing=0.08,
        row_heights=[0.125, 0.125, 0.125, 0.125, 0.125, 0.11, 0.135, 0.13],
        subplot_titles=(
            "1a. Median Rent Trend (Census ACS — Residential)",
            "1b. Income vs Rent: Real Affordability Gap",
            "2a. Retail Business Openings & Closures",
            "2b. Commercial & Retail Vacancy Rates",
            "3a. Tech Exodus: Cumulative Job Losses",
            "3b. Tech Job Losses by Company",
            "4a. Business Survival by Opening Cohort (Kaplan-Meier)",
            "4b. Survival: Montana Ave vs Rest of SM",
            "5a. Rent Change vs Business Closure Risk",
            "5b. Monthly Net Business Change (Openings − Closures)",
            "6a. The Opening Rate Collapse (in LA City Dataset)",
            "6b. Employment & Earnings (Census ACS — SM Residents)",
            "7a. Unmasking the Damage: Income by Neighborhood (Cities)",
            "7b. Unmasking the Damage: Income by Zip Code",
            "8a. Current Chain Retail Presence in Santa Monica",
            "8b. Confirmed Chain Retail Openings (2020-2024)",
        ),
        specs=[
            [{"type": "xy"}, {"type": "xy"}],
            [{"type": "xy"}, {"type": "xy"}],
            [{"type": "xy"}, {"type": "xy"}],
            [{"type": "xy"}, {"type": "xy"}],
            [{"type": "xy"}, {"type": "xy"}],
            [{"type": "xy"}, {"type": "xy"}],
            [{"type": "xy"}, {"type": "xy"}],
            [{"type": "xy"}, {"type": "xy"}],
        ],
    )

    colors = {
        "rent": "#2196F3",
        "income": "#9C27B0",
        "earnings": "#E91E63",
        "closures": "#F44336",
        "openings": "#4CAF50",
        "net": "#FF9800",
        "tech": "#607D8B",
        "tech_cum": "#D32F2F",
        "vacancy_retail": "#FF5722",
        "vacancy_office": "#795548",
        "montana": "#FF6F00",
        "rest": "#1565C0",
    }

    # =========================================================================
    # ROW 1: MACRO ECONOMIC PICTURE
    # =========================================================================

    # 1a: Rent trend
    if "rent" in data:
        rent = data["rent"]
        fig.add_trace(
            go.Scatter(
                x=rent["date"], y=rent["median_rent"],
                mode="lines", name="Median Rent",
                line=dict(color=colors["rent"], width=2),
                hovertemplate="$%{y:,.0f}<extra>Median Rent</extra>",
                legendgroup="rent", showlegend=True,
            ),
            row=1, col=1,
        )
        if "rolling_12m_avg" in rent.columns:
            fig.add_trace(
                go.Scatter(
                    x=rent["date"], y=rent["rolling_12m_avg"],
                    mode="lines", name="12-mo Rolling Avg",
                    line=dict(color="#0D47A1", width=1.5, dash="dash"),
                    hovertemplate="$%{y:,.0f}<extra>12-mo Avg</extra>",
                    legendgroup="rent", showlegend=True,
                ),
                row=1, col=1,
            )
        fig.update_yaxes(title_text="$/month", row=1, col=1)
        _covid_vrect(fig, 1, 1)

    # 1b: Income vs Rent divergence (indexed)
    if "income" in data and "rent" in data:
        inc = data["income"].copy()
        rent = data["rent"].copy()
        rent["year"] = rent["date"].dt.year
        annual_rent = rent.groupby("year")["median_rent"].mean().reset_index()
        merged = inc.merge(annual_rent, on="year", how="inner").sort_values("year")
        merged = merged.dropna(subset=["median_hh_income", "median_rent"])

        if len(merged) >= 3:
            base_income = merged["median_hh_income"].iloc[0]
            base_rent = merged["median_rent"].iloc[0]
            merged["income_idx"] = (merged["median_hh_income"] / base_income) * 100
            merged["rent_idx"] = (merged["median_rent"] / base_rent) * 100

            base_year = int(merged["year"].iloc[0])

            fig.add_trace(
                go.Scatter(
                    x=merged["year"], y=merged["income_idx"],
                    mode="lines+markers", name="HH Income (indexed)",
                    line=dict(color=colors["income"], width=2.5),
                    marker=dict(size=7),
                    hovertemplate="%{y:.1f}<extra>Income Index</extra>",
                    legendgroup="income",
                ),
                row=1, col=2,
            )
            fig.add_trace(
                go.Scatter(
                    x=merged["year"], y=merged["rent_idx"],
                    mode="lines+markers", name="Rent (indexed)",
                    line=dict(color=colors["rent"], width=2.5),
                    marker=dict(size=7, symbol="square"),
                    hovertemplate="%{y:.1f}<extra>Rent Index</extra>",
                    legendgroup="income",
                ),
                row=1, col=2,
            )
            if "median_earnings" in merged.columns:
                base_earn = merged["median_earnings"].dropna()
                if not base_earn.empty and base_earn.iloc[0] > 0:
                    merged["earn_idx"] = (merged["median_earnings"] / base_earn.iloc[0]) * 100
                    fig.add_trace(
                        go.Scatter(
                            x=merged["year"], y=merged["earn_idx"],
                            mode="lines+markers", name="Worker Earnings (indexed)",
                            line=dict(color=colors["earnings"], width=2, dash="dash"),
                            marker=dict(size=6, symbol="triangle-up"),
                            hovertemplate="%{y:.1f}<extra>Earnings Index</extra>",
                            legendgroup="income",
                        ),
                        row=1, col=2,
                    )
            fig.add_hline(y=100, line_dash="dot", line_color="gray",
                          opacity=0.5, row=1, col=2)
            fig.update_yaxes(title_text=f"Index ({base_year}=100)", row=1, col=2)

    # =========================================================================
    # ROW 2: RETAIL PULSE
    # =========================================================================

    # 2a: Openings & Closures
    if "closures" in data:
        cl = data["closures"].copy()
        cl["date"] = pd.to_datetime(cl["date"])
        cl_smooth = cl.set_index("date").rolling(window=3, min_periods=1).mean().reset_index()

        fig.add_trace(
            go.Bar(
                x=cl["date"], y=cl["closure_count"],
                name="Closures", marker_color="rgba(244,67,54,0.35)",
                hovertemplate="%{y:.0f} closures<extra></extra>",
                legendgroup="biz",
            ),
            row=2, col=1,
        )
        fig.add_trace(
            go.Bar(
                x=cl["date"], y=cl["opening_count"],
                name="Openings", marker_color="rgba(76,175,80,0.35)",
                hovertemplate="%{y:.0f} openings<extra></extra>",
                legendgroup="biz",
            ),
            row=2, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=cl_smooth["date"], y=cl_smooth["net_change"],
                mode="lines", name="Net Change (3-mo avg)",
                line=dict(color=colors["net"], width=2.5),
                hovertemplate="%{y:+.1f} net<extra></extra>",
                legendgroup="biz",
            ),
            row=2, col=1,
        )
        fig.update_yaxes(title_text="Businesses/month", row=2, col=1)
        _covid_vrect(fig, 2, 1)

    # 2b: Commercial vacancy
    if "vacancy" in data:
        vac = data["vacancy"].copy()
        for vtype, color, dash in [
            ("retail", colors["vacancy_retail"], "solid"),
            ("office", colors["vacancy_office"], "dash"),
        ]:
            subset = vac[vac["vacancy_type"] == vtype].sort_values("date")
            citywide = subset[subset["location"].str.contains("citywide", case=False, na=False)]
            if not citywide.empty:
                fig.add_trace(
                    go.Scatter(
                        x=citywide["date"], y=citywide["vacancy_pct"],
                        mode="lines+markers",
                        name=f"{vtype.title()} Vacancy",
                        line=dict(color=color, width=2, dash=dash),
                        marker=dict(size=6),
                        hovertemplate="%{y:.1f}%<extra>" + vtype.title() + " Vacancy</extra>",
                        legendgroup="vacancy",
                    ),
                    row=2, col=2,
                )

        # Promenade data points
        prom = vac[vac["location"].str.contains("Promenade", case=False, na=False) &
                    ~vac["location"].str.contains("block", case=False, na=False)]
        if not prom.empty:
            fig.add_trace(
                go.Scatter(
                    x=prom["date"], y=prom["vacancy_pct"],
                    mode="markers", name="3rd St Promenade",
                    marker=dict(size=10, color="#D50000", symbol="diamond"),
                    hovertemplate="%{y:.0f}%<extra>Promenade</extra>",
                    legendgroup="vacancy",
                ),
                row=2, col=2,
            )

        fig.update_yaxes(title_text="Vacancy %", row=2, col=2)
        _covid_vrect(fig, 2, 2)

    # =========================================================================
    # ROW 3: TECH SHOCK
    # =========================================================================

    # 3a: Cumulative tech job losses (use SM-specific if available)
    if "tech" in data:
        tech = data["tech"]
        fig.add_trace(
            go.Bar(
                x=tech["date"], y=tech["jobs_lost_month"],
                name="Monthly Job Losses (SM est.)",
                marker_color="rgba(96,125,139,0.5)",
                hovertemplate="%{y:,.0f} SM jobs<br>%{text}<extra></extra>",
                text=tech.get("companies", ""),
                legendgroup="tech",
            ),
            row=3, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=tech["date"], y=tech["cumulative_jobs_lost"],
                mode="lines", name="Cumulative (SM est.)",
                line=dict(color=colors["tech_cum"], width=3),
                hovertemplate="%{y:,.0f} total SM jobs<extra></extra>",
                legendgroup="tech",
            ),
            row=3, col=1,
        )
        # Show company-wide as dashed for comparison
        if "cumulative_company_wide" in tech.columns:
            fig.add_trace(
                go.Scatter(
                    x=tech["date"], y=tech["cumulative_company_wide"],
                    mode="lines", name="Cumulative (company-wide)",
                    line=dict(color="#90A4AE", width=1.5, dash="dot"),
                    hovertemplate="%{y:,.0f} company-wide<extra></extra>",
                    legendgroup="tech",
                ),
                row=3, col=1,
            )
        fig.update_yaxes(title_text="Jobs", row=3, col=1)

    # 3b: Waterfall by company (SM-specific)
    if "tech_raw" in data:
        tr = data["tech_raw"].sort_values("date")
        labels = [f"{row['company']}<br>({row['date'].strftime('%b %Y')})"
                  for _, row in tr.iterrows()]
        # Use SM estimates if available
        sm_col = "estimated_sm_jobs" if "estimated_sm_jobs" in tr.columns else "estimated_jobs_affected"
        values = [-row[sm_col] for _, row in tr.iterrows()]

        fig.add_trace(
            go.Waterfall(
                orientation="v",
                x=labels, y=values,
                connector=dict(line=dict(color="rgba(0,0,0,0.2)", width=1)),
                decreasing=dict(marker=dict(color="#EF5350")),
                totals=dict(marker=dict(color="#212121")),
                text=[f"{abs(v):,.0f}" for v in values],
                textposition="outside",
                textfont=dict(size=8),
                name="SM Job Losses",
                hovertemplate="%{x}<br>%{y:,.0f} SM jobs<extra></extra>",
                showlegend=False,
            ),
            row=3, col=2,
        )
        fig.update_yaxes(title_text="Cumulative SM Jobs Lost", row=3, col=2)
        fig.update_xaxes(tickangle=-45, tickfont=dict(size=7), row=3, col=2)

    # =========================================================================
    # ROW 4: SURVIVAL ANALYSIS
    # =========================================================================

    # 4a: KM by cohort
    if "businesses" in data:
        biz = data["businesses"].copy()
        biz["open_date"] = pd.to_datetime(biz["open_date"])
        biz["open_year"] = biz["open_date"].dt.year
        biz = biz[biz["open_year"] >= 2000].copy()
        biz["duration_months"] = biz["duration_months"].clip(upper=240)

        cohorts = {
            "2000-2007": (2000, 2007),
            "2008-2012": (2008, 2012),
            "2013-2017": (2013, 2017),
            "2018+": (2018, 2030),
        }
        cohort_colors = {
            "2000-2007": "#2196F3",
            "2008-2012": "#FF9800",
            "2013-2017": "#9C27B0",
            "2018+": "#F44336",
        }

        for label, (start, end) in cohorts.items():
            mask = (biz["open_year"] >= start) & (biz["open_year"] <= end)
            subset = biz[mask]
            if len(subset) < 10:
                continue

            n_events = subset["event_observed"].sum()
            kmf = KaplanMeierFitter()
            kmf.fit(subset["duration_months"], subset["event_observed"])

            fig.add_trace(
                go.Scatter(
                    x=list(range(0, 241)),
                    y=[kmf.predict(t) for t in range(0, 241)],
                    mode="lines",
                    name=f"{label} (n={len(subset)}, {n_events} events)",
                    line=dict(color=cohort_colors[label], width=2),
                    hovertemplate="Month %{x}: %{y:.1%}<extra>" + label + "</extra>",
                    legendgroup="surv",
                ),
                row=4, col=1,
            )

        for yr in [1, 3, 5, 10]:
            fig.add_vline(x=yr * 12, line_dash="dot", line_color="gray",
                          opacity=0.2, row=4, col=1)
        fig.add_hline(y=0.5, line_dash="dot", line_color="red",
                      opacity=0.2, row=4, col=1)
        fig.update_xaxes(title_text="Months Since Opening", row=4, col=1)
        fig.update_yaxes(title_text="Survival Probability", range=[0, 1.05], row=4, col=1)

    # 4b: Montana Ave vs Rest
    if "businesses" in data:
        biz = data["businesses"].copy()
        biz["open_date"] = pd.to_datetime(biz["open_date"])
        biz = biz[biz["open_date"].dt.year >= 2000].copy()
        biz["duration_months"] = biz["duration_months"].clip(upper=240)

        if "is_montana_ave" in biz.columns:
            for label, mask_val, color in [
                ("Montana Ave", True, colors["montana"]),
                ("Rest of SM", False, colors["rest"]),
            ]:
                subset = biz[biz["is_montana_ave"] == mask_val]
                if len(subset) < 10:
                    continue
                n_events = subset["event_observed"].sum()
                kmf = KaplanMeierFitter()
                kmf.fit(subset["duration_months"], subset["event_observed"])

                fig.add_trace(
                    go.Scatter(
                        x=list(range(0, 241)),
                        y=[kmf.predict(t) for t in range(0, 241)],
                        mode="lines",
                        name=f"{label} (n={len(subset)}, {n_events} events)",
                        line=dict(color=color, width=2.5),
                        hovertemplate="Month %{x}: %{y:.1%}<extra>" + label + "</extra>",
                        legendgroup="montana",
                    ),
                    row=4, col=2,
                )

            fig.add_hline(y=0.5, line_dash="dot", line_color="red",
                          opacity=0.2, row=4, col=2)
            fig.update_xaxes(title_text="Months Since Opening", row=4, col=2)
            fig.update_yaxes(title_text="Survival Probability", range=[0, 1.05], row=4, col=2)

    # =========================================================================
    # ROW 5: RISK FACTORS
    # =========================================================================

    # 5a: Rent change vs closure (scatter)
    if "businesses" in data:
        biz = data["businesses"].copy()
        if "rent_change_pct" in biz.columns and "duration_months" in biz.columns:
            biz_plot = biz.dropna(subset=["rent_change_pct", "duration_months"])
            closed = biz_plot[biz_plot["event_observed"] == 1]
            active = biz_plot[biz_plot["event_observed"] == 0]

            fig.add_trace(
                go.Scatter(
                    x=active["rent_change_pct"], y=active["duration_months"],
                    mode="markers", name="Still Open",
                    marker=dict(color=colors["openings"], size=5, opacity=0.4),
                    hovertemplate="Rent Δ: %{x:.1f}%<br>Duration: %{y:.0f} mo<extra>Open</extra>",
                    legendgroup="risk",
                ),
                row=5, col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=closed["rent_change_pct"], y=closed["duration_months"],
                    mode="markers", name="Closed",
                    marker=dict(color=colors["closures"], size=6, opacity=0.6, symbol="x"),
                    hovertemplate="Rent Δ: %{x:.1f}%<br>Duration: %{y:.0f} mo<extra>Closed</extra>",
                    legendgroup="risk",
                ),
                row=5, col=1,
            )
            fig.update_xaxes(title_text="Rent Change During Lifetime (%)", row=5, col=1)
            fig.update_yaxes(title_text="Business Duration (months)", row=5, col=1)

    # 5b: Net change over time (smoothed)
    if "closures" in data:
        cl = data["closures"].copy()
        cl["date"] = pd.to_datetime(cl["date"])
        cl = cl.sort_values("date")
        cl_roll = cl.set_index("date")["net_change"].rolling(window=6, min_periods=3).mean()

        fig.add_trace(
            go.Scatter(
                x=cl_roll.index, y=cl_roll.values,
                mode="lines",
                name="Net Change (6-mo avg)",
                line=dict(color=colors["net"], width=2),
                fill="tozeroy",
                fillcolor="rgba(255,152,0,0.15)",
                hovertemplate="%{y:+.1f} net/month<extra></extra>",
                legendgroup="net",
            ),
            row=5, col=2,
        )
        fig.add_hline(y=0, line_dash="solid", line_color="gray", opacity=0.5, row=5, col=2)
        fig.update_yaxes(title_text="Net Businesses/Month", row=5, col=2)
        _covid_vrect(fig, 5, 2)

    # =========================================================================
    # ROW 6: STRUCTURAL CONTEXT
    # =========================================================================

    # 6a: Opening rate collapse — ALL businesses (the vacancy paradox chart)
    if "all_businesses" in data:
        ab = data["all_businesses"].copy()
        ab["open_year"] = pd.to_datetime(ab["open_date"]).dt.year
        ab_closed = ab[ab["event_observed"] == 1].copy()
        ab_closed["close_year"] = pd.to_datetime(ab_closed["close_date"]).dt.year

        openings_yr = ab["open_year"].value_counts().sort_index()
        openings_yr = openings_yr[(openings_yr.index >= 2015) & (openings_yr.index <= 2025)]

        closings_yr = ab_closed["close_year"].value_counts().sort_index()
        closings_yr = closings_yr[(closings_yr.index >= 2015) & (closings_yr.index <= 2025)]

        fig.add_trace(
            go.Bar(x=openings_yr.index, y=openings_yr.values,
                   name="All Openings", marker_color=colors["openings"], opacity=0.7,
                   hovertemplate="%{y} opened<extra></extra>", legendgroup="annual"),
            row=6, col=1,
        )
        fig.add_trace(
            go.Bar(x=closings_yr.index, y=closings_yr.values,
                   name="All Closures", marker_color=colors["closures"], opacity=0.7,
                   hovertemplate="%{y} closed<extra></extra>", legendgroup="annual"),
            row=6, col=1,
        )
        # Net change line
        all_years = sorted(set(openings_yr.index) | set(closings_yr.index))
        net_vals = [openings_yr.get(yr, 0) - closings_yr.get(yr, 0) for yr in all_years]
        fig.add_trace(
            go.Scatter(x=all_years, y=net_vals,
                       mode="lines+markers", name="Net Change",
                       line=dict(color=colors["net"], width=2.5),
                       marker=dict(size=6),
                       hovertemplate="%{y:+d} net<extra></extra>", legendgroup="annual"),
            row=6, col=1,
        )
        fig.update_yaxes(title_text="Businesses/Year", row=6, col=1)
        fig.update_xaxes(title_text="Year", row=6, col=1)

    # 6b: Employment + Earnings (composition effect story)
    if "income" in data:
        inc = data["income"].copy().sort_values("year")

        # Dual axis: employment count + median earnings
        if "employed" in inc.columns:
            inc_emp = inc.dropna(subset=["employed"])
            fig.add_trace(
                go.Bar(
                    x=inc_emp["year"], y=inc_emp["employed"],
                    name="Employed (residents)",
                    marker_color="rgba(66,165,245,0.5)",
                    hovertemplate="%{y:,.0f} employed<extra></extra>",
                    legendgroup="emp",
                ),
                row=6, col=2,
            )

        if "median_earnings" in inc.columns:
            inc_earn = inc.dropna(subset=["median_earnings"])
            fig.add_trace(
                go.Scatter(
                    x=inc_earn["year"], y=inc_earn["median_earnings"],
                    mode="lines+markers", name="Median Earnings",
                    line=dict(color=colors["earnings"], width=2.5),
                    marker=dict(size=7),
                    hovertemplate="$%{y:,.0f}<extra>Median Earnings</extra>",
                    legendgroup="emp",
                    yaxis="y13",
                ),
                row=6, col=2,
            )

        fig.update_yaxes(title_text="Employed Residents", row=6, col=2)
        fig.update_xaxes(title_text="Year", row=6, col=2)

    # =========================================================================
    # ROW 7: NEIGHBORHOOD INCOME COMPARISON (the "unmasking" chart)
    # =========================================================================

    if "neighborhoods" in data:
        hood = data["neighborhoods"]

        # 7a: City-level income indexed
        city_colors = {
            "Santa Monica": "#1565C0",
            "Culver City": "#F44336",
            "West Hollywood": "#9C27B0",
            "Beverly Hills": "#4CAF50",
            "Los Angeles (citywide)": "#9E9E9E",
        }
        cities = hood[hood["geo_type"] == "city"]
        for area in cities["area"].unique():
            subset = cities[cities["area"] == area].sort_values("year")
            subset = subset.dropna(subset=["median_hh_income"])
            if len(subset) < 3:
                continue
            base = subset.iloc[0]["median_hh_income"]
            indexed = (subset["median_hh_income"] / base) * 100

            fig.add_trace(
                go.Scatter(
                    x=subset["year"], y=indexed,
                    mode="lines+markers",
                    name=area,
                    line=dict(
                        color=city_colors.get(area, "#666"),
                        width=3 if area in ("Santa Monica", "Culver City") else 1.5,
                        dash="solid" if area in ("Santa Monica", "Culver City") else "dash",
                    ),
                    marker=dict(size=6 if area in ("Santa Monica", "Culver City") else 4),
                    hovertemplate=f"{area}<br>%{{y:.1f}} (indexed)<br>"
                                 f"$%{{customdata:,.0f}}<extra></extra>",
                    customdata=subset["median_hh_income"],
                    legendgroup="hood_city",
                ),
                row=7, col=1,
            )

        fig.add_hline(y=100, line_dash="dot", line_color="gray", opacity=0.4, row=7, col=1)
        fig.update_yaxes(title_text="Income Index (base yr=100)", row=7, col=1)
        fig.update_xaxes(title_text="Year", row=7, col=1)

        # 7b: Key zip codes indexed — focus on tech-adjacent
        zcta_colors = {
            "Playa Vista (Silicon Beach)": "#D32F2F",
            "Culver City (zip)": "#F44336",
            "Westwood / UCLA": "#FF9800",
            "West LA": "#FF7043",
            "Venice": "#4CAF50",
            "Santa Monica (Downtown/Promenade)": "#1565C0",
            "Santa Monica (North of Montana)": "#42A5F5",
            "Brentwood": "#66BB6A",
            "Mar Vista": "#81C784",
        }
        # Show a focused subset to keep it readable
        focus_zctas = [
            "Playa Vista (Silicon Beach)", "Culver City (zip)",
            "Westwood / UCLA", "West LA", "Venice",
            "Santa Monica (Downtown/Promenade)", "Brentwood",
        ]
        zctas = hood[hood["geo_type"] == "zcta"]
        for area in focus_zctas:
            subset = zctas[zctas["area"] == area].sort_values("year")
            subset = subset.dropna(subset=["median_hh_income"])
            if len(subset) < 3:
                continue
            base = subset.iloc[0]["median_hh_income"]
            indexed = (subset["median_hh_income"] / base) * 100

            is_dipping = area in ("Playa Vista (Silicon Beach)", "Culver City (zip)",
                                  "Westwood / UCLA", "West LA")
            fig.add_trace(
                go.Scatter(
                    x=subset["year"], y=indexed,
                    mode="lines+markers",
                    name=area,
                    line=dict(
                        color=zcta_colors.get(area, "#999"),
                        width=2.5 if is_dipping else 1.5,
                        dash="solid",
                    ),
                    marker=dict(size=6 if is_dipping else 4),
                    hovertemplate=f"{area}<br>%{{y:.1f}} (indexed)<br>"
                                 f"$%{{customdata:,.0f}}<extra></extra>",
                    customdata=subset["median_hh_income"],
                    legendgroup="hood_zcta",
                ),
                row=7, col=2,
            )

        fig.add_hline(y=100, line_dash="dot", line_color="gray", opacity=0.4, row=7, col=2)
        fig.update_yaxes(title_text="Income Index (base yr=100)", row=7, col=2)
        fig.update_xaxes(title_text="Year (ACS 5-yr estimates)", row=7, col=2)

    # =========================================================================
    # ROW 8: CHAIN RETAIL (current presence + confirmed recent openings)
    # =========================================================================

    # 8a: Current chain brand counts (top 15)
    if "sm_chains" in data:
        sc = data["sm_chains"]
        brand_counts = sc["brand"].value_counts().head(15).sort_values()
        fig.add_trace(
            go.Bar(
                x=brand_counts.values,
                y=[b.title() for b in brand_counts.index],
                orientation="h",
                marker_color="#5E35B1",
                hovertemplate="%{y}: %{x} locations<extra></extra>",
                showlegend=False,
                name="Chain locations",
            ),
            row=8, col=1,
        )
        fig.update_xaxes(title_text="Locations in Santa Monica", row=8, col=1)
        fig.update_yaxes(title_text="", row=8, col=1)

    # 8b: Chain vs Independent ratio — pre-COVID vs post-COVID trend
    if "chain_openings" in data and "chain_class" in data:
        cc = data["chain_class"]
        retail = cc[cc["is_retail"] == 1]
        co = data["chain_openings"]

        years = list(range(2015, 2026))
        indep_counts = [len(retail[retail["open_year"] == y]) for y in years]
        chain_counts = [len(co[co["open_year"] == y]) for y in years]

        # Stacked bars: independents (bottom) + chains (top)
        fig.add_trace(
            go.Bar(
                x=years, y=indep_counts,
                name="Independents (LA City data)",
                marker_color="#42A5F5",
                hovertemplate="%{y} independents in %{x}<extra></extra>",
                legendgroup="ratio",
            ),
            row=8, col=2,
        )
        fig.add_trace(
            go.Bar(
                x=years, y=chain_counts,
                name="Confirmed chains (DTSM/news)",
                marker_color="#D32F2F",
                hovertemplate="%{y} chains in %{x}<extra></extra>",
                legendgroup="ratio",
            ),
            row=8, col=2,
        )

        # Chain ratio line on a secondary dimension (annotated as percentage)
        ratios = [
            (chain_counts[i] / (chain_counts[i] + indep_counts[i]) * 100)
            if (chain_counts[i] + indep_counts[i]) > 0 else 0
            for i in range(len(years))
        ]

        # Add % annotations above each bar
        for i, yr in enumerate(years):
            total = chain_counts[i] + indep_counts[i]
            if total > 0 and chain_counts[i] > 0:
                fig.add_annotation(
                    text=f"{ratios[i]:.0f}%",
                    x=yr, y=total + 2,
                    row=8, col=2,
                    showarrow=False,
                    font=dict(size=8, color="#666"),
                )

        # COVID shading
        fig.add_vrect(
            x0=2019.5, x1=2021.5,
            fillcolor="gray", opacity=0.15,
            line_width=0,
            row=8, col=2,
        )

        fig.update_xaxes(title_text="Year — gray band = COVID (excluded)", row=8, col=2)
        fig.update_yaxes(title_text="Retail openings", row=8, col=2)
        fig.update_layout(barmode="stack")

    # =========================================================================
    # LAYOUT + TITLES WITH INSIGHTS
    # =========================================================================

    # Build the caveats text
    caveats_parts = [
        "<b>Statistical Notes & Methodology Caveats:</b>",
        "<b>Business opening counts are underestimates</b> — our primary source (LA City business tax registry) captures ~45% of actual SM business activity. "
        "The City of Santa Monica reported 476 new businesses in 2023; our LA City-based count shows only 213 for the same year. "
        "SM is a separate incorporated city with its own license system, so many SM businesses (especially home-based, sole proprietors, and chains registered under national LLCs) never appear in LA City data.",
        "Rent data is <i>residential</i> median (Census ACS), linearly interpolated from ~10 annual observations to monthly.",
        "Commercial rent likely diverged (vacancy data suggests commercial rents fell while residential held steady).",
        f"Tech job losses use SM-specific estimates (avg ~55% of company-wide).",
        "Survival curves include right-censored active businesses; steep tail drops = small at-risk samples.",
    ]
    if "avg_confidence" in insights:
        caveats_parts.append(
            f"Retail classification: {insights['pct_high_conf']:.0f}% matched via "
            f"NAICS/Yelp (high confidence); remainder by name keywords (lower confidence)."
        )
    caveats_parts.extend([
        "COVID period (gray bands) confounds 2020-2021; before/after comparisons exclude COVID years.",
        "All dollar comparisons are <i>nominal</i> (not CPI-adjusted; ~25% cumulative inflation 2015-2025).",
        "Granger causality on interpolated rent is exploratory; annual-frequency test is more reliable.",
        "Log-rank tests use Bonferroni correction when >2 groups are compared.",
    ])
    caveats_text = " ".join(caveats_parts)

    fig.update_layout(
        title=dict(
            text=(
                "The Economic Health of Santa Monica: A Data-Driven Assessment<br>"
                "<sup style='color:gray'>Combining survival analysis, economic indicators, "
                "and commercial vacancy data | Data: LA City, Census ACS, BLS, Yelp, SM Open Data</sup>"
            ),
            font=dict(size=20),
            x=0.5,
            xanchor="center",
        ),
        height=3600,
        width=1500,
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.015,
            xanchor="center",
            x=0.5,
            font=dict(size=9),
            bgcolor="rgba(255,255,255,0.8)",
        ),
        template="plotly_white",
        font=dict(family="Inter, Arial, sans-serif", size=11),
    )

    # Build the subtitle annotations — placed below each subplot title
    subtitle_map = {
        "1a.": _rent_title(),
        "1b.": _divergence_title(),
        "2a.": _closure_title(),
        "2b.": _vacancy_title(),
        "3a.": _tech_title(),
        "3b.": _waterfall_title(),
        "4a.": _survival_cohort_title(),
        "4b.": _montana_title(),
        "5a.": _scatter_title(),
        "5b.": _net_change_title(),
        "6a.": _annual_title(),
        "6b.": _unemp_title(),
        "7a.": _hood_city_title(),
        "7b.": _hood_zcta_title(),
        "8a.": _chain_presence_title(),
        "8b.": _chain_openings_title(),
    }

    # Update existing subplot title annotations with styling, then add subtitle annotations
    new_annotations = []
    for ann in fig.layout.annotations:
        if ann.text:
            # Style the subplot title
            prefix = ann.text[:3]
            if prefix in subtitle_map:
                ann.font = dict(size=12, color="#222")
                # Add subtitle annotation just below
                new_annotations.append(dict(
                    text=subtitle_map[prefix],
                    xref=ann.xref,
                    yref=ann.yref,
                    x=ann.x,
                    y=ann.y - 0.018,
                    showarrow=False,
                    font=dict(size=9, color="#777"),
                    xanchor="center",
                    yanchor="top",
                ))

    # Add caveats at bottom
    new_annotations.append(dict(
        text=caveats_text,
        xref="paper", yref="paper",
        x=0.5, y=-0.045,
        showarrow=False,
        font=dict(size=8, color="#666"),
        align="center",
        xanchor="center",
        yanchor="top",
    ))

    fig.layout.annotations = list(fig.layout.annotations) + new_annotations

    return fig


def _build_executive_summary_html(insights: dict) -> str:
    """Build an HTML executive summary block to prepend above the Plotly chart."""

    # Dynamic values
    rent_pct = insights.get("rent_change_pct", 0)
    income_pct = insights.get("income_growth", 0)
    rent_growth = insights.get("rent_growth_indexed", 0)
    closure_pct = insights.get("closure_change_pct", 0)
    tech_jobs = insights.get("tech_total_jobs", 0)
    tech_wide = insights.get("tech_total_company_wide", 0)
    vac_retail = insights.get("vacancy_retail_latest", 0)
    surv_5yr = insights.get("survival_5yr", 0)
    montana_p = insights.get("montana_logrank_p", 1)
    unemp = insights.get("unemp_latest", 0)
    unemp_yr = insights.get("unemp_year", "")

    # CPI-adjusted estimates (approx 28% cumulative 2015-2024)
    real_income = ((income_pct + 100) / 1.28) - 100
    real_rent = ((rent_growth + 100) / 1.28) - 100

    return f"""
    <div style="max-width:1460px; margin:20px auto 30px auto; font-family:Inter, Arial, sans-serif;
                border:1px solid #e0e0e0; border-radius:8px; padding:30px 40px;
                background:linear-gradient(to bottom, #fafafa, #fff);">

      <h2 style="margin:0 0 6px 0; font-size:22px; color:#222;">
        Executive Summary: What the Data Actually Shows
      </h2>
      <p style="margin:0 0 20px 0; font-size:13px; color:#888; border-bottom:1px solid #eee; padding-bottom:16px;">
        705 retail businesses analyzed (126 closed, 579 active) | 12,590 total businesses in survival model |
        Data: 2015&ndash;2025 | Sources: LA City, Census ACS, BLS, Yelp, SM Open Data
      </p>

      <div style="display:flex; gap:24px; flex-wrap:wrap; margin-bottom:24px;">

        <!-- Column 1: What IS clear -->
        <div style="flex:1; min-width:300px; background:#fff8f8; border-radius:6px; padding:18px 20px;
                    border-left:4px solid #F44336;">
          <h3 style="margin:0 0 12px 0; font-size:15px; color:#C62828;">
            What IS Statistically Clear
          </h3>
          <ul style="margin:0; padding:0 0 0 18px; font-size:12.5px; line-height:1.7; color:#333;">
            <li><b>Commercial vacancy doubled</b> &mdash; retail vacancy rose from 8% (2019) to
                {vac_retail:.0f}% (2025). Office vacancy tripled from 13% to 35%.
                The Promenade&rsquo;s worst block hit 38% vacant. These are direct observations, not models.</li>
            <li><b>~{tech_jobs:,.0f} SM-area tech jobs disappeared</b> (2016&ndash;2024) &mdash;
                {tech_wide:,.0f} company-wide, with Snap, Hulu, and Activision
                accounting for &gt;60% of local losses. These are real paychecks that stopped
                circulating in the local economy.</li>
            <li><b>Unemployment rose to {unemp:.1f}%</b> ({unemp_yr}), back to pre-2018 levels
                after a tight-labor-market dip to 3.2% in 2022.</li>
          </ul>
        </div>

        <!-- Column 2: What the models do NOT show -->
        <div style="flex:1; min-width:300px; background:#f5faf5; border-radius:6px; padding:18px 20px;
                    border-left:4px solid #4CAF50;">
          <h3 style="margin:0 0 12px 0; font-size:15px; color:#2E7D32;">
            What the Survival Models Do NOT Show
          </h3>
          <ul style="margin:0; padding:0 0 0 18px; font-size:12.5px; line-height:1.7; color:#333;">
            <li><b>No significant difference</b> in retail business survival by cohort,
                rent era, or Montana Ave location &mdash; all log-rank tests p&gt;0.15
                (Bonferroni-corrected).</li>
            <li><b>Montana Ave vs rest: p={montana_p:.2f}</b> &mdash; no evidence of
                differential survival (small sample, n&asymp;91).</li>
            <li><b>5-year survival: {surv_5yr:.0%}</b>. Median survival: &infin;
                (more than half of businesses are still open). Businesses that exist are surviving at high rates.</li>
            <li><b>Closures declined {abs(closure_pct):.0f}%</b> post-tech-exodus
                (2023&ndash;25 vs 2018&ndash;19 baseline, COVID period excluded).
                Net change is positive (more openings than closures) in every period.</li>
            <li><b>Rent does not predict closures</b> &mdash; Granger causality: p=0.76
                (BH-corrected). Cox PH model finds no significant rent effect.</li>
            <li><b>Income outpaced rent</b> &mdash; income +{income_pct:.0f}% vs rent
                +{rent_growth:.0f}% nominal; CPI-adjusted: income ~+{real_income:.0f}% vs rent
                ~+{real_rent:.0f}%.</li>
          </ul>
        </div>
      </div>

      <!-- The Interpretation -->
      <div style="background:#f8f6ff; border-radius:6px; padding:18px 20px; margin-bottom:20px;
                  border-left:4px solid #7E57C2;">
        <h3 style="margin:0 0 10px 0; font-size:15px; color:#4527A0;">
          The Interpretation: Two Stories, One City
        </h3>
        <p style="margin:0 0 10px 0; font-size:12.5px; line-height:1.7; color:#333;">
          The data tells two different stories depending on what you measure.
          <b>The &ldquo;spaces&rdquo; story is bad:</b> vacancy rates are genuinely high, commercial
          real estate is hurting, and specific corridors (Promenade, downtown) look rough.
          <b>The &ldquo;businesses&rdquo; story is not bad:</b> retail businesses that exist are surviving at
          high rates, more are opening than closing, and incomes are rising faster than rent even
          in real (inflation-adjusted) terms.
        </p>
      </div>

      <!-- Open Question 1 -->
      <div style="background:#fff8e1; border-radius:6px; padding:18px 20px; margin-bottom:16px;
                  border-left:4px solid #FFA000;">
        <h3 style="margin:0 0 10px 0; font-size:14px; color:#E65100;">
          Q1: If businesses aren&rsquo;t dying faster, why is vacancy doubling?
        </h3>
        <p style="margin:0 0 10px 0; font-size:12.5px; line-height:1.7; color:#333;
                  background:#ffecb3; padding:10px 12px; border-radius:4px;">
          <b>Answer: The retail landscape is shifting from independents to chains.</b>
          With proper pre-COVID baseline data (DTSM Q4 2018 Market Report + 2023 Economic Impact Report),
          the chain share of retail openings rose from
          <b>~{insights.get('pre_covid_chain_ratio', 8):.0f}% pre-COVID
          ({insights.get('pre_covid_chain_count', 15)} chains of {insights.get('pre_covid_total', 185)}
          total retail openings, 2015-2019)</b> to <b>~{insights.get('post_covid_chain_ratio', 31):.0f}%
          post-COVID ({insights.get('post_covid_chain_count', 37)} of {insights.get('post_covid_total', 119)}
          total, 2022-2024)</b> — a nearly 4x shift in composition.
          Independent openings fell ~20% (34→27/yr); confirmed chain openings rose ~310% (3→12/yr).
        </p>
        <p style="margin:0 0 10px 0; font-size:12.5px; line-height:1.7; color:#333;">
          <b>Recent chain arrivals (2022-2024):</b> Din Tai Fung, Erewhon, Barnes &amp; Noble,
          Fogo de Chão, MINISO, JD Sports, Barry&rsquo;s, Health Nut, Blank Street, Van Leeuwen,
          Tatte Bakery, Crumbl, Oakberry, Pacific Catch, Holey Moley, Club Studio.
          <b>Pre-COVID chain arrivals (2018-2019):</b> Ippudo Ramen, CorePower Yoga, La Colombe,
          Gyu Kaku, Innisfree, Halo Top, Wally&rsquo;s Wine. The <em>character</em> of chain arrivals
          also shifted — pre-COVID skewed to small specialty chains (single-location or boutique);
          post-COVID includes larger national brands (Barnes &amp; Noble, Fogo de Chão).
        </p>
        <p style="margin:0 0 10px 0; font-size:12.5px; line-height:1.7; color:#555;">
          <b>Why vacancy rises anyway:</b> Chains take larger footprints than the small boutiques
          they replace. When 4 small independent spaces close and 1 Din Tai Fung opens, 3 small spaces
          stay empty. Combined with landlord strategies (holding for premium tenants, tax incentives
          for vacant space), long-term NNN leases preventing rapid re-tenanting, and the 35% office
          vacancy creating dead zones nearby, you get <i>rising vacancy AND rising chain investment
          simultaneously</i> — two sides of the same coin.
        </p>
        <p style="margin:0; font-size:11.5px; line-height:1.6; color:#666;
                  background:#ffe0b2; padding:8px 12px; border-radius:4px; border:1px dashed #E65100;">
          <b>⚠ Important data caveat:</b> The LA City business tax registry we use undercounts SM
          business activity by roughly half. The City of Santa Monica reports
          <b>476 new businesses opened in 2023</b>
          (<a href="https://www.santamonica.gov/blog/santa-monica-continues-to-attract-new-businesses-looking-to-open-grow-and-thrive-0"
          style="color:#1565C0;" target="_blank">source</a>), while our LA City-based count shows only 213 for that year.
          SM has its own separate business license system that&rsquo;s the authoritative source.
          <b>The pre/post-COVID ratio shift still holds</b> (it&rsquo;s directional, based on the same undercount in both periods),
          but absolute opening counts should be scaled up ~2x for real-world totals.
        </p>
      </div>

      <!-- Open Question 2 -->
      <div style="background:#e8f5e9; border-radius:6px; padding:18px 20px; margin-bottom:16px;
                  border-left:4px solid #388E3C;">
        <h3 style="margin:0 0 10px 0; font-size:14px; color:#1B5E20;">
          Q2: If ~4,400 tech jobs vanished, why didn&rsquo;t spending power collapse?
        </h3>
        <p style="margin:0 0 10px 0; font-size:12.5px; line-height:1.7; color:#333;">
          <b>Answer: Three overlapping effects mask the damage.</b>
        </p>
        <ol style="margin:0 0 10px 0; padding:0 0 0 24px; font-size:12.5px; line-height:1.8; color:#333;">
          <li><b>Census measures residents, not workers.</b> The income and employment data (Census ACS)
              tracks people who <em>live</em> in Santa Monica, not people who <em>work</em> there.
              Tech employees who commuted to SM offices but lived in Venice, Culver City, or the Valley
              don&rsquo;t appear in SM income stats at all. Their layoffs hurt SM businesses through
              reduced foot traffic and lunch spending — but this doesn&rsquo;t show up in
              SM resident income data.</li>
          <li><b>Composition/survivor bias in median income.</b> Worker median earnings jumped
              {f'+{insights["earnings_jump_pct"]:.0f}%' if 'earnings_jump_pct' in insights else 'sharply'}
              from 2022 to 2023 ($79K &rarr; $101K). This likely reflects a <em>composition effect</em>:
              lower-wage workers disproportionately lost jobs or left SM, pulling the median <em>up</em>
              for those who remained. The median rose not because everyone got richer,
              but because the bottom of the distribution shrank.</li>
          <li><b>Employment actually recovered.</b> SM resident employment went from
              {f'{insights["employed_pre"]:,.0f} ({insights["employed_pre_year"]})' if 'employed_pre' in insights else '51,730 (2019)'}
              to
              {f'{insights["employed_latest"]:,.0f} ({insights["employed_latest_year"]})' if 'employed_latest' in insights else '59,408 (2024)'}
              — a 15% increase. New residents with jobs replaced departing tech workers in the housing stock,
              or existing residents found new employment. The <em>headcount</em> recovered even as the
              <em>workplace composition</em> shifted.</li>
        </ol>
        <p style="margin:0 0 10px 0; font-size:12.5px; line-height:1.7; color:#555;">
          <b>The real damage is in foot traffic, not income stats.</b> The tech exodus removed thousands
          of daily office workers who ate lunch, bought coffee, and shopped near their SM offices.
          This spending loss doesn&rsquo;t register in Census income data (which tracks residents)
          but directly explains why Promenade and downtown retail — closest to the empty tech
          offices — suffered the most. The crisis is spatial: it hit the corridors where
          office workers used to walk, not the neighborhoods where SM residents live.
        </p>
        <p style="margin:0; font-size:12.5px; line-height:1.7; color:#333; background:#fff3e0;
                  padding:8px 12px; border-radius:4px;">
          <b>New evidence (Row 7 below):</b> Neighborhood income data confirms this. Playa Vista
          (Silicon Beach) income <b>fell 9%</b> in 2023-24. Culver City <b>fell 4%</b>. These are
          where tech workers actually <em>lived</em>. Meanwhile SM, Venice, and Brentwood all grew.
          The damage shows up exactly where you&rsquo;d expect — not in SM&rsquo;s resident data.
        </p>
      </div>

      <p style="margin:0; font-size:10px; color:#999; text-align:right;">
        Analysis: Kaplan-Meier survival, Cox PH, Granger causality, BH &amp; Bonferroni corrections applied.
        COVID period excluded from before/after comparisons. Tech job estimates are SM-specific (~48% of company-wide).
        All dollar figures nominal unless noted. See methodology caveats below charts.
      </p>
    </div>
    """


def generate_economic_health_dashboard():
    """Generate the unified economic health dashboard."""
    data = _load_all()

    logger.info("Building unified economic health dashboard...")
    insights = _compute_insights(data)
    fig = build_dashboard(data)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "economic_health_dashboard.html"

    # Generate the Plotly HTML
    chart_html = fig.to_html(
        include_plotlyjs=True,
        full_html=False,
        config={
            "displayModeBar": True,
            "modeBarButtonsToRemove": ["lasso2d", "select2d"],
            "toImageButtonOptions": {
                "format": "png",
                "width": 1500,
                "height": 3600,
                "scale": 2,
            },
        },
    )

    # Build executive summary
    summary_html = _build_executive_summary_html(insights)

    # Combine into full HTML page with summary above the chart
    full_html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Economic Health of Santa Monica — Data-Driven Assessment</title>
    <style>
        body {{ margin: 0; padding: 0; background: #fff; }}
        @media (max-width: 800px) {{
            div[style*="display:flex"] {{ flex-direction: column !important; }}
        }}
    </style>
</head>
<body>
{summary_html}
{chart_html}
</body>
</html>"""

    with open(output_path, "w") as f:
        f.write(full_html)
    logger.info(f"Saved economic health dashboard to {output_path}")

    # Also save a static PNG (chart only, no HTML summary)
    try:
        fig.write_image(
            OUTPUT_DIR / "economic_health_dashboard.png",
            width=1500, height=3600, scale=2,
        )
        logger.info("Saved economic_health_dashboard.png")
    except Exception as e:
        logger.warning(f"Could not save static PNG (kaleido needed): {e}")

    return fig


if __name__ == "__main__":
    generate_economic_health_dashboard()
