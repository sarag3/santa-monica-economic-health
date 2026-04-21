# CLAUDE.md

## Project Overview

Data-driven investigation into why Santa Monica's retail landscape is dying. Combines survival analysis on retail business licenses with rent trends, median income/earnings changes, and the 2022-2024 tech industry exodus (Snap, Hulu, Activision, Lionsgate, Bird, etc.) to understand the timing, magnitude, and drivers of decline. Focused on Montana Ave but covers Santa Monica broadly.

## Tech Stack

- **Python 3.12** with virtual env at `.venv/`
- **pandas / pyarrow** for data processing (parquet format for processed data)
- **lifelines** for survival analysis (Kaplan-Meier, Cox PH, time-varying Cox, AFT models)
- **statsmodels / scipy** for statistical tests (Granger causality, ADF, structural breaks)
- **plotly** for interactive dashboards (HTML output)
- **matplotlib / seaborn** for publication-quality static plots (PNG output)
- **requests** for API data collection
- **python-dotenv** for config management
- **thefuzz** for fuzzy matching businesses across data sources

## Commands

```bash
# Install (use python3, not python — python is not aliased on this system)
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"

# Run full pipeline
python3 scripts/collect_all.py && python3 scripts/process_all.py && python3 scripts/run_analysis.py

# Run individual collectors
python3 -m src.collectors.la_closed_businesses  # LA City closed businesses (primary survival data)
python3 -m src.collectors.city_licenses         # Santa Monica active licenses
python3 -m src.collectors.census_rent           # Census rent + income
python3 -m src.collectors.yelp_api              # Yelp business listings

# Tests / lint
pytest
ruff check src/ tests/
black src/ tests/
```

## Architecture

### Data Flow

```
collectors (API/web -> raw JSON/CSV)
  -> processing (clean, dedupe, build timelines, merge with rent/income -> parquet)
    -> analysis (survival models, Granger causality, tech impact -> results)
      -> visualization (interactive HTML dashboards + static PNG plots)
```

### Key Conventions

- Raw data goes in `data/raw/{source}/` — never modified after collection
- Manual/curated data in `data/manual/` (e.g., tech_departures.csv)
- Processed data is parquet format in `data/processed/`
- All API keys live in `.env` (gitignored), accessed via `config/settings.py`
- Collectors are independent modules — each can run standalone
- Processing depends on raw data; analysis depends on processed data
- Visualizations output to `output/plots/` (HTML for interactive, PNG for static)
- Analysis window: 2015-present (configured in `config/settings.py`)
- Only retail-relevant businesses are collected (filtered by category keywords)
- Yelp collector stores only analysis-relevant fields — no raw API payloads
- All collectors validate response structure and fail closed on malformed data

### Survival Analysis Specifics

- **Event**: business closure (location_end_date from LA City data)
- **Duration**: months from location_start_date to location_end_date (or to current date if censored)
- **Censoring**: 9,169 active businesses from LA City active dataset are right-censored (event_observed=0). Combined with 3,421 closed = 12,590 total businesses in survival model.
- **Covariates**: rent level (time-varying), median income, is_retail flag, cohort year, Montana Ave flag
- **Retail classification**: NAICS codes (where available) + Yelp API individual lookups (1,392 matched) + business name keywords. 807 retail businesses identified (142 closed + 665 active). Each record has `retail_classification_confidence` (3=NAICS/Yelp, 2=business_type, 1=name_keyword) and `retail_classification_method`. Active businesses avg 2.51/3 confidence vs closed at 2.00/3 — differential misclassification is tracked.
- **Person-period format**: Quarterly intervals (3-month periods) to reduce immortal time bias vs annual intervals.
- **Tech job estimates**: `estimated_sm_jobs` column uses SM-specific fractions (~48% of company-wide totals). Both SM and company-wide numbers tracked.
- **Statistical corrections**: Log-rank tests use Bonferroni correction for >2 groups. Granger causality uses BH correction across lags. Cox PH enforces proportional hazards assumption (falls back to stratified Cox if violated). Tech impact comparison excludes COVID-contaminated years (uses 2018-19 vs 2023-25).
- **Informative censoring**: `potentially_informative_censored` flag identifies active-in-city-data but closed-on-Yelp businesses.
- Use `lifelines` library conventions throughout — `duration_col`, `event_col` naming
- KM curves filtered to businesses opened 2000+, x-axis capped at 240 months (20 years)
- Tail note on cohort plots: steep drops at curve tails reflect small at-risk samples, not real trends

### Data Sources

- **LA City Open Data — closed** (`data.lacity.org`, dataset `tkh9-tssh`) — 3,474 closed Santa Monica businesses with `location_start_date` and `location_end_date`. Primary survival events.
- **LA City Open Data — active** (`data.lacity.org`, dataset `r4uk-afju`) — 9,171 active Santa Monica businesses with `location_start_date`. Right-censored observations for proper survival analysis.
- **LA City Open Data — NAICS lookup** (`data.lacity.org`, dataset `r4uk-afju` filtered to non-null NAICS) — 3,191 records with `primary_naics_description` for business type classification.
- **Santa Monica Open Data** (`data.santamonica.gov`, CKAN) — 14,825 active business licenses with `business_type`. Manually downloaded CSV in `data/manual/`.
- **Census Bureau ACS** — median rent, household income, worker earnings, employment/unemployment (annual, 2015+)
- **Yelp Fusion API** — individual business lookups for category classification (~3,000 API calls). Also search-based collection for geocoding (355 results).
- **BLS QCEW** (`data.bls.gov/cew/`) — Quarterly Census of Employment and Wages for LA County (FIPS 06037). Annual + quarterly data. Key sectors: Information/Tech (51), Retail (44-45), Food & Accommodation (72). No API key required.
- **Manual: tech departures** — hand-curated CSV of company layoffs/relocations (`data/manual/tech_departures.csv`)
- **Manual: commercial vacancy** — retail & office vacancy rates from news articles and reports (`data/manual/commercial_vacancy.csv`). Sources: LA Business Journal, SM Mirror, Downtown SM Inc, SMDP, illi CRE/CoStar.

### Key Processed Datasets

- `all_businesses.parquet` — full dataset: 12,590 businesses (closed + active) with is_retail flag
- `businesses.parquet` — retail-only subset: 807 businesses (142 closed + 665 active)
- `businesses_with_rent.parquet` — retail businesses enriched with rent/income at open/close dates
- `person_period.parquet` — long format for time-varying Cox (one row per business per quarter, ~890K records)
- `rent_residential.parquet` — monthly rent time series (Census ACS, interpolated to monthly)
- `income_timeseries.parquet` — annual income/earnings/employment from Census
- `tech_departures.parquet` — monthly aggregated tech job losses
- `monthly_closure_rate.parquet` — monthly business openings, closures, net change

### Key Visualizations

- `decline_timeline.html` — interactive 4-panel timeline (rent, closures, income, tech jobs)
- `tech_exodus_waterfall.html` — waterfall chart of job losses by company
- `business_map.html` — interactive map of open/closed businesses (if geocoded)
- `survival_by_era.png` — KM curves by opening cohort (2000-2007, 2008-2012, 2013-2017, 2018+)
- `income_vs_rent.png` — indexed divergence chart
- `before_after.png` — ~2018 vs ~2024 metric comparison
- `commercial_vacancy.png` — retail & office vacancy rates + Promenade block breakdown
- `crisis_summary.png` — compounding crisis: jobs, vacancy, reserves, revenue
- `tech_employment_impact.png` — tech sector employment, wages, and total wage bill (LA County)
- `economic_health_dashboard.html` — unified 12-panel narrative dashboard with dynamic insight subtitles

## Style

- Keep analysis code in `src/`, exploratory work in `notebooks/`
- Use loguru for logging, not print statements
- Rate-limit all API calls with tenacity retry + ratelimit decorators
- Store intermediate results as parquet, not CSV (better types, smaller files)
- Only store analysis-relevant fields from APIs — minimize stored data
- Validate all API responses before processing (fail closed on malformed data)
