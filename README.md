# Santa Monica Economic Health Analysis

A data-driven investigation into whether Santa Monica's retail landscape is actually dying, or whether the perception of decline reflects something more specific. Combines survival analysis on retail business licenses, rent and income trends, commercial vacancy data, and the 2022-2024 tech exodus to separate signal from narrative.

## Key Findings

### What IS statistically clear

- **Commercial vacancy doubled.** Retail vacancy rose from 8% (2019) to 16% (2025). Office vacancy tripled from 13% to 35%. The Promenade's worst block hit 38% vacant. These are direct observations from industry reports and city data.
- **~4,400 Santa Monica-area tech jobs disappeared (2016-2024).** 9,188 company-wide, with SM-specific estimates averaging ~48% of company-wide numbers. Snap, Hulu, and Activision account for >60% of local losses.
- **Unemployment rose from 3.2% (2022) to 6.1% (2024).** Back to pre-2018 levels after a tight-labor-market dip.

### What the survival models do NOT show

- **No statistically significant difference** in retail business survival by opening cohort, rent era, or Montana Ave location. All pairwise log-rank tests p > 0.15 (Bonferroni-corrected for 6 comparisons).
- **Montana Ave vs rest of Santa Monica: p = 0.90.** No evidence of differential survival, though small sample size (n~91) limits power.
- **5-year retail survival: 90%. Median survival: infinity** — meaning more than half of all retail businesses in the dataset are still open. Businesses that exist are surviving at high rates.
- **Closures declined ~31%** post-tech-exodus (2023-25 vs 2018-19 baseline, COVID period excluded). Net change is positive (more openings than closures) in every period measured.
- **Rent does not predict closures.** Granger causality: p = 0.76 (BH-corrected across 12 lags). Cox PH finds no significant rent hazard ratio.
- **Income outpaced rent.** Income +54% vs rent +47% nominal (2015-2024). CPI-adjusted: income ~+20% vs rent ~+15%.

### The interpretation

The data tells two different stories depending on what you measure:

**The "spaces" story is bad.** Vacancy rates are genuinely high, commercial real estate is hurting, and specific corridors (Promenade, downtown) look rough. This is real and visible.

**The "businesses" story is not bad.** Retail businesses that exist are surviving at high rates. More are opening than closing. Incomes are rising faster than rent even in real terms.

The disconnect is probably explained by: vacancy is concentrated in **specific corridors** (Promenade, downtown) and in **office space** (35% vacant), while the retail survival data spans all of Santa Monica. The tech exodus created empty office buildings and reduced foot traffic in specific areas, but it did not cause a citywide retail die-off.

### Resolving the paradoxes

**Q1: If businesses aren't dying faster, why is vacancy doubling?**

**Answer: Retail is shifting from independents to chains.** Using proper pre-COVID baseline data from the DTSM Q4 2018 Market Report (which lists specific new openings by name) and the DTSM 2023 Economic Impact Report (which lists 2023 new arrivals and 2024 coming-soon tenants), the chain share of retail openings rose dramatically:

| Period | Independents | Chains | Chain share |
|--------|-------------:|-------:|------------:|
| **Pre-COVID (2015-2019)** | 170 | 15 | **~8%** |
| **Post-COVID (2022-2024)** | 82 | 37 | **~31%** |

That's a **~4x shift in composition** (COVID 2020-2021 excluded as contaminated).

- Independent openings fell ~20% (34/yr → 27/yr)
- Confirmed chain openings rose ~310% (3/yr → 12/yr)
- The *character* of chains also shifted: pre-COVID arrivals were mostly small specialty chains (Ippudo Ramen, CorePower Yoga, Gyu Kaku, Halo Top); post-COVID includes larger national brands (Barnes & Noble, Fogo de Chão, Din Tai Fung, Erewhon, Barry's, JD Sports).

**Why vacancy rises anyway:** Chains take larger footprints than the small boutiques they replace. When 4 small independent spaces close and 1 Din Tai Fung opens, 3 small spaces stay empty. Combined with landlord strategies (holding for premium tenants, tax incentives for vacant space), long-term NNN leases preventing rapid re-tenanting, and the 35% office vacancy creating dead zones nearby, you get rising vacancy AND rising chain investment simultaneously — two sides of the same coin.

**Data caveat:** The LA City dataset systematically undercounts chains (franchise LLCs register under national entities). All counts above combine LA City independents with manually-curated chain openings from DTSM reports, news sources, and SM license data. Complete list: `data/manual/chain_openings.csv`.

**Q2: If ~4,400 tech jobs vanished, why didn't spending power collapse?**

Three overlapping effects mask the damage in the Census data:

1. **Census measures residents, not workers.** Income and employment data (Census ACS) tracks people who *live* in Santa Monica, not people who *work* there. Tech employees who commuted to SM offices but lived in Venice, Culver City, or the Valley don't appear in SM income stats at all. Their layoffs hurt SM businesses through reduced foot traffic and lunch spending — but this doesn't show up in SM resident income data.

2. **Composition/survivor bias in median income.** Worker median earnings jumped +27% from 2022 to 2023 ($79K → $101K). This likely reflects a *composition effect*: lower-wage workers disproportionately lost jobs or left SM, pulling the median *up* for those who remained. The median rose not because everyone got richer, but because the bottom of the distribution shrank.

3. **Employment actually recovered.** SM resident employment went from 51,730 (2019) to 59,408 (2024) — a 15% increase. New residents with jobs replaced departing tech workers in the housing stock, or existing residents found new employment.

**The real damage is in foot traffic, not income stats.** The tech exodus removed thousands of daily office workers who ate lunch, bought coffee, and shopped near their SM offices. This spending loss doesn't register in Census income data (which tracks residents) but directly explains why Promenade and downtown retail — closest to the empty tech offices — suffered the most.

**Neighborhood income data confirms this.** Census data for surrounding areas shows the income damage landing exactly where tech workers *lived*: Playa Vista (Silicon Beach) income **fell 9%** in 2023-2024, Culver City **fell 4%**, and Westwood dropped 4%. Meanwhile Santa Monica, Venice, and Brentwood all grew. The tech layoff damage is geographically concentrated in commuter-origin neighborhoods, not in SM — exactly what you'd expect if the workers commuted to SM offices but lived elsewhere.

## Chain vs Independent Data Sources

The LA City business dataset systematically undercounts chains. To answer "are recent openings chains or independents?", these are the data sources ranked by quality, cost, and effort:

### Free, public, high-value

| Source | What it provides | How to access |
|--------|-----------------|---------------|
| **[Downtown Santa Monica Inc. Annual Reports](https://downtownsm.com/data-and-research)** | Explicit "New Retail" and "Coming Soon" tenant logos with categories. 2023 report lists 39+ confirmed chain openings. | Free PDF download. See `data/manual/chain_openings.csv` for extracted data from the 2023 report. |
| **[Santa Monica Open Data Portal (data.santamonica.gov)](https://data.santamonica.gov/)** | City-run CKAN/Socrata portal. Has current business license snapshot; historical dataset unclear. | Free API. Collector at `src/collectors/city_licenses.py`. |
| **[Santa Monica Daily Press business section](https://smdp.com/business/)** | Restaurant/retail opening+closing columns with specific names and dates. | Free web scraping. Good for catching independents. |
| **[Eater LA](https://la.eater.com/)** | Restaurant openings with chain/independent framing, addresses, dates. | Free RSS/web scraping. |
| **[Santa Monica Lookout](https://www.surfsantamonica.com/)** | Local news with tenant change coverage. | Free web scraping. |
| **[Yelp Fusion API](https://www.yelp.com/developers)** | Business listings with "first review date" as a proxy for opening; category tags. | Free API with rate limits. Already integrated. |

### Paid, high quality

| Source | Cost | Value |
|--------|------|-------|
| **CoStar / LoopNet** | $10K+/year | Gold standard. Every commercial lease with tenant name, move-in date, size, rent, explicit brand/chain tags. |
| **Placer.ai / SafeGraph POI** | $500-5K/mo (free academic tier) | POI records with historical open/close dates + explicit brand identification. DTSM uses Placer.ai for foot traffic data already. |
| **Dun & Bradstreet** | ~$1K/year academic | Business database with parent-company links for reliable chain identification. |
| **ESRI Business Analyst** | Enterprise pricing | Bundled with chain identification + demographics. |

### Manual curation (what we currently do)

- `data/manual/chain_openings.csv` — hand-curated list from DTSM reports, news, and SM license cross-reference
- `data/manual/tech_departures.csv` — same approach, same limitations
- Trade-off: accurate for notable openings, misses smaller/less-newsworthy ones

### Tracking SM opening/closing dates (the fundamental data gap)

**The problem:** Neither SM's [open data portal](https://data.santamonica.gov/dataset/active-business-licenses) nor their [public Directory Search](https://www.santamonica.gov/finance/business-license-directory-search) publishes license issue dates or closed-business records. The published dataset updates daily but CKAN doesn't preserve revision history — each refresh overwrites the prior state.

**Our solution: daily snapshot collection.** We built a collector (`src/collectors/sm_snapshots.py`) that downloads the full SM active licenses dataset daily and stores each day's snapshot as parquet. Consecutive snapshot diffs give us:
- **New license_number today, not yesterday** → opening detected in that window
- **License_number yesterday, gone today** → closure or status change detected

Run daily (e.g., via cron):
```bash
python3 -m src.collectors.sm_snapshots
```

After ~30 days: ~30 days of authoritative SM opening/closure data, covering ALL business types (including chains and home-based). After a year: a full time series to replace our flawed LA City-based analysis.

**For historical dates (pre-today):** Two paths:

1. **[OpenCorporates API](https://opencorporates.com/api_accounts)** — free tier gives 200 requests/month (50/day), enough to look up ~50 chains per day against California Secretary of State filings. Our collector (`src/collectors/opencorporates.py`) enriches `chain_openings.csv` with verified incorporation dates. Free "open-data project" tier available with share-alike attribution. Limitations: only captures formal entities (LLC/Corp/LP) — misses sole proprietors and DBAs; filters by registered address, not operating location.

2. **[SM CPRA online request](https://santamonicaca.mycusthelp.com/WEBAPP/_rs/supporthome.aspx)** — submit online (free to submit; city may charge for "photocopies" but digital exports are often fee-free). Response within 10 calendar days. Ask specifically for: "business license issuance records with issue date, DBA, address, and license type, 2015-present." SM has the data internally — their blog citing "476 new businesses in 2023" proves they can query by issue date.

### Recommended next steps for better chain data

1. **Scrape DTSM annual reports 2019-2024** to build a full historical dataset. Each report has "New Retail" and "Coming Soon" sections with tenant logos. Convert logos → names via OCR or manual curation.
2. **Query the SM Socrata API** for the full historical business license dataset (including issue dates). The current CSV is just a snapshot; the raw API may have more.
3. **Add Eater LA and SMDP scrapers** to `src/collectors/` to auto-capture press-covered openings.
4. **Cross-reference Yelp first-review dates** with confirmed chain names to get opening-date proxies.
5. **Contact SM city planning** — they may have zoning change/use permit records (business_type changes are a filing event).

## Data Sources

| Source | Records | What | How |
|--------|---------|------|-----|
| LA City Open Data — closed (`data.lacity.org`) | 3,474 | Closed businesses with start/end dates — **primary survival data** | Socrata API, filtered to `city='SANTA MONICA'` |
| LA City Open Data — active (`data.lacity.org`) | 9,171 | Active businesses with start dates — **right-censored survival data** | Socrata API |
| Santa Monica Open Data (`data.santamonica.gov`) | 14,825 | Active business licenses — types, addresses, current snapshot | CKAN API / manual CSV download |
| Census Bureau ACS | 10 years (2015-2024) | Median rent, household income, earnings, employment | Census API |
| Yelp Fusion API | 1,392 classified | Business categories for retail classification | REST API (individual lookups) |
| BLS QCEW | 10 years | Employment counts & avg wages by industry (LA County) | BLS API |
| Manual: tech departures | 13 events | Company layoffs/relocations with SM-specific job estimates | Hand-curated CSV |
| Manual: commercial vacancy | 21 data points | Retail & office vacancy rates from news/industry reports | Hand-curated CSV |

## Methodology

### Survival Analysis

- **Kaplan-Meier estimation** — overall and stratified survival curves (by cohort, location, rent era)
- **Cox Proportional Hazards** — closure risk as a function of rent, location, rent era. PH assumption enforced: if violated, stratified Cox or AFT models are used instead
- **Time-Varying Cox** — rent as a quarterly time-varying covariate (quarterly person-period intervals to reduce immortal time bias)
- **Parametric AFT models** — Weibull, LogNormal, LogLogistic with AIC/BIC comparison

### Time Series & Causal Analysis

- **Granger causality** — tested on both monthly (interpolated, exploratory) and annual (native Census, more reliable) frequencies. BH correction applied across all tested lags
- **Cross-correlation** — lag analysis to identify temporal ordering
- **Structural break detection** — rolling-window identification of regime changes
- **Tech departure impact** — before/after comparison using COVID-excluded periods (2018-19 vs 2023-25)

### Statistical Corrections Applied

- **Multiple comparisons:** Bonferroni correction for pairwise log-rank tests (>2 groups). Benjamini-Hochberg correction for Granger causality across lag values
- **COVID confounding:** Before/after comparisons exclude 2020-2022 as contaminated transition period
- **Interpolation warning:** Granger results on monthly interpolated rent (10 annual → 120 monthly via linear interpolation) are flagged as exploratory
- **Classification quality tracking:** Each retail classification has a confidence score (3=NAICS/Yelp, 2=business_type, 1=name_keyword). Active businesses average 2.51/3 vs closed at 2.00/3 — differential misclassification is tracked but not correctable without manual review
- **Informative censoring detection:** Businesses flagged active in city data but closed on Yelp are identified for sensitivity analysis
- **SM-specific tech estimates:** Job loss numbers use SM-specific fractions (~48% of company-wide) rather than company-wide totals

## Setup

### Prerequisites

- Python 3.11+
- API keys (see `.env.example`)

### Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### API Keys

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

Required:
- **Census Bureau** — free, get one at https://api.census.gov/data/key_signup.html

Optional but recommended:
- **Yelp Fusion** — free, create app at https://www.yelp.com/developers/v3/manage_app

### Running the Pipeline

```bash
# 1. Collect data
python3 scripts/collect_all.py

# 2. Process into analysis-ready datasets
python3 scripts/process_all.py

# 3. Run analysis and generate outputs
python3 scripts/run_analysis.py
```

Or explore interactively via the notebooks in `notebooks/`.

## Project Structure

```
├── config/settings.py              # Centralized config, API keys, constants
├── data/
│   ├── raw/                        # API-collected data (JSON)
│   ├── processed/                  # Cleaned, merged datasets (parquet)
│   └── manual/                     # Hand-curated CSVs (tech departures, vacancy)
├── src/
│   ├── collectors/                 # Data collection (LA City, SM, Census, Yelp, BLS)
│   ├── processing/                 # Cleaning, timeline construction, merging
│   ├── analysis/                   # Survival analysis, Granger causality, tech impact
│   └── visualization/              # Plots and interactive dashboards
├── scripts/                        # Pipeline orchestration
├── output/plots/                   # Generated visualizations (HTML + PNG)
└── tests/
```

## Outputs

After running the pipeline, check `output/plots/` for:

| File | Type | What it shows |
|------|------|---------------|
| `economic_health_dashboard.html` | Interactive | **Primary output.** 12-panel dashboard with executive summary, dynamic insight subtitles, and methodology caveats |
| `decline_timeline.html` | Interactive | 4-panel timeline: rent, closures, income, tech jobs |
| `tech_exodus_waterfall.html` | Interactive | Waterfall chart of SM-specific job losses by company |
| `business_map.html` | Interactive | Map of open vs closed businesses (if geocoded) |
| `survival_by_era.png` | Static | KM curves by opening cohort (2000-2007, 2008-2012, 2013-2017, 2018+) |
| `income_vs_rent.png` | Static | Indexed divergence chart |
| `km_overall.png` | Static | Overall retail survival curve |
| `km_montana_vs_rest.png` | Static | Montana Ave vs rest of SM survival |
| `cox_forest.png` | Static | Hazard ratio forest plot from Cox PH model |
| `rent_vs_closures.png` | Static | Dual-axis: rent trend overlaid with closure rate |
| `cross_correlation.png` | Static | Lag analysis: what leads what? |
| `commercial_vacancy.png` | Static | Retail & office vacancy rates + Promenade block breakdown |

## Limitations & Known Biases

- **LA City data undercounts SM business activity by roughly half.** The primary business dataset (LA City's `tkh9-tssh` Socrata dataset) captures ~45% of actual SM business activity. The City of Santa Monica [publicly reported 476 new businesses opened in 2023](https://www.santamonica.gov/blog/santa-monica-continues-to-attract-new-businesses-looking-to-open-grow-and-thrive-0); our LA City-based count shows only 213. SM is a separate incorporated city with its own business license system (authoritative source). Businesses appear in the LA City registry only if they also pay tax to LA City — most SM businesses register only with SM. This means:
  - Absolute opening counts are ~2x understated
  - Home-based businesses, sole proprietors, and chains are especially underrepresented
  - The pre/post-COVID *ratio* findings still hold (directional — same undercount in both periods)
  - For authoritative counts, use SM's [Business License Directory Search](https://www.santamonica.gov/finance/business-license-directory-search)
- **LA City data systematically undercounts chain retail.** Franchise LLCs register under national entities that don't appear as SM-local records. Verified examples include Din Tai Fung, Erewhon, Health Nut, Blank Street, Van Leeuwen, Tatte, Crumbl — all confirmed operating in SM, none in our opening dataset. This means the "opening rate collapsed 51%" finding applies to independent/local openings only, not chains. A manually-curated list of confirmed chain openings is maintained at `data/manual/chain_openings.csv`.
- **No direct commercial rent data.** Residential median rent (Census ACS) is used as a proxy. Commercial vacancy rates suggest commercial and residential rent diverged significantly — commercial likely fell while residential held steady.
- **Retail classification has differential accuracy.** Active businesses are classified with higher confidence (avg 2.51/3) than closed businesses (2.00/3) because they have better NAICS and Yelp coverage. This could bias survival estimates upward.
- **Small sample sizes in subgroup analyses.** Montana Ave (n=91), individual cohorts (n~150 each) — limits statistical power for detecting real differences.
- **Income data is annual.** Census ACS estimates can't capture month-to-month impacts of specific layoff events.
- **Confounders not fully controlled.** COVID, construction, policy changes, remote work, homelessness, parking — many factors affect retail viability. This analysis identifies patterns but cannot definitively isolate root causes.
- **Vacancy data is sparse.** Collected from news articles and industry reports at irregular intervals. CoStar data would be more complete but requires expensive subscription.
- **Granger causality on interpolated data is unreliable.** The monthly rent series is linearly interpolated from ~10 annual observations, introducing artificial autocorrelation. Annual-frequency tests are more valid but underpowered.
