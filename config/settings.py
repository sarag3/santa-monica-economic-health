"""Centralized configuration for the Santa Monica retail analysis project."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MANUAL_DIR = DATA_DIR / "manual"

# API Keys
CENSUS_API_KEY = os.getenv("CENSUS_API_KEY")
YELP_API_KEY = os.getenv("YELP_API_KEY")
SOCRATA_APP_TOKEN = os.getenv("SOCRATA_APP_TOKEN")

# Santa Monica Open Data (Socrata)
SOCRATA_DOMAIN = "data.smgov.net"

# Geographic constants
SANTA_MONICA_FIPS_STATE = "06"  # California
SANTA_MONICA_FIPS_PLACE = "70000"  # Santa Monica city

# Montana Ave approximate bounding box (for filtering)
MONTANA_AVE_KEYWORDS = ["montana ave", "montana avenue"]

# Time period — focused on the recent decline, not decades of history
ANALYSIS_START_YEAR = 2015  # Pre-COVID baseline
ANALYSIS_END_YEAR = 2026

# Retail-relevant business categories for filtering city license data
# These are the street-level businesses whose presence/absence you actually feel
RETAIL_CATEGORIES_KEYWORDS = [
    "restaurant", "retail", "food", "cafe", "coffee", "bar", "salon", "spa",
    "boutique", "shop", "store", "gallery", "fitness", "gym", "bakery",
    "clothing", "apparel", "jewelry", "florist", "pet", "wine", "beer",
    "ice cream", "yoga", "pilates", "nail", "hair", "barber",
    "merchandise", "housewares", "liquor", "cellular", "phone", "beauty",
    "manicurist", "furniture", "auto dealer", "auto detailing",
]

# Census ACS income/wage tables (in addition to rent tables)
INCOME_TABLES = {
    "B19013_001E": "Median Household Income",
    "B08121_001E": "Median Earnings for Workers",
    "B23025_003E": "Civilian Labor Force - Employed",
    "B23025_005E": "Civilian Labor Force - Unemployed",
}

# Analysis constants
CURRENT_DATE = "2026-04-16"
MIN_BUSINESS_DURATION_DAYS = 30  # Ignore businesses open less than 30 days (likely data errors)
