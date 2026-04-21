"""Classify businesses as chains vs local/independent.

CAVEAT: LA City business license data records the LEGAL entity name
(often an LLC that hides the consumer brand — e.g., "SBX PARTNERS LA LLC"
for a Starbucks franchise). This makes chain detection from LA City data
alone very hard.

Strategy:
1. Use SM active license data (has proper DBA/consumer names) to identify
   current chain LOCATIONS by address.
2. Cross-reference LA City business records by address.
3. Also scan LA City business names for obvious brand mentions.

The SM data is a snapshot (no open dates), so it can only tell us which
current locations are chains — but this lets us cross-reference with
historical LA City data by address.
"""

import re
import pandas as pd
from loguru import logger

from config.settings import PROCESSED_DIR, MANUAL_DIR

# Chain brand patterns (consumer-facing names)
# Includes national AND regional/LA-area chains with multiple locations
CHAIN_PATTERNS = [
    # Coffee (national + regional)
    r'starbucks', r'peet\'?s?\b', r'blue bottle', r'philz', r'dunkin',
    r'coffee bean', r'tea leaf', r'\bblank street\b', r'joe & the juice',
    r'\balfred\b.*coffee', r'\bla colombe\b', r'\bverve\b.*coffee',
    r'\bbird rock\b', r'\bcoffee commissary\b', r'\bdayglow\b',
    r'\btierra mia\b', r'\bgroundwork\b',
    # Fast food national
    r'mcdonald', r'burger king', r'taco bell', r'wendy', r'subway\b',
    r'chipotle', r'jersey mike', r'jimmy john', r'panera',
    r'chick-?fil-?a', r'\bkfc\b', r'popeyes', r'shake shack',
    r'in-?n-?out', r'five guys', r'wingstop', r'domino\'?s',
    r'pizza hut', r'papa john', r'little caesar', r'el pollo loco',
    r'jack in the box', r'carl\'?s jr', r'del taco',
    # Fast casual / salad / bowls
    r'sweetgreen', r'\bcava\b', r'mendocino farms', r'tender greens',
    r'veggie grill', r'cava mezze', r'\bmad greens\b', r'\bchopt\b',
    r'\bsalata\b', r'\btocaya\b', r'\blemonade\b', r'\bflower child\b',
    r'\btrue food\b', r'\bdig\b.*inn', r'\bwahoo\'?s?\b', r'\brubio',
    r'\bbaja fresh\b', r'\bumami burger\b', r'\bhabit burger\b',
    r'\bthe habit\b', r'\bsalt & straw\b', r'\bnekter\b',
    # Casual dining chains
    r'cheesecake factory', r'california pizza', r'\bcpk\b', r'pf chang',
    r'p\.?f\.? chang', r'olive garden', r'applebee', r'outback',
    r'yard house', r'buffalo wild', r"chili'?s", r'bj\'?s.*restaurant',
    r'lazy dog', r'true food kitchen', r'north italia', r'il fornaio',
    r"\bmaggiano'?s\b", r'\brock & brews\b',
    # Asian regional chains (hot in LA)
    r'din tai fung', r'panda express', r'pei wei', r'\bpick up stix\b',
    r'\byoshinoya\b', r'\bogawa\b', r'\bkatsuya\b', r'\bsugarfish\b',
    r'\bkatsu-?ya\b', r'\bbluestone lane\b', r'\bnobu\b',
    r'\bthai dish\b', r'\bpho\b.*(king|saigon|ho)', r'\bmendocino\b',
    # Dessert / bakery chains
    r'baskin', r'cold stone', r'yogurtland', r'pinkberry', r'menchie',
    r'krispy kreme', r'crumbl', r'oakberry', r'\bsalt & straw\b',
    r'\bvan leeuwen\b', r"\bjeni\'?s\b", r'\bmcconnell\'?s?\b',
    r'\bsomi somi\b', r'\bspun\b.*sugar', r'85\s*°?\s*c\s*bakery',
    r'\bporto\'?s\b', r'\bcrumbs bake\b',
    # Juice / health
    r'\bpressed\b.*juic', r'\bpressed juicery\b', r'\bhealth nut\b',
    r'\bkreation\b', r'\bclean juice\b', r'\bjamba\b', r'\btropical smoothie\b',
    r'\bjuice press\b', r'\bbeaming\b', r'\bearthbar\b', r'\brobek',
    # Retail big-box / major chains
    r'\btarget\b', r'costco', r'home depot', r'lowe\'?s',
    r'best buy', r'\bapple store\b', r'\bapple inc\b', r'\btesla\b',
    r'\bmicrosoft store\b', r'\bb&h\b',
    # Pharmacy / convenience
    r'\bcvs\b', r'walgreen', r'rite aid', r'7-eleven', r'circle k',
    r'\bam/pm\b',
    # Grocery / specialty food
    r'whole foods', r'trader joe', r'ralph\'?s', r'\bvons\b', r'sprouts',
    r'gelson', r'pavilion', r'\berewhon\b', r'\blazy acres\b',
    r'\b99 ranch\b', r'\bsmart & final\b', r'\bfood 4 less\b',
    r'\bbristol farms\b', r'\bmitsuwa\b', r'\bmarukai\b', r'\bnijiya\b',
    # Apparel (national + boutique chains)
    r'lululemon', r'\bgap\b', r'old navy', r'banana republic', r'j\.?\s?crew',
    r'\bh&m\b', r'\bzara\b', r'uniqlo', r'forever 21', r'urban outfitters',
    r'anthropologie', r'nordstrom', r'\bmacy', r'\bnike\b', r'adidas',
    r'athleta', r'under armour', r'abercrombie', r'hollister',
    r'ann taylor', r'\bloft\b', r'free people', r'aerie', r'\bvineyard vines\b',
    r'\bbrandy melville\b', r'\breformation\b', r'\bcuyana\b',
    r'\bvuori\b', r'\balo\b.*yoga', r'\balo yoga\b', r'\beverlane\b',
    r'\bmadewell\b', r'\buntuckit\b', r'\bpaige\b', r'\bfaherty\b',
    r'\bbonobos\b', r'\bwarby parker\b', r'\bthe row\b', r'\bapc\b',
    r'\bacne studios\b', r'\bamericana\b',
    # Beauty / skincare chains
    r'sephora', r'\bulta\b', r'bath & body', r'drybar', r'dry bar',
    r'\baesop\b', r'\bglossier\b', r'\bkiehl\'?s\b', r'\bm\.?a\.?c\.? cosmetics\b',
    r'\bdiptyque\b', r'\bjo malone\b', r'\bl\'occitane\b', r'\bnecessaire\b',
    r'\brituals\b', r'\btatcha\b', r'sport clips',
    r'great clips', r'supercuts', r'european wax', r'massage envy',
    r'\bwaxing the city\b', r'\bheyday\b', r'\bface haus\b', r'\bsilverlake\b',
    # Fitness chains / boutique fitness
    r'equinox', r'soulcycle', r'orangetheory', r"barry's?", r"\bbarry'?s bootcamp\b",
    r'\bf45\b', r'pure barre', r'corepower', r'club pilates', r'\bsolidcore\b',
    r'\bvie active\b', r'yogaworks', r'\blagree\b', r'\bpilates plus\b',
    r'\bclasspass\b', r'\brumble\b.*boxing', r'\bmodo yoga\b', r'\bcorepower\b',
    r'24 hour fitness', r'la fitness', r'crunch fitness', r'anytime fitness',
    r'\bstretch zone\b', r'\bstretchlab\b',
    # Services
    r'fedex', r'ups store', r'the ups store', r'\bkinko\'?s\b',
    r'\benterprise rent\b', r'\bhertz\b', r'\bavis\b', r'\bzipcar\b',
    # Banks
    r'bank of america', r'wells fargo', r'chase bank', r'citibank',
    r'us bank', r'capital one', r'bank of the west',
]

CHAIN_RE = re.compile('|'.join(CHAIN_PATTERNS), re.IGNORECASE)


def _retail_kw_match(btype: str) -> bool:
    """Lightweight retail filter for SM license data."""
    retail_kw = ['restaurant', 'cafe', 'coffee', 'bar', 'salon', 'spa',
                 'boutique', 'shop', 'fitness', 'gym', 'bakery', 'apparel',
                 'jewelry', 'florist', 'wine', 'beer', 'nail', 'hair',
                 'barber', 'furniture', 'store', 'retail', 'food',
                 'grocery', 'drug store', 'department store']
    b = (btype or '').lower()
    return any(k in b for k in retail_kw)


def _normalize_address(a: str) -> str:
    """Normalize an address for cross-source matching."""
    if not a:
        return ""
    a = str(a).upper().strip()
    # Strip unit numbers / apt / suite
    a = re.sub(r"\s*#\s*\w+", "", a)
    a = re.sub(r"\s+(UNIT|APT|SUITE|STE|APARTMENT)\s*#?\s*\w+", "", a)
    # Normalize street suffixes
    a = re.sub(r"\bAVENUE\b", "AVE", a)
    a = re.sub(r"\bBOULEVARD\b", "BLVD", a)
    a = re.sub(r"\bSTREET\b", "ST", a)
    a = re.sub(r"\bDRIVE\b", "DR", a)
    a = re.sub(r"\bROAD\b", "RD", a)
    a = re.sub(r"\s+", " ", a).strip()
    return a


def identify_sm_chains() -> pd.DataFrame:
    """Identify chain retail locations from SM active license data.

    Uses consumer-facing DBA names. SM data is a snapshot only (no dates),
    so this tells us which locations are CURRENTLY chains.
    """
    sm_path = MANUAL_DIR / "active_business_licenses_4_16_2026.csv"
    if not sm_path.exists():
        logger.warning("SM active licenses not found")
        return pd.DataFrame()

    sm = pd.read_csv(sm_path, low_memory=False)
    sm["dba"] = sm["dba"].fillna("").astype(str)
    sm["is_chain"] = sm["dba"].apply(lambda n: bool(CHAIN_RE.search(n)))
    sm["is_retail_like"] = sm["business_type"].fillna("").apply(_retail_kw_match)
    sm["addr_norm"] = sm["address"].fillna("").apply(_normalize_address)

    chain_retail = sm[sm["is_chain"] & sm["is_retail_like"]]

    # Extract brand name from DBA
    def extract_brand(dba):
        m = CHAIN_RE.search(dba or "")
        return m.group(0).lower() if m else None

    chain_retail = chain_retail.copy()
    chain_retail["brand"] = chain_retail["dba"].apply(extract_brand)

    logger.info(f"Identified {len(chain_retail)} chain retail locations in SM")
    logger.info(f"Top brands: {chain_retail['brand'].value_counts().head(10).to_dict()}")
    return chain_retail


def identify_chain_addresses() -> set[str]:
    """Return normalized addresses of current chain retail locations."""
    chain_retail = identify_sm_chains()
    if chain_retail.empty:
        return set()
    return set(chain_retail["addr_norm"].dropna())


def classify_businesses() -> pd.DataFrame:
    """Classify all businesses as chain vs local/independent.

    Multi-source detection:
    - SM license address match (current chains) → likely chain
    - LA City name pattern match → likely chain
    - Otherwise → local/independent (or unidentifiable)
    """
    biz_path = PROCESSED_DIR / "all_businesses.parquet"
    biz = pd.read_parquet(biz_path)
    biz["open_year"] = pd.to_datetime(biz["open_date"]).dt.year

    chain_addrs = identify_chain_addresses()

    # Check 1: Address matches a current chain location (normalized)
    biz["addr_norm"] = biz["address"].fillna("").apply(_normalize_address)
    biz["chain_by_address"] = biz["addr_norm"].isin(chain_addrs)

    # Check 2: Legal entity name contains a chain brand
    biz["chain_by_name"] = (
        biz["business_name"].fillna("").apply(lambda n: bool(CHAIN_RE.search(n)))
    )

    biz["is_chain"] = biz["chain_by_address"] | biz["chain_by_name"]

    # For clarity, classify as:
    # "chain" — detected chain
    # "local_or_unidentified" — otherwise
    biz["chain_classification"] = biz["is_chain"].map(
        {True: "chain", False: "local_or_unidentified"}
    )

    retail = biz[biz["is_retail"] == 1]
    logger.info(f"\n=== CHAIN CLASSIFICATION SUMMARY ===")
    logger.info(f"Total retail businesses: {len(retail):,}")
    logger.info(f"Chain-detected: {retail['is_chain'].sum():,} "
                f"({100 * retail['is_chain'].mean():.1f}%)")
    logger.info(f"Local or unidentified: {(~retail['is_chain']).sum():,}")
    logger.info("\nNote: LA City uses legal entity names that hide chain brands, "
                "so chain detection rate is a LOWER bound.")

    # By era
    logger.info("\n=== RETAIL OPENINGS BY ERA ===")
    for label, yrs in [("2015-2018", range(2015, 2019)),
                       ("2019-2021", range(2019, 2022)),
                       ("2022-2025", range(2022, 2026))]:
        subset = retail[retail["open_year"].isin(yrs)]
        n_chain = subset["is_chain"].sum()
        n_total = len(subset)
        logger.info(f"  {label}: {n_total} openings, {n_chain} chain ({100*n_chain/max(n_total,1):.1f}%)")

    # Save business-level classification
    out_path = PROCESSED_DIR / "chain_classification.parquet"
    keep_cols = [
        "business_name", "address", "open_date", "open_year", "close_date",
        "event_observed", "is_retail", "is_chain", "chain_by_address",
        "chain_by_name", "chain_classification",
    ]
    biz[keep_cols].to_parquet(out_path, index=False)
    logger.info(f"\nSaved chain_classification.parquet")

    # Save SM chain snapshot (current chain locations in SM)
    sm_chains = identify_sm_chains()
    if not sm_chains.empty:
        sm_chains[["dba", "address", "addr_norm", "business_type", "brand"]].to_parquet(
            PROCESSED_DIR / "sm_current_chains.parquet", index=False
        )
        logger.info(f"Saved sm_current_chains.parquet ({len(sm_chains)} chain locations)")

    return biz


def load_chain_openings() -> pd.DataFrame:
    """Load manually-curated list of confirmed chain retail openings in SM.

    LA City business data systematically under-counts chains (franchise LLCs
    register as national entities and don't appear as local SM records).
    This manual list covers known chain arrivals 2020-2025 from news reports
    and SM license data.
    """
    path = MANUAL_DIR / "chain_openings.csv"
    if not path.exists():
        logger.warning("chain_openings.csv not found")
        return pd.DataFrame()

    df = pd.read_csv(path)
    df["open_date"] = pd.to_datetime(df["open_date"])
    df["open_year"] = df["open_date"].dt.year

    out_path = PROCESSED_DIR / "chain_openings.parquet"
    df.to_parquet(out_path, index=False)
    logger.info(f"Loaded {len(df)} confirmed chain openings (2020-2025)")
    by_year = df.groupby("open_year").size()
    for yr, n in by_year.items():
        logger.info(f"  {int(yr)}: {n} confirmed chain openings")
    return df


if __name__ == "__main__":
    classify_businesses()
    load_chain_openings()
