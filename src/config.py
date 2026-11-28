"""Paths and the decisions that are fixed before looking at the results."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Large competition files do not belong in a OneDrive folder. Point HM_DATA_DIR
# at a local directory, or leave it unset to use ./data next to the code.
DATA = Path(os.environ.get("HM_DATA_DIR", ROOT / "data"))
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"

ARTICLES = DATA / "articles.csv"
CUSTOMERS = DATA / "customers.csv"
TRANSACTIONS = DATA / "transactions_train.csv"
ELIGIBLE = DATA / "eligible_customers.parquet"

# A version is an article. Its price is the median of the prices actually paid
# for it. Articles with fewer sales than this do not get a stable price.
MIN_ARTICLE_SALES = 30
# Cheap version: median price at or below the 25th percentile inside the type.
CHEAP_QUANTILE = 0.25
# A type needs enough versions, and a real gap between cheap and dear, before
# a higher-priced version exists to offer.
MIN_ARTICLES_PER_TYPE = 8
PRICE_RATIO_MIN = 1.25

# "Always" is not observable from a handful of purchases or a single type.
MIN_PURCHASES = 10
MIN_PRODUCT_TYPES = 3

SEED = 42
SELECTION_SAMPLE = 5_000
DIAG_SAMPLE = 8_000
PLOT_SAMPLE = 4_000
G_MAX = 6
K_MIN = 2
K_MAX = 10
N_INIT = 20

# Candidates for the groups. Descriptors (age, channel, club) are stored on the
# customer table and are not in this list.
CANDIDATES = [
    "mean_price_percentile",
    "cheap_share",
    "strict_type_share",
    "price_percentile_std",
    "log_n_purchases",
    "log_n_product_types",
    "log_typical_price",
]

SEGMENT_COLORS = [
    "#E69F00",
    "#0072B2",
    "#009E73",
    "#CC79A7",
    "#D55E00",
    "#7a6a55",
    "#56B4E9",
    "#882255",
    "#F0E442",
    "#000000",
]
