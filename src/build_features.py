"""Build one row per customer from articles, customers, and transactions.

A version is an article. Its price is the median price paid for that article,
so a one-off sale does not turn a dearer article into a cheap one. Inside a
product type, a cheap version sits at or below the 25th percentile of those
median prices. Customers enter the segmentation only when they have enough
purchases, and enough product types, for "always the cheapest" to be visible.
"""

from __future__ import annotations

import json
from datetime import datetime

import duckdb
import numpy as np
import pandas as pd

from src.config import (
    ARTICLES,
    CHEAP_QUANTILE,
    CUSTOMERS,
    DATA,
    ELIGIBLE,
    FIG,
    MIN_ARTICLE_SALES,
    MIN_ARTICLES_PER_TYPE,
    MIN_PRODUCT_TYPES,
    MIN_PURCHASES,
    PRICE_RATIO_MIN,
    TAB,
    TRANSACTIONS,
)


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def sql_path(path) -> str:
    return str(path).replace("\\", "/")


def connect() -> duckdb.DuckDBPyConnection:
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = DATA / "duckdb_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory='{sql_path(tmp)}'")
    con.execute("SET memory_limit='16GB'")
    return con


def collapse_duplicate_purchases(con: duckdb.DuckDBPyConnection) -> tuple[int, int]:
    """Keep one copy of a purchase that is identical on every column.

    The same date, customer, article, price, and channel is one purchase.
    A repeated row would otherwise count as several sales and could move
    the article's median price. Replaces the transactions view with a table.
    """
    con.execute(
        """
        CREATE OR REPLACE TABLE transactions_distinct AS
        SELECT DISTINCT
               t_dat,
               customer_id,
               article_id,
               price,
               sales_channel_id
        FROM transactions
        """
    )
    raw = int(con.execute("SELECT count(*) FROM transactions").fetchone()[0])
    distinct = int(con.execute("SELECT count(*) FROM transactions_distinct").fetchone()[0])
    kind = con.execute(
        """
        SELECT table_type
        FROM information_schema.tables
        WHERE table_schema = 'main' AND table_name = 'transactions'
        """
    ).fetchone()
    if kind is not None and kind[0] == "VIEW":
        con.execute("DROP VIEW transactions")
    else:
        con.execute("DROP TABLE IF EXISTS transactions")
    con.execute("ALTER TABLE transactions_distinct RENAME TO transactions")
    return raw, distinct


def prepare_versions(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Article prices, type spread, and the cheap-version flag.

    Expects tables named transactions, articles, and customers.
    transactions must already be the collapsed purchase table.
    """
    con.execute(
        f"""
        CREATE OR REPLACE TABLE article_price AS
        SELECT article_id,
               median(price) AS med_price,
               count(*)::BIGINT AS n_sales
        FROM transactions
        GROUP BY article_id
        HAVING count(*) >= {MIN_ARTICLE_SALES}
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE article_typed AS
        SELECT p.article_id,
               a.product_type_name,
               p.med_price,
               p.n_sales
        FROM article_price p
        JOIN articles a ON a.article_id = p.article_id
        WHERE a.product_type_name IS NOT NULL
          AND a.product_type_name <> ''
          AND a.product_type_name <> 'Unknown'
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE type_spread AS
        SELECT product_type_name,
               count(*)::BIGINT AS n_articles,
               quantile_cont(med_price, 0.25) AS p25,
               quantile_cont(med_price, 0.75) AS p75,
               min(med_price) AS min_price,
               max(med_price) AS max_price
        FROM article_typed
        GROUP BY product_type_name
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE type_decision AS
        SELECT *,
               CASE WHEN p25 > 0 THEN p75 / p25 ELSE NULL END AS price_ratio,
               (n_articles >= {MIN_ARTICLES_PER_TYPE}
                AND p25 > 0
                AND p75 / p25 >= {PRICE_RATIO_MIN}) AS kept
        FROM type_spread
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE article_flags AS
        SELECT t.article_id,
               t.product_type_name,
               t.med_price,
               t.n_sales,
               d.p25,
               d.p75,
               d.price_ratio,
               percent_rank() OVER (
                   PARTITION BY t.product_type_name
                   ORDER BY t.med_price
               ) AS price_pct,
               t.med_price <= d.p25 AS is_cheap
        FROM article_typed t
        JOIN type_decision d USING (product_type_name)
        WHERE d.kept
        """
    )
    return con.execute("SELECT * FROM type_decision ORDER BY product_type_name").df()


def aggregate_customers(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    con.execute(
        """
        CREATE OR REPLACE TABLE purchase_feat AS
        SELECT t.customer_id,
               t.sales_channel_id,
               f.product_type_name,
               f.price_pct,
               f.is_cheap,
               f.med_price
        FROM transactions t
        JOIN article_flags f ON t.article_id = f.article_id
        """
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE customer_behavior AS
        WITH base AS (
            SELECT customer_id,
                   count(*)::BIGINT AS n_purchases,
                   count(DISTINCT product_type_name)::BIGINT AS n_product_types,
                   avg(price_pct) AS mean_price_percentile,
                   avg(CASE WHEN is_cheap THEN 1.0 ELSE 0.0 END) AS cheap_share,
                   stddev_samp(price_pct) AS price_percentile_std,
                   median(med_price) AS typical_price,
                   avg(CASE WHEN sales_channel_id = 2 THEN 1.0 ELSE 0.0 END)
                       AS channel_2_share
            FROM purchase_feat
            GROUP BY customer_id
        ),
        by_type AS (
            SELECT customer_id,
                   product_type_name,
                   count(*)::BIGINT AS n_in_type,
                   avg(CASE WHEN is_cheap THEN 1.0 ELSE 0.0 END) AS type_cheap_share
            FROM purchase_feat
            GROUP BY 1, 2
        ),
        strict AS (
            SELECT customer_id,
                   avg(CASE WHEN type_cheap_share = 1.0 THEN 1.0 ELSE 0.0 END)
                       AS strict_type_share
            FROM by_type
            WHERE n_in_type >= 2
            GROUP BY customer_id
        )
        SELECT b.*, s.strict_type_share
        FROM base b
        LEFT JOIN strict s USING (customer_id)
        """
    )
    frame = con.execute(
        """
        SELECT b.*,
               c.age,
               c.club_member_status,
               c.fashion_news_frequency
        FROM customer_behavior b
        LEFT JOIN customers c USING (customer_id)
        """
    ).df()
    return frame


def add_logs(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["log_n_purchases"] = np.log1p(out["n_purchases"].astype(float))
    out["log_n_product_types"] = np.log1p(out["n_product_types"].astype(float))
    out["log_typical_price"] = np.log(out["typical_price"].astype(float))
    return out


def eligible_mask(frame: pd.DataFrame) -> pd.Series:
    return (
        (frame["n_purchases"] >= MIN_PURCHASES)
        & (frame["n_product_types"] >= MIN_PRODUCT_TYPES)
        & frame["strict_type_share"].notna()
        & frame["price_percentile_std"].notna()
        & (frame["typical_price"] > 0)
    )


def exclusion_counts(frame: pd.DataFrame) -> dict:
    n = int(len(frame))
    enough_purchases = frame["n_purchases"] >= MIN_PURCHASES
    enough_types = frame["n_product_types"] >= MIN_PRODUCT_TYPES
    keep = eligible_mask(frame)
    return {
        "customers_with_inscope_purchase": n,
        "below_min_purchases": int((~enough_purchases).sum()),
        "enough_purchases_but_too_few_types": int((enough_purchases & ~enough_types).sum()),
        "met_counts_but_incomplete": int((enough_purchases & enough_types & ~keep).sum()),
        "eligible": int(keep.sum()),
    }


def load_competition_views(con: duckdb.DuckDBPyConnection) -> None:
    missing = [p.name for p in (ARTICLES, CUSTOMERS, TRANSACTIONS) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing "
            + ", ".join(missing)
            + f" in {DATA}. Download the three competition files "
            "and set HM_DATA_DIR if they live somewhere else."
        )
    con.execute(
        f"""
        CREATE OR REPLACE VIEW articles AS
        SELECT article_id::BIGINT AS article_id,
               nullif(trim(product_type_name), '') AS product_type_name
        FROM read_csv('{sql_path(ARTICLES)}', header=true)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE VIEW customers AS
        SELECT customer_id::VARCHAR AS customer_id,
               try_cast(age AS DOUBLE) AS age,
               nullif(trim(club_member_status), '') AS club_member_status,
               nullif(trim(fashion_news_frequency), '') AS fashion_news_frequency
        FROM read_csv('{sql_path(CUSTOMERS)}', header=true)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE VIEW transactions AS
        SELECT t_dat::DATE AS t_dat,
               customer_id::VARCHAR AS customer_id,
               article_id::BIGINT AS article_id,
               price::DOUBLE AS price,
               sales_channel_id::INTEGER AS sales_channel_id
        FROM read_csv(
            '{sql_path(TRANSACTIONS)}',
            header=true,
            columns={{
                't_dat': 'VARCHAR',
                'customer_id': 'VARCHAR',
                'article_id': 'BIGINT',
                'price': 'DOUBLE',
                'sales_channel_id': 'INTEGER'
            }}
        )
        """
    )


def file_audit(con: duckdb.DuckDBPyConnection) -> dict:
    log("scanning transactions for the file audit")
    tx = con.execute(
        """
        SELECT count(*)::BIGINT AS n_transactions,
               count(DISTINCT customer_id)::BIGINT AS n_buyers,
               min(t_dat) AS date_min,
               max(t_dat) AS date_max,
               min(price) AS price_min,
               max(price) AS price_max,
               count(*) FILTER (WHERE sales_channel_id = 1)::BIGINT AS n_channel_1,
               count(*) FILTER (WHERE sales_channel_id = 2)::BIGINT AS n_channel_2
        FROM transactions
        """
    ).fetchone()
    art = con.execute(
        """
        SELECT count(*)::BIGINT,
               count(DISTINCT article_id)::BIGINT,
               count(DISTINCT product_type_name)::BIGINT
        FROM articles
        """
    ).fetchone()
    cust = con.execute(
        """
        SELECT count(*)::BIGINT,
               count(DISTINCT customer_id)::BIGINT,
               count(*) FILTER (WHERE age IS NULL)::BIGINT,
               count(*) FILTER (WHERE club_member_status IS NULL)::BIGINT,
               min(age),
               max(age)
        FROM customers
        """
    ).fetchone()
    return {
        "n_transactions": int(tx[0]),
        "n_buyers": int(tx[1]),
        "date_min": str(tx[2]),
        "date_max": str(tx[3]),
        "price_min": float(tx[4]),
        "price_max": float(tx[5]),
        "n_channel_1": int(tx[6]),
        "n_channel_2": int(tx[7]),
        "n_articles": int(art[0]),
        "n_distinct_articles": int(art[1]),
        "n_product_types_in_catalog": int(art[2]),
        "n_customers": int(cust[0]),
        "n_distinct_customers": int(cust[1]),
        "customers_missing_age": int(cust[2]),
        "customers_missing_club": int(cust[3]),
        "age_min": None if cust[4] is None else float(cust[4]),
        "age_max": None if cust[5] is None else float(cust[5]),
    }


def write_example_versions(con: duckdb.DuckDBPyConnection) -> None:
    """Six versions of the most common kept type, from cheap to dear."""
    TAB.mkdir(parents=True, exist_ok=True)
    example = con.execute(
        """
        WITH top_type AS (
            SELECT product_type_name
            FROM purchase_feat
            GROUP BY 1
            ORDER BY count(*) DESC
            LIMIT 1
        ),
        ranked AS (
            SELECT f.product_type_name,
                   f.article_id,
                   f.med_price,
                   f.price_pct,
                   f.is_cheap,
                   row_number() OVER (ORDER BY f.price_pct, f.article_id) AS rn,
                   count(*) OVER () AS n
            FROM article_flags f
            JOIN top_type t USING (product_type_name)
        )
        SELECT product_type_name, med_price, price_pct, is_cheap
        FROM ranked
        WHERE rn IN (
            1,
            cast(n * 0.2 AS INTEGER),
            cast(n * 0.4 AS INTEGER),
            cast(n * 0.6 AS INTEGER),
            cast(n * 0.8 AS INTEGER),
            n
        )
        ORDER BY price_pct
        """
    ).df()
    example.to_csv(TAB / "example_versions.csv", index=False)


def build(rebuild: bool = False) -> None:
    if (
        not rebuild
        and ELIGIBLE.exists()
        and (TAB / "data_audit.json").exists()
    ):
        log(f"using existing features at {ELIGIBLE}")
        return

    for path in (TAB, FIG, DATA):
        path.mkdir(parents=True, exist_ok=True)

    con = connect()
    log("loading the three competition files")
    load_competition_views(con)
    audit = file_audit(con)
    log(
        f"{audit['n_transactions']:,} transactions, "
        f"{audit['n_customers']:,} customers, {audit['n_articles']:,} articles"
    )
    log("collapsing purchases that are identical on every column")
    raw_n, distinct_n = collapse_duplicate_purchases(con)
    audit["n_transactions_raw"] = raw_n
    audit["n_transactions"] = distinct_n
    audit["n_duplicate_purchases_removed"] = raw_n - distinct_n
    log(
        f"kept {distinct_n:,} distinct purchases, "
        f"removed {raw_n - distinct_n:,} exact copies"
    )
    log("pricing each article and deciding which product types have a step up")
    types = prepare_versions(con)
    types["kept"] = types["kept"].astype(bool)
    types.to_csv(TAB / "type_spread.csv", index=False)
    audit.update(
        {
            "min_article_sales": MIN_ARTICLE_SALES,
            "cheap_quantile": CHEAP_QUANTILE,
            "min_articles_per_type": MIN_ARTICLES_PER_TYPE,
            "price_ratio_min": PRICE_RATIO_MIN,
            "min_purchases": MIN_PURCHASES,
            "min_product_types": MIN_PRODUCT_TYPES,
            "articles_with_stable_price": int(
                con.execute("SELECT count(*) FROM article_price").fetchone()[0]
            ),
            "product_types_with_stable_articles": int(len(types)),
            "product_types_kept": int(types["kept"].sum()),
            "product_types_dropped": int((~types["kept"]).sum()),
        }
    )
    log(
        f"kept {audit['product_types_kept']} product types, "
        f"dropped {audit['product_types_dropped']}"
    )
    log("aggregating purchases to one row per customer")
    behavior = aggregate_customers(con)
    write_example_versions(con)
    audit["inscope_purchases"] = int(
        con.execute("SELECT count(*) FROM purchase_feat").fetchone()[0]
    )
    audit.update(exclusion_counts(behavior))
    keep = eligible_mask(behavior)
    eligible = add_logs(behavior.loc[keep].copy())
    eligible.to_parquet(ELIGIBLE, index=False)
    (TAB / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    log(f"eligible customers: {len(eligible):,} written to {ELIGIBLE}")
    con.close()


def self_test() -> None:
    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE articles (
            article_id BIGINT,
            product_type_name VARCHAR
        );
        CREATE TABLE customers (
            customer_id VARCHAR,
            age DOUBLE,
            club_member_status VARCHAR,
            fashion_news_frequency VARCHAR
        );
        CREATE TABLE transactions (
            t_dat DATE,
            customer_id VARCHAR,
            article_id BIGINT,
            price DOUBLE,
            sales_channel_id INTEGER
        );
        """
    )
    articles = []
    prices = {}
    # Ten trousers, eight socks with no price gap, ten dresses, eight sweaters.
    for i in range(1, 11):
        articles.append((i, "Trousers"))
        prices[i] = i / 100
    for i in range(11, 19):
        articles.append((i, "Socks"))
        prices[i] = 0.02
    for i in range(21, 31):
        articles.append((i, "Dress"))
        prices[i] = (i - 20) / 50
    sweater_prices = [0.05, 0.06, 0.07, 0.08, 0.10, 0.12, 0.14, 0.16]
    for offset, price in enumerate(sweater_prices):
        article_id = 31 + offset
        articles.append((article_id, "Sweater"))
        prices[article_id] = price
    con.executemany("INSERT INTO articles VALUES (?, ?)", articles)

    rows = []
    for article_id, price in prices.items():
        for j in range(MIN_ARTICLE_SALES):
            rows.append(
                ("2020-01-01", f"seed-{article_id}-{j}", article_id, price, 1)
            )

    def buy(customer: str, article_id: int, times: int, channel: int = 2) -> None:
        for i in range(times):
            day = f"2020-06-{i + 1:02d}"
            rows.append((day, customer, article_id, prices[article_id], channel))

    buy("always", 1, 4)
    buy("always", 21, 4)
    buy("always", 31, 4)
    buy("premium", 10, 4)
    buy("premium", 30, 4)
    buy("premium", 38, 4)
    buy("mixed", 1, 4)
    buy("mixed", 30, 4)
    buy("mixed", 31, 4)
    buy("thin", 1, 2)
    buy("one-type", 1, 12)
    con.executemany("INSERT INTO transactions VALUES (?, ?, ?, ?, ?)", rows)
    # An exact copy of one real purchase. It must not add a sale.
    con.execute(
        """
        INSERT INTO transactions
        SELECT * FROM transactions
        WHERE customer_id = 'always' AND article_id = 1 AND t_dat = DATE '2020-06-01'
        """
    )
    con.executemany(
        "INSERT INTO customers VALUES (?, ?, ?, ?)",
        [
            ("always", 28, "ACTIVE", "Regularly"),
            ("premium", 41, "ACTIVE", "NONE"),
            ("mixed", 33, "ACTIVE", "Monthly"),
            ("thin", 22, "PRE-CREATE", "NONE"),
            ("one-type", 50, "LEFT CLUB", "NONE"),
        ],
    )

    raw_n, distinct_n = collapse_duplicate_purchases(con)
    assert raw_n == distinct_n + 1
    prepare_versions(con)
    kept = set(
        con.execute(
            "SELECT product_type_name FROM type_decision WHERE kept"
        ).df()["product_type_name"]
    )
    assert kept == {"Trousers", "Dress", "Sweater"}, kept
    flags = con.execute(
        "SELECT article_id, is_cheap, price_pct FROM article_flags"
    ).df()
    assert not flags["article_id"].between(11, 18).any()
    cheap_ids = set(flags.loc[flags["is_cheap"], "article_id"])
    assert {1, 21, 31} <= cheap_ids
    assert 10 not in cheap_ids and 30 not in cheap_ids and 38 not in cheap_ids

    behavior = aggregate_customers(con)
    got = behavior.set_index("customer_id")
    assert bool(eligible_mask(behavior).loc[behavior["customer_id"] == "always"].iloc[0])
    assert got.loc["always", "cheap_share"] == 1
    assert got.loc["always", "strict_type_share"] == 1
    assert got.loc["always", "mean_price_percentile"] < 0.25
    assert got.loc["premium", "cheap_share"] == 0
    assert got.loc["premium", "mean_price_percentile"] > 0.7
    assert abs(got.loc["mixed", "cheap_share"] - 8 / 12) < 1e-9
    assert abs(got.loc["mixed", "strict_type_share"] - 2 / 3) < 1e-9
    assert not bool(eligible_mask(behavior).loc[behavior["customer_id"] == "thin"].iloc[0])
    assert not bool(
        eligible_mask(behavior).loc[behavior["customer_id"] == "one-type"].iloc[0]
    )
    assert got.loc["always", "age"] == 28
    print("self-test passed")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        build(rebuild=args.rebuild)


if __name__ == "__main__":
    main()
