"""Profiles of the fitted groups, and a view of every pair of columns."""

from __future__ import annotations

import json
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DATA, ELIGIBLE, FIG, SEGMENT_COLORS, SEED, TAB
from src.plots import INK, apply_style, save


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def pair_plot(sample: pd.DataFrame, columns: list[str]) -> None:
    apply_style()
    k = len(columns)
    fig, axes = plt.subplots(k, k, figsize=(2.3 * k + 1.2, 2.3 * k))
    if k == 1:
        axes = np.array([[axes]])
    labels = sorted(sample["segment"].unique())
    colors = {label: SEGMENT_COLORS[i % len(SEGMENT_COLORS)] for i, label in enumerate(labels)}
    for row, y_col in enumerate(columns):
        for col, x_col in enumerate(columns):
            ax = axes[row, col]
            if row == col:
                for label in labels:
                    part = sample.loc[sample["segment"] == label, x_col]
                    ax.hist(part, bins=18, color=colors[label], alpha=0.55, edgecolor="none")
            else:
                for label in labels:
                    part = sample.loc[sample["segment"] == label]
                    ax.scatter(
                        part[x_col],
                        part[y_col],
                        s=6,
                        alpha=0.35,
                        c=colors[label],
                        linewidths=0,
                    )
            if row == k - 1:
                ax.set_xlabel(x_col.replace("_", "\n"), fontsize=8)
            else:
                ax.set_xticklabels([])
            if col == 0:
                ax.set_ylabel(y_col.replace("_", "\n"), fontsize=8)
            else:
                ax.set_yticklabels([])
    fig.suptitle("Each pair of columns used to form the groups", color=INK, fontsize=13)
    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=colors[label], markersize=8, label=f"Group {label}")
        for label in labels
    ]
    fig.legend(handles=handles, loc="upper right", frameon=False)
    save(fig, FIG / "pair_plot.png")


def main() -> None:
    labels_path = DATA / "segment_labels.parquet"
    summary_path = TAB / "cluster_summary.json"
    if not labels_path.exists() or not summary_path.exists():
        raise FileNotFoundError("Run cluster.py after k_decision.json exists.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    columns = summary["columns"]
    features = pd.read_parquet(ELIGIBLE)
    labels = pd.read_parquet(labels_path)
    df = features.merge(labels, on="customer_id", how="inner")
    log(f"profiling {len(df):,} customers in {df['segment'].nunique()} groups")

    pieces = []
    for segment, part in df.groupby("segment"):
        row = {
            "segment": int(segment),
            "n_customers": int(len(part)),
            "share": float(len(part) / len(df)),
            "median_age": float(part["age"].median()) if part["age"].notna().any() else None,
            "missing_age_share": float(part["age"].isna().mean()),
            "channel_2_share": float(part["channel_2_share"].mean()),
            "club_active_share": float((part["club_member_status"] == "ACTIVE").mean()),
            "news_regularly_share": float((part["fashion_news_frequency"] == "Regularly").mean()),
        }
        describe_cols = list(
            dict.fromkeys(
                columns
                + [
                    "n_purchases",
                    "n_product_types",
                    "mean_price_percentile",
                    "cheap_share",
                    "strict_type_share",
                    "price_percentile_std",
                    "typical_price",
                ]
            )
        )
        for col in describe_cols:
            row[f"{col}__mean"] = float(part[col].mean())
            row[f"{col}__median"] = float(part[col].median())
        pieces.append(row)
    profile = pd.DataFrame(pieces).sort_values("segment")
    profile.to_csv(TAB / "segment_profiles.csv", index=False)

    plot_n = min(2_500, len(df))
    sample = df.sample(n=plot_n, random_state=SEED)
    pair_plot(sample, columns)
    log("wrote segment profiles and the pair plot")


if __name__ == "__main__":
    main()
