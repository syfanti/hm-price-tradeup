"""Standardize, choose a number of groups, fit K-Means, and take a second opinion.

K-Means uses Euclidean distance on the standardized columns, 20 starts, seed 42.
The silhouette search and the second methods run on a sample of 8,000 customers.
The final centers are fit on every eligible customer. Ward uses the same number
of groups. The Gaussian mixture picks its own number with BIC.
"""

from __future__ import annotations

import json
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.config import (
    DIAG_SAMPLE,
    ELIGIBLE,
    FIG,
    K_MAX,
    K_MIN,
    N_INIT,
    SEED,
    TAB,
)
from src.plots import GREEN, apply_style, save


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def align_labels(reference: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, int]:
    """Relabel `other` so it shares ids with `reference`. Returns aligned labels and mismatches."""
    ref_ids = np.unique(reference)
    other_ids = np.unique(other)
    cont = np.zeros((len(ref_ids), len(other_ids)), dtype=float)
    ref_index = {label: i for i, label in enumerate(ref_ids)}
    other_index = {label: i for i, label in enumerate(other_ids)}
    for a, b in zip(reference, other):
        cont[ref_index[a], other_index[b]] += 1
    # Square the matrix so the assignment can leave a group unmatched when the
    # two methods use different numbers of groups.
    size = max(cont.shape)
    cost = np.zeros((size, size))
    cost[: cont.shape[0], : cont.shape[1]] = cont.max() - cont
    row, col = linear_sum_assignment(cost)
    mapping = {}
    for r, c in zip(row, col):
        if r < len(ref_ids) and c < len(other_ids):
            mapping[other_ids[c]] = ref_ids[r]
    next_id = int(max(ref_ids)) + 1
    for label in other_ids:
        if label not in mapping:
            mapping[label] = next_id
            next_id += 1
    aligned = np.array([mapping[label] for label in other])
    mismatches = int((aligned != reference).sum())
    return aligned, mismatches


def search_k(scaled: np.ndarray) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
    rows = []
    centers = {}
    for k in range(K_MIN, K_MAX + 1):
        model = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED)
        labels = model.fit_predict(scaled)
        score = float(silhouette_score(scaled, labels, metric="euclidean"))
        rows.append({"k": k, "silhouette": score, "inertia": float(model.inertia_)})
        centers[k] = model.cluster_centers_
        log(f"k={k} silhouette={score:.4f}")
    return pd.DataFrame(rows), centers


def plot_silhouette(search: pd.DataFrame, chosen: int) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.plot(search["k"], search["silhouette"], color=GREEN, marker="o")
    chosen_row = search.loc[search["k"] == chosen].iloc[0]
    ax.scatter([chosen], [chosen_row["silhouette"]], s=80, color="#8c3d22", zorder=3)
    ax.set_xlabel("Number of groups")
    ax.set_ylabel("Silhouette")
    ax.set_xticks(search["k"])
    save(fig, FIG / "silhouette.png")


def fit_kmeans(scaled: np.ndarray, k: int) -> KMeans:
    model = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED)
    model.fit(scaled)
    return model


def gmm_bic_curve(scaled: np.ndarray) -> pd.DataFrame:
    rows = []
    n = len(scaled)
    for g in range(1, K_MAX + 1):
        model = GaussianMixture(
            n_components=g,
            covariance_type="full",
            reg_covar=1e-5,
            n_init=2,
            max_iter=200,
            random_state=SEED,
        )
        model.fit(scaled)
        rows.append({"k": g, "bic": float(model.bic(scaled)), "n": int(n)})
        log(f"mixture k={g} bic={rows[-1]['bic']:.0f}")
    return pd.DataFrame(rows)


def prepare() -> tuple[pd.DataFrame, list[str], np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    selection_path = TAB / "column_selection.json"
    if not selection_path.exists():
        raise FileNotFoundError("Run select_columns first.")
    columns = json.loads(selection_path.read_text(encoding="utf-8"))["selected"]
    if not columns:
        raise RuntimeError("The column test kept no columns.")
    log("loading eligible customers")
    df = pd.read_parquet(ELIGIBLE)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=columns).reset_index(drop=True)
    raw = df[columns].to_numpy(dtype=float)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(raw)
    sample = df.sample(n=min(DIAG_SAMPLE, len(df)), random_state=SEED)
    sample_pos = sample.index.to_numpy()
    return df, columns, raw, scaled, sample_pos, scaler


def write_search(scaled_sample: np.ndarray, scaler: StandardScaler, columns: list[str]) -> pd.DataFrame:
    log(f"silhouette search on {len(scaled_sample):,} customers")
    search, sample_centers = search_k(scaled_sample)
    TAB.mkdir(parents=True, exist_ok=True)
    search.to_csv(TAB / "k_search.csv", index=False)
    center_rows = []
    for k, matrix in sample_centers.items():
        original = scaler.inverse_transform(matrix)
        for cluster_id, center in enumerate(original):
            row = {"k": k, "cluster": cluster_id}
            row.update({col: float(value) for col, value in zip(columns, center)})
            center_rows.append(row)
    pd.DataFrame(center_rows).to_csv(TAB / "k_centers_sample.csv", index=False)
    return search


def main(search_only: bool = False) -> None:
    decision_path = TAB / "k_decision.json"
    df, columns, raw, scaled, sample_pos, scaler = prepare()
    scaled_sample = scaled[sample_pos]
    search = write_search(scaled_sample, scaler, columns)
    if search_only or not decision_path.exists():
        best = search.loc[search["silhouette"].idxmax()]
        log(
            f"search written. Highest silhouette is k={int(best.k)} "
            f"({best.silhouette:.4f}). Write outputs/tables/k_decision.json to continue."
        )
        if search_only or not decision_path.exists():
            return

    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    chosen = int(decision["k"])
    plot_silhouette(search, chosen)

    log(f"K-Means with {chosen} groups on {len(df):,} customers")
    model = fit_kmeans(scaled, chosen)
    labels = model.labels_.astype(int)
    sample_labels = labels[sample_pos]
    final_silhouette = float(silhouette_score(scaled_sample, sample_labels))
    log(f"silhouette of the full fit, scored on the sample: {final_silhouette:.4f}")

    log("K-Means without standardizing, to see how many customers would move")
    raw_model = fit_kmeans(raw, chosen)
    _, moved = align_labels(labels, raw_model.labels_.astype(int))
    log(f"{moved:,} of {len(df):,} customers would move if we skipped standardizing")

    log("Ward on the sample")
    ward = AgglomerativeClustering(n_clusters=chosen, linkage="ward")
    ward_labels = ward.fit_predict(scaled_sample)
    _, ward_disagree = align_labels(sample_labels, ward_labels)

    log("Gaussian mixture on the sample")
    bic_curve = gmm_bic_curve(scaled_sample)
    bic_curve.to_csv(TAB / "gmm_bic.csv", index=False)
    gmm_k = int(bic_curve.loc[bic_curve["bic"].idxmin(), "k"])
    mixture = GaussianMixture(
        n_components=gmm_k,
        covariance_type="full",
        reg_covar=1e-5,
        n_init=3,
        max_iter=200,
        random_state=SEED,
    )
    gmm_labels = mixture.fit_predict(scaled_sample)
    _, gmm_disagree = align_labels(sample_labels, gmm_labels)
    log(f"mixture picks {gmm_k}; disagrees on {gmm_disagree:,} of the sample after matching")
    log(f"Ward disagrees on {ward_disagree:,} of the sample")

    contingency = pd.crosstab(
        pd.Series(sample_labels, name="kmeans"),
        pd.Series(gmm_labels, name="gmm"),
    )
    contingency.to_csv(TAB / "contingency_gmm.csv")
    pd.crosstab(
        pd.Series(sample_labels, name="kmeans"),
        pd.Series(ward_labels, name="ward"),
    ).to_csv(TAB / "contingency_ward.csv")

    centers_original = scaler.inverse_transform(model.cluster_centers_)
    center_table = pd.DataFrame(centers_original, columns=columns)
    center_table.insert(0, "segment", center_table.index)
    sizes = pd.Series(labels).value_counts().sort_index()
    center_table.insert(1, "n_customers", sizes.reindex(center_table["segment"]).to_numpy())
    center_table.to_csv(TAB / "kmeans_centers.csv", index=False)

    example_i = int(sample_pos[0])
    summary = {
        "k": chosen,
        "reason": decision.get("reason", ""),
        "n_customers": int(len(df)),
        "columns": columns,
        "n_init": N_INIT,
        "seed": SEED,
        "diag_sample": int(len(sample_pos)),
        "silhouette_by_k": [
            {"k": int(r.k), "silhouette": float(r.silhouette)} for r in search.itertuples()
        ],
        "final_silhouette_on_sample": final_silhouette,
        "unscaled_customers_moved": int(moved),
        "unscaled_share_moved": float(moved / len(df)),
        "ward_disagree": int(ward_disagree),
        "ward_sample": int(len(sample_pos)),
        "gmm_k": gmm_k,
        "gmm_disagree": int(gmm_disagree),
        "scaler_mean": {col: float(v) for col, v in zip(columns, scaler.mean_)},
        "scaler_scale": {col: float(v) for col, v in zip(columns, scaler.scale_)},
        "example_customer": {
            "raw": {col: float(raw[example_i, j]) for j, col in enumerate(columns)},
            "standardized": {
                col: float(scaled[example_i, j]) for j, col in enumerate(columns)
            },
        },
    }
    (TAB / "cluster_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    labels_out = df[["customer_id"]].copy()
    labels_out["segment"] = labels
    labels_out.to_parquet(ELIGIBLE.parent / "segment_labels.parquet", index=False)
    log(f"wrote labels for {len(labels_out):,} customers")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--search-only", action="store_true")
    args = parser.parse_args()
    main(search_only=args.search_only)
