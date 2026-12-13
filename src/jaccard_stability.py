"""Bootstrap Jaccard stability for the options kept in step 7.

Scales the three grouping columns from 0 to 1, fits k-means with 50 starts,
then repeats a bootstrap 100 times. For each original group, the score is the
average overlap with its closest group in the bootstrap clustering (Hennig 2007).
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("HM_DATA_DIR", ROOT / "data"))
OUT = ROOT / "outputs" / "tables" / "jaccard_stability.json"
COLUMNS = ["strict_type_share", "cheap_share", "log_typical_price"]
# Four and five groups are not bootstrapped. Three is the fewest stable
# option that puts the always-cheap customer in a group of their own, so a
# higher number cannot replace it. Each extra k is about 25 minutes on the
# full table.
KS = (2, 3)
N_BOOT = 100
N_INIT = 50
SEED = 42


def load_scaled() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame = pd.read_parquet(DATA / "eligible_customers.parquet", columns=COLUMNS)
    raw = frame.to_numpy(dtype=np.float64)
    if np.isnan(raw).any():
        raise SystemExit("grouping columns contain missing values")
    low = raw.min(axis=0)
    high = raw.max(axis=0)
    span = high - low
    if np.any(span <= 0):
        raise SystemExit("a grouping column has no range")
    return (raw - low) / span, low, high


def fit_labels(x: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    model = KMeans(n_clusters=k, n_init=N_INIT, random_state=seed)
    labels = model.fit_predict(x)
    return labels.astype(np.int16), model.cluster_centers_


def jaccard_one(ref: np.ndarray, boot_idx: np.ndarray, boot_labels: np.ndarray, k: int) -> np.ndarray:
    """Overlap on the customers who appear in the bootstrap, one score per original group."""
    order = np.argsort(boot_idx, kind="mergesort")
    sorted_idx = boot_idx[order]
    sorted_lab = boot_labels[order]
    first = np.empty(len(sorted_idx), dtype=bool)
    first[0] = True
    first[1:] = sorted_idx[1:] != sorted_idx[:-1]
    uniq_idx = sorted_idx[first]
    uniq_lab = sorted_lab[first]
    ref_u = ref[uniq_idx]
    scores = np.empty(k, dtype=np.float64)
    for cluster in range(k):
        in_ref = ref_u == cluster
        best = 0.0
        for other in range(k):
            in_boot = uniq_lab == other
            intersection = np.count_nonzero(in_ref & in_boot)
            union = np.count_nonzero(in_ref | in_boot)
            if union:
                best = max(best, intersection / union)
        scores[cluster] = best
    return scores


def run_k(x: np.ndarray, k: int) -> dict:
    started = time.perf_counter()
    ref, centers = fit_labels(x, k, SEED)
    counts = np.bincount(ref, minlength=k)
    rng = np.random.default_rng(SEED + k * 1000)
    n = len(x)
    total = np.zeros(k, dtype=np.float64)
    for rep in range(N_BOOT):
        boot_idx = rng.choice(n, size=n, replace=True)
        boot_labels, _ = fit_labels(x[boot_idx], k, SEED + 10_000 + rep)
        total += jaccard_one(ref, boot_idx, boot_labels, k)
        if (rep + 1) % 10 == 0:
            elapsed = time.perf_counter() - started
            print(f"k={k} {rep + 1}/{N_BOOT} {elapsed:.0f}s", flush=True)
    mean = total / N_BOOT
    return {
        "k": k,
        "n": int(n),
        "counts": [int(c) for c in counts],
        "mean_jaccard": [round(float(v), 3) for v in mean],
        "weakest": round(float(mean.min()), 3),
        "stable": bool(mean.min() >= 0.75),
        "seconds": round(time.perf_counter() - started, 1),
        "centers_scaled": [[round(float(v), 4) for v in row] for row in centers],
    }


def main() -> None:
    x, low, high = load_scaled()
    print(f"customers {len(x):,}", flush=True)
    print("column min", [round(float(v), 4) for v in low], flush=True)
    print("column max", [round(float(v), 4) for v in high], flush=True)
    # One k at a time. A single 50-start fit already uses the cores, and four
    # fits at once would only contend for them.
    results = []
    for k in KS:
        row = run_k(x, k)
        span = high - low
        raw_centers = []
        for center in row["centers_scaled"]:
            raw = [c * s + lo for c, s, lo in zip(center, span, low)]
            raw_centers.append(
                {
                    "strict_type_share": round(float(raw[0]), 3),
                    "cheap_share": round(float(raw[1]), 3),
                    "typical_price": round(float(np.exp(raw[2])), 5),
                }
            )
        row["centers"] = raw_centers
        results.append(row)
        payload = {
            "n_customers": int(len(x)),
            "n_boot": N_BOOT,
            "n_init": N_INIT,
            "seed": SEED,
            "columns": COLUMNS,
            "scaling": "min-max 0 to 1 on the full eligible table",
            "options": results,
        }
        OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(
            f"k={row['k']} weakest={row['weakest']} stable={row['stable']} "
            f"counts={row['counts']} jaccard={row['mean_jaccard']}",
            flush=True,
        )
    print(OUT, flush=True)
    for row in results:
        print(
            f"k={row['k']} weakest={row['weakest']} stable={row['stable']} "
            f"counts={row['counts']} jaccard={row['mean_jaccard']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
