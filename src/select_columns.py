"""Step 3 pictures and the Raftery–Dean column test from the class script.

The score for a candidate column is the BIC of a Gaussian mixture on the
columns chosen so far plus that candidate, minus the BIC of the mixture
without it, minus the BIC of an ordinary regression of the candidate on the
columns already chosen. Above zero, the column tells groups apart beyond what
those columns already say. Counts and the price level are logged first, the
same way the credit-card script treated skewed amounts.
"""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.config import (
    CANDIDATES,
    ELIGIBLE,
    FIG,
    G_MAX,
    SEED,
    SELECTION_SAMPLE,
    TAB,
)
from src.plots import GREEN, LINE, apply_style, save

import matplotlib.pyplot as plt


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def gmm_bic(x: np.ndarray, cache: dict, key: tuple) -> tuple[float, int]:
    if key in cache:
        return cache[key]
    n, p = x.shape
    best_bic = -np.inf
    best_g = 1
    upper = min(G_MAX, n - 1)
    for g in range(1, upper + 1):
        model = GaussianMixture(
            n_components=g,
            covariance_type="full",
            reg_covar=1e-5,
            n_init=2,
            max_iter=200,
            random_state=SEED,
        )
        model.fit(x)
        loglik = float(model.score(x) * n)
        nparams = (g - 1) + g * p + g * p * (p + 1) / 2
        bic = 2 * loglik - nparams * np.log(n)
        if bic > best_bic:
            best_bic = bic
            best_g = g
    cache[key] = (best_bic, best_g)
    return cache[key]


def regression_bic(y: np.ndarray, x: np.ndarray | None) -> float:
    n = len(y)
    if x is None or x.shape[1] == 0:
        resid = y - y.mean()
        nparams = 2
    else:
        design = np.column_stack([np.ones(n), x])
        coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
        resid = y - design @ coef
        nparams = design.shape[1] + 1
    var = max(float(np.mean(resid ** 2)), 1e-12)
    loglik = -0.5 * n * (np.log(2 * np.pi) + np.log(var) + 1)
    return 2 * loglik - nparams * np.log(n)


def raftery_dean(frame: pd.DataFrame, names: list[str]) -> tuple[list[str], pd.DataFrame]:
    scaler = StandardScaler()
    z = scaler.fit_transform(frame[names].to_numpy(dtype=float))
    cache: dict = {}
    selected: list[int] = []
    attempts: list[dict] = []

    def diff_for(candidate: int, current: list[int]) -> tuple[float, int]:
        joint_cols = current + [candidate]
        bic_joint, g_joint = gmm_bic(z[:, joint_cols], cache, tuple(joint_cols))
        if current:
            bic_x, _ = gmm_bic(z[:, current], cache, tuple(current))
            bic_reg = regression_bic(z[:, candidate], z[:, current])
        else:
            bic_x = 0.0
            bic_reg = regression_bic(z[:, candidate], None)
        return bic_joint - bic_x - bic_reg, g_joint

    for step in range(1, 25):
        so_far = ", ".join(names[i] for i in selected) or "(none)"
        scores = []
        for j, name in enumerate(names):
            if j in selected:
                continue
            delta, g_joint = diff_for(j, selected)
            log(f"round {step} try {name}: {delta:.1f} (mixture uses {g_joint})")
            row = {
                "round": step,
                "phase": "try",
                "variable": name,
                "bic_difference": delta,
                "components": g_joint,
                "selected_so_far": so_far,
                "chosen": False,
            }
            attempts.append(row)
            scores.append((delta, j, g_joint))
        best_delta, best_j, best_g = max(scores, key=lambda item: item[0])
        if best_delta <= 0:
            log("stop: no remaining column helps")
            break
        for row in attempts:
            if (
                row["round"] == step
                and row["phase"] == "try"
                and row["variable"] == names[best_j]
            ):
                row["chosen"] = True
        selected.append(best_j)
        attempts.append(
            {
                "round": step,
                "phase": "add",
                "variable": names[best_j],
                "bic_difference": best_delta,
                "components": best_g,
                "selected_so_far": ", ".join(names[i] for i in selected),
                "chosen": True,
            }
        )
        log(f"added {names[best_j]} ({best_delta:.1f})")

        removed_added = False
        while len(selected) > 1:
            worst = None
            worst_delta = 0.0
            worst_g = 1
            for j in list(selected):
                others = [i for i in selected if i != j]
                delta, g_joint = diff_for(j, others)
                log(f"round {step} keep {names[j]}: {delta:.1f}")
                attempts.append(
                    {
                        "round": step,
                        "phase": "keep",
                        "variable": names[j],
                        "bic_difference": delta,
                        "components": g_joint,
                        "selected_so_far": ", ".join(names[i] for i in selected),
                        "chosen": False,
                    }
                )
                if delta < worst_delta:
                    worst_delta = delta
                    worst = j
                    worst_g = g_joint
            if worst is None:
                break
            selected.remove(worst)
            attempts.append(
                {
                    "round": step,
                    "phase": "remove",
                    "variable": names[worst],
                    "bic_difference": worst_delta,
                    "components": worst_g,
                    "selected_so_far": ", ".join(names[i] for i in selected),
                    "chosen": False,
                }
            )
            log(f"removed {names[worst]} ({worst_delta:.1f})")
            if worst == best_j:
                removed_added = True
        if removed_added:
            log("stop: the column just added was removed")
            break

    final = [names[i] for i in selected]
    if selected:
        so_far = ", ".join(final)
        for j in selected:
            others = [i for i in selected if i != j]
            delta, g_joint = diff_for(j, others)
            attempts.append(
                {
                    "round": 0,
                    "phase": "final_keep",
                    "variable": names[j],
                    "bic_difference": delta,
                    "components": g_joint,
                    "selected_so_far": so_far,
                    "chosen": True,
                }
            )
            log(f"final keep {names[j]}: {delta:.1f}")
    return final, pd.DataFrame(attempts)


def plot_distributions(df: pd.DataFrame) -> None:
    apply_style()
    columns = [
        ("mean_price_percentile", "Position inside the product type"),
        ("cheap_share", "Share of purchases that are cheap versions"),
        ("strict_type_share", "Share of types that are always cheap"),
        ("log_n_purchases", "Log of purchase count"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.2))
    for ax, (col, title) in zip(axes.ravel(), columns):
        ax.hist(df[col], bins=40, color=GREEN, edgecolor="none")
        ax.set_title(title)
        ax.set_ylabel("Customers")
    save(fig, FIG / "distributions.png")


def plot_scatter(df: pd.DataFrame) -> None:
    apply_style()
    sample = df.sample(n=min(4_000, len(df)), random_state=SEED)
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    ax.scatter(
        sample["mean_price_percentile"],
        sample["cheap_share"],
        s=8,
        alpha=0.25,
        c=GREEN,
        linewidths=0,
    )
    ax.set_xlabel("Average position inside the product type (0 = cheapest)")
    ax.set_ylabel("Share of purchases that are cheap versions")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    save(fig, FIG / "price_position_vs_cheap_share.png")


def plot_type_ratios(types: pd.DataFrame) -> None:
    from src.config import PRICE_RATIO_MIN

    apply_style()
    ratios = types["price_ratio"].dropna()
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.hist(ratios.clip(upper=ratios.quantile(0.98)), bins=30, color=GREEN, edgecolor="none")
    ax.axvline(PRICE_RATIO_MIN, color="#8c3d22", linewidth=1.6)
    ax.set_xlabel("Upper-quartile price / lower-quartile price, inside the product type")
    ax.set_ylabel("Product types")
    save(fig, FIG / "type_price_ratios.png")


def plot_column_test(attempts: pd.DataFrame) -> None:
    apply_style()
    tries = attempts[attempts["phase"] == "try"].copy()
    if tries.empty:
        return
    rounds = list(tries["round"].unique())
    fig_h = max(4.5, 0.38 * len(tries) + 1.2)
    fig, ax = plt.subplots(figsize=(8.4, fig_h))
    y = 0
    yticks = []
    ylabels = []
    for rnd in rounds:
        block = tries[tries["round"] == rnd].sort_values("bic_difference")
        so_far = block["selected_so_far"].iloc[0]
        y += 1
        ax.text(
            0,
            y,
            f"Round {rnd}  ·  chosen so far: {so_far}",
            color=GREEN,
            fontsize=10,
            fontweight="semibold",
            va="center",
        )
        for _, row in block.iterrows():
            y += 1
            color = GREEN if row["chosen"] else "#b9ad9c"
            ax.barh(y, row["bic_difference"], color=color, height=0.7)
            yticks.append(y)
            ylabels.append(row["variable"].replace("_", " "))
        y += 0.6
    ax.axvline(0, color="#221c16", linewidth=0.8)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.set_xlabel("BIC difference  ·  above zero means the column helps")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_color(LINE)
    ax.invert_yaxis()
    save(fig, FIG / "column_test.png")


def main() -> None:
    if not ELIGIBLE.exists():
        raise FileNotFoundError(f"Run build_features first. Missing {ELIGIBLE}")
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    log("loading eligible customers")
    df = pd.read_parquet(ELIGIBLE)
    missing = [c for c in CANDIDATES if c not in df.columns]
    if missing:
        raise RuntimeError(f"Eligible table is missing {missing}")
    before = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=CANDIDATES)
    log(f"{len(df):,} customers with complete candidate columns ({before - len(df):,} dropped)")

    plot_distributions(df)
    plot_scatter(df)
    types_path = TAB / "type_spread.csv"
    if types_path.exists():
        plot_type_ratios(pd.read_csv(types_path))
    df[CANDIDATES].corr().to_csv(TAB / "candidate_correlation.csv")
    df[CANDIDATES].describe().T.to_csv(TAB / "candidate_describe.csv")

    n = min(SELECTION_SAMPLE, len(df))
    sample = df.sample(n=n, random_state=SEED)
    log(f"Raftery–Dean on {n:,} customers")
    selected, attempts = raftery_dean(sample, CANDIDATES)
    attempts.to_csv(TAB / "raftery_path.csv", index=False)
    summary = {
        "sample_size": int(n),
        "seed": SEED,
        "g_max": G_MAX,
        "candidates": CANDIDATES,
        "selected": selected,
        "n_eligible": int(len(df)),
    }
    (TAB / "column_selection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_column_test(attempts)
    log(f"columns that form the groups: {selected}")


if __name__ == "__main__":
    main()
