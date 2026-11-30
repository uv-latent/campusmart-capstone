"""Matplotlib/Seaborn charts from Sessions 15-16 and dashboard preview PNGs."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PALETTE = ["#176b87", "#f4a261", "#2a9d8f", "#8d99ae", "#e76f51", "#457b9d"]


def _finish(fig: plt.Figure, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_all_static(
    frames: Dict[str, pd.DataFrame], output_dir: str | Path
) -> Dict[str, str]:
    """Create five presentation-ready PNGs plus a dashboard preview."""
    out = Path(output_dir)
    static = out / "static"
    static.mkdir(parents=True, exist_ok=True)
    traffic = frames["daily_traffic"]
    orders = frames["orders"].merge(
        frames["customers"][["customer_id", "campus_zone"]],
        on="customer_id", how="left",
    )
    sns.set_theme(style="whitegrid", palette=PALETTE)
    paths: Dict[str, str] = {}

    # Histogram — univariate shape.
    fig, ax = plt.subplots(figsize=(8, 4.6))
    sns.histplot(orders["line_total"], bins=40, kde=True, color=PALETTE[0], ax=ax)
    ax.set_title("Most CampusMart orders are small, with a long high-value tail")
    ax.set_xlabel("Order value (₹)")
    ax.set_ylabel("Number of orders")
    paths["histogram"] = str(_finish(fig, static / "01_order_value_histogram.png"))

    # Boxplot by category — five-number summary across groups.
    fig, ax = plt.subplots(figsize=(9, 4.6))
    sns.boxplot(data=orders, x="category", y="line_total", hue="category", legend=False, ax=ax)
    ax.set_title("Electronics orders have the widest value spread")
    ax.set_xlabel("Product category")
    ax.set_ylabel("Order value (₹)")
    ax.tick_params(axis="x", rotation=20)
    paths["boxplot"] = str(_finish(fig, static / "02_order_value_by_category_boxplot.png"))

    # Scatter — bivariate relationship.
    fig, ax = plt.subplots(figsize=(8, 4.6))
    sample = orders.sample(n=min(1200, len(orders)), random_state=42)
    sns.scatterplot(
        data=sample, x="delivery_days", y="rating", hue="category", alpha=0.65, s=35, ax=ax
    )
    ax.set_title("Slower deliveries tend to receive lower ratings")
    ax.set_xlabel("Delivery days")
    ax.set_ylabel("Customer rating")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    paths["scatter"] = str(_finish(fig, static / "03_delivery_vs_rating_scatter.png"))

    # Heatmap — multivariate correlations.
    corr_cols = ["unit_price", "quantity", "discount_pct", "delivery_days", "rating", "line_total"]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    sns.heatmap(orders[corr_cols].corr(), annot=True, fmt=".2f", cmap="Blues", ax=ax, vmin=-1, vmax=1)
    ax.set_title("Order value tracks unit price and quantity, not rating")
    paths["heatmap"] = str(_finish(fig, static / "04_correlation_heatmap.png"))

    # Time series with rolling average.
    tmp = traffic.copy()
    tmp["date"] = pd.to_datetime(tmp["date"])
    tmp = tmp.sort_values("date")
    tmp["rolling_7"] = tmp["revenue"].rolling(7).mean()
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(tmp["date"], tmp["revenue"], color="#b8c9d4", lw=1, label="Daily revenue")
    ax.plot(tmp["date"], tmp["rolling_7"], color=PALETTE[0], lw=2.2, label="7-day average")
    ax.set_title("Revenue grows steadily with a weekly rhythm and exam-month dips")
    ax.set_xlabel("Date")
    ax.set_ylabel("Revenue (₹)")
    ax.legend()
    fig.autofmt_xdate()
    paths["time_series"] = str(_finish(fig, static / "05_revenue_trend.png"))

    # Dashboard preview as a single PNG for the PDF report.
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    axes = axes.ravel()
    sns.histplot(orders["line_total"], bins=30, color=PALETTE[0], ax=axes[0])
    axes[0].set_title("Order value distribution")
    zone = orders.groupby("campus_zone")["line_total"].mean().sort_values(ascending=False)
    axes[1].bar(zone.index, zone.values, color=PALETTE[2])
    axes[1].set_title("Average order value by zone")
    axes[1].set_ylim(0, zone.max() * 1.15)
    axes[1].tick_params(axis="x", rotation=20)
    axes[2].plot(tmp["date"], tmp["rolling_7"], color=PALETTE[0], lw=2)
    axes[2].set_title("Revenue trend (7-day average)")
    axes[2].tick_params(axis="x", rotation=20)
    cat = orders.groupby("category")["order_id"].count().sort_values(ascending=False)
    axes[3].bar(cat.index, cat.values, color=PALETTE[5])
    axes[3].set_title("Orders by category")
    axes[3].set_ylim(0, cat.max() * 1.15)
    axes[3].tick_params(axis="x", rotation=20)
    fig.suptitle("CampMart Executive Dashboard — Static Preview", fontsize=15, weight="bold")
    paths["dashboard_preview"] = str(_finish(fig, out / "campusmart_dashboard_preview.png"))
    return paths


def plot_confusion_matrix(cm, labels: list[str], path: str | Path) -> str:
    path = Path(path)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix — best model")
    return str(_finish(fig, path))
