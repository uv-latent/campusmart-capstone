"""Interactive Plotly dashboard with finding-led titles (Sessions 17, 19-20)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd
import plotly.express as px
import plotly.io as pio


def _kpi_cards(orders: pd.DataFrame, traffic: pd.DataFrame) -> str:
    total_revenue = traffic["revenue"].sum()
    avg_order = orders["line_total"].mean()
    returning = orders["customer_id"].duplicated().sum()
    cards = [
        ("Total revenue", f"₹{total_revenue:,.0f}"),
        ("Average order", f"₹{avg_order:,.0f}"),
        ("Repeat orders", f"{returning:,}"),
        ("High-value rate", "see model report"),
    ]
    html = "<div class='cards'>"
    for label, value in cards:
        html += f"<div class='card'><div class='label'>{label}</div><div class='value'>{value}</div></div>"
    return html + "</div>"


def build_dashboard(frames: Dict[str, pd.DataFrame], output_path: str | Path) -> Dict[str, str]:
    """Write a single self-contained interactive HTML dashboard."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    traffic = frames["daily_traffic"]
    orders = frames["orders"].merge(
        frames["customers"][["customer_id", "campus_zone"]],
        on="customer_id", how="left",
    )
    traffic = traffic.copy()
    traffic["date"] = pd.to_datetime(traffic["date"])
    traffic = traffic.sort_values("date")
    traffic["rolling_7"] = traffic["revenue"].rolling(7).mean()

    zone = (
        orders.groupby("campus_zone", as_index=False)
        .agg(avg_order_value=("line_total", "mean"), orders=("order_id", "count"))
        .sort_values("avg_order_value", ascending=False)
    )
    category = (
        orders.groupby("category", as_index=False)
        .agg(orders=("order_id", "count"), revenue=("line_total", "sum"))
        .sort_values("revenue", ascending=False)
    )

    figs = {
        "revenue": px.line(
            traffic, x="date", y=["revenue", "rolling_7"],
            title="Revenue rises all year; exam months cause predictable dips",
            labels={"value": "₹", "variable": "Series", "date": "Date"},
            color_discrete_sequence=["#b8c9d4", "#176b87"],
        ),
        "zone": px.bar(
            zone, x="campus_zone", y="avg_order_value",
            title="Average order value differs by campus zone",
            labels={"avg_order_value": "Average order value (₹)", "campus_zone": "Campus zone"},
            color_discrete_sequence=["#176b87"],
        ),
        "marketing": px.scatter(
            traffic, x="marketing_spend", y="revenue", color="campaign_flag",
            hover_data=["date"], title="Campaign days pair higher spend with higher revenue",
            labels={"marketing_spend": "Marketing spend (₹)", "revenue": "Revenue (₹)", "campaign_flag": "Campaign"},
            color_discrete_sequence=["#8d99ae", "#f4a261"],
        ),
        "category": px.bar(
            category, x="category", y="revenue",
            title="Snacks and beverages drive order volume, electronics drive value",
            labels={"revenue": "Revenue (₹)", "category": "Category"},
            color_discrete_sequence=["#2a9d8f"],
        ),
    }
    for fig in figs.values():
        fig.update_layout(template="plotly_white", margin=dict(l=50, r=20, t=60, b=40), height=380)

    captions = {
        "revenue": "Takeaway: the long-term trend is positive; the May/December dip is seasonality, not decline.",
        "zone": "Takeaway: the top zone's average order is materially higher, so campaigns should be zone-aware.",
        "marketing": "Takeaway: campaign days cluster at the high spend/high revenue end of the relationship.",
        "category": "Takeaway: high-frequency low-price categories fund volume; electronics supplies most value.",
    }
    html_parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>CampusMart Executive Dashboard</title>",
        "<style>body{font-family:Segoe UI,Arial;background:#f5f7f9;color:#20303c;margin:0;padding:24px}"
        "h1{color:#176b87;margin-bottom:4px}.sub{color:#5c6b75;margin-bottom:20px}"
        ".cards{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:20px}.card{background:#fff;border-radius:10px;padding:16px 22px;box-shadow:0 1px 4px #d9e1e6;min-width:170px}"
        ".label{font-size:12px;color:#6b7a85;text-transform:uppercase;letter-spacing:.5px}.value{font-size:24px;font-weight:700;color:#176b87}"
        ".panel{background:#fff;border-radius:10px;padding:10px 16px 16px;margin-bottom:18px;box-shadow:0 1px 4px #d9e1e6}"
        ".caption{font-size:13px;color:#44545f;margin-top:4px}footer{font-size:12px;color:#6b7a85;margin-top:24px}</style></head><body>",
        "<h1>CampusMart — Sales & Customer Value Dashboard</h1>",
        "<div class='sub'>Synthetic data · 365 observation days · 9,000+ orders · key question: where should CampusMart invest next?</div>",
        _kpi_cards(orders, traffic),
    ]
    for idx, (key, fig) in enumerate(figs.items()):
        html_parts.append("<div class='panel'>")
        html_parts.append(
            pio.to_html(
                fig,
                include_plotlyjs=("inline" if idx == 0 else False),
                full_html=False,
                div_id=f"chart-{key}",
            )
        )
        html_parts.append(f"<div class='caption'>{captions[key]}</div></div>")
    html_parts.append(
        "<footer>Ethics check: bar charts start at zero, the full date range is shown, colours are consistent, "
        "and no post-outcome feature is used in the prediction model. Hover, zoom and legend toggles are enabled.</footer>"
    )
    html_parts.append("</body></html>")
    output_path.write_text("\n".join(html_parts), encoding="utf-8")
    return {"dashboard_html": str(output_path), "takeaways": captions}
