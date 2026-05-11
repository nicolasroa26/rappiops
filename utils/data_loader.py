import sqlite3
import threading
from pathlib import Path

import numpy as np
import pandas as pd

EXCEL_PATH = next((Path(__file__).parent.parent / "data").glob("*.xlsx"))

METRIC_DESCRIPTIONS = {
    "% PRO Users Who Breakeven": "Pro users recovering membership cost / Total Pro users",
    "% Restaurants Sessions With Optimal Assortment": "Sessions with 40+ restaurants / Total sessions",
    "Gross Profit UE": "Gross margin / Total orders (higher = more profitable)",
    "Lead Penetration": "Enabled stores / (Prospects + Enabled + Left Rappi)",
    "MLTV Top Verticals Adoption": "Multi-vertical users / Total users",
    "Non-Pro PTC > OP": "Non-Pro checkout-to-order conversion rate",
    "Perfect Orders": "Orders without cancellations, defects or delays / Total orders",
    "Pro Adoption": "Pro subscribers / Total Rappi users",
    "Restaurants Markdowns / GMV": "Restaurant discounts / GMV — LOWER IS BETTER",
    "Restaurants SS > ATC CVR": "Select Store to Add to Cart conversion",
    "Restaurants SST > SS CVR": "Users selecting a specific restaurant from list",
    "Retail SST > SS CVR": "Users selecting a specific retail store from list",
    "Turbo Adoption": "Turbo buyers / Total users with Turbo availability",
}

_conn: sqlite3.Connection | None = None
_metrics_df: pd.DataFrame | None = None
_orders_df: pd.DataFrame | None = None
_summary_df: pd.DataFrame | None = None
_init_lock = threading.Lock()

def load_data() -> tuple[sqlite3.Connection, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    global _conn, _metrics_df, _orders_df, _summary_df
    with _init_lock:
        if _conn is not None:
            return _conn, _metrics_df, _orders_df, _summary_df

        _metrics_df = pd.read_excel(EXCEL_PATH, sheet_name="RAW_INPUT_METRICS")
        _orders_df = pd.read_excel(EXCEL_PATH, sheet_name="RAW_ORDERS")

        _metrics_df.columns = [c.strip().replace("_ROLL", "") for c in _metrics_df.columns]
        _orders_df.columns = [c.strip() for c in _orders_df.columns]

        _metrics_df = _metrics_df.drop_duplicates(
            subset=["COUNTRY", "CITY", "ZONE", "METRIC"], keep="last"
        ).reset_index(drop=True)
        _orders_df = _orders_df.drop_duplicates(
            subset=["COUNTRY", "CITY", "ZONE"], keep="last"
        ).reset_index(drop=True)

        week_cols = [c for c in _metrics_df.columns if c.startswith("L") and c.endswith("W")]
        id_cols = ["COUNTRY", "CITY", "ZONE", "ZONE_TYPE", "ZONE_PRIORITIZATION", "METRIC"]
        _summary_df = _metrics_df[id_cols + week_cols].copy()
        for col in week_cols:
            _summary_df[col] = _summary_df.groupby("METRIC")[col].transform(
                lambda x: (x - x.mean()) / x.std() if x.std() != 0 else 0.0
            )

        _conn = sqlite3.connect(":memory:", check_same_thread=False)
        _metrics_df.to_sql("input_metrics", _conn, if_exists="replace", index=False)
        _orders_df.to_sql("orders", _conn, if_exists="replace", index=False)
        _summary_df.to_sql("summary", _conn, if_exists="replace", index=False)

        return _conn, _metrics_df, _orders_df, _summary_df

def get_db_schema() -> str:
    _, metrics_df, _, summary_df = load_data()
    metrics = sorted(metrics_df["METRIC"].unique())
    countries = sorted(metrics_df["COUNTRY"].unique())
    zone_types = sorted(metrics_df["ZONE_TYPE"].dropna().unique())
    priorities = sorted(metrics_df["ZONE_PRIORITIZATION"].dropna().unique())

    metrics_text = "\n".join(
        f"  - {m}: {METRIC_DESCRIPTIONS.get(m, '')}" for m in metrics
    )

    summary_metrics = sorted(summary_df["METRIC"].unique())
    summary_metrics_text = "\n".join(f"  - {m}" for m in summary_metrics)

    return f"""## Database Tables (SQLite, in-memory)

**input_metrics** — Operational KPIs by zone, raw values (~12 500 rows)
Columns:
  - COUNTRY: {', '.join(countries)}
  - CITY: city name
  - ZONE: neighborhood / zone name
  - ZONE_TYPE: {', '.join(zone_types)}
  - ZONE_PRIORITIZATION: {', '.join(priorities)}
  - METRIC: one of the metrics listed below
  - L8W … L0W: rolling weekly values  (L0W = current week, L8W = 8 weeks ago)

Available metrics:
{metrics_text}

**orders** — Weekly order volume by zone (~1 200 rows)
Columns: COUNTRY | CITY | ZONE | L8W … L0W  (order counts)

**summary** — Normalized performance scores by zone (~same dimensions as input_metrics)
Columns: COUNTRY | CITY | ZONE | ZONE_TYPE | ZONE_PRIORITIZATION | METRIC | L8W … L0W
  - Values are normalized (z-scores or relative performance). Range approx -1 to +1.
  - Positive = above average vs peers; Negative = below average vs peers.
  - Use this table to: rank zones overall, compare metrics on the same scale, find worst/best performers without knowing raw metric units.
  - Available metrics in summary:
{summary_metrics_text}

Important notes:
- Higher is better for ALL metrics EXCEPT "Restaurants Markdowns / GMV" (lower is better).
- Week-over-week change: (L0W - L1W) / L1W * 100
- Use LIKE '%term%' for flexible text matching on ZONE / CITY names.
- Always LIMIT to ≤20 rows unless the user explicitly requests all data.
- Join input_metrics and summary on (COUNTRY, CITY, ZONE, METRIC) to combine raw values with normalized scores.
"""