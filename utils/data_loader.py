import sqlite3
import threading
import unicodedata
from pathlib import Path

import pandas as pd

from utils.schema import METRICS

EXCEL_PATH = next((Path(__file__).parent.parent / "data").glob("*.xlsx"))

# Kept for utils/insights.py. Derived from the schema so there is a single source of truth.
METRIC_DESCRIPTIONS = {m.name: m.description for m in METRICS if m.unit != "count"}

_conn: sqlite3.Connection | None = None
_metrics_df: pd.DataFrame | None = None
_orders_df: pd.DataFrame | None = None
_summary_df: pd.DataFrame | None = None
_init_lock = threading.Lock()

# The locked connection (Python authorizer callback) must never be used by two threads at once:
# every access goes through this lock (the query engine does; see QueryEngine._fetch).
DB_LOCK = threading.RLock()

# Only these SQL functions may run on the locked connection (defense in depth: the
# query engine already generates the SQL from a closed set of templates).
_ALLOWED_FUNCTIONS = frozenset({
    "count", "avg", "sum", "min", "max", "abs", "round", "coalesce", "ifnull",
    "nullif", "lower", "like", "fold",
})


def fold_text(value) -> str:
    """Lowercase, strip accents and treat '_' / '-' as spaces, so 'Usaquén' matches 'usaquen'
    and 'Bariloche Centro' matches 'BARILOCHE_CENTRO'."""
    if value is None:
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(c for c in text if not unicodedata.combining(c)).casefold()
    return " ".join(text.replace("_", " ").replace("-", " ").split())


def _authorizer(action, arg1, arg2, dbname, source):
    """SQLite authorizer: reads only. Anything that could write, attach or run PRAGMA is denied."""
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION:
        return sqlite3.SQLITE_OK if (arg2 or "").lower() in _ALLOWED_FUNCTIONS else sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_DENY


def _lock_read_only(conn: sqlite3.Connection) -> None:
    """Called once, after the data is loaded. From here on the connection cannot modify anything."""
    conn.execute("PRAGMA query_only = ON")
    conn.set_authorizer(_authorizer)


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

        # One row per zone with its static attributes, so `orders` can be filtered by zone type.
        zone_dim = (
            _metrics_df[["COUNTRY", "CITY", "ZONE", "ZONE_TYPE", "ZONE_PRIORITIZATION"]]
            .drop_duplicates(subset=["COUNTRY", "CITY", "ZONE"], keep="first")
            .reset_index(drop=True)
        )

        conn = sqlite3.connect(":memory:", check_same_thread=False)
        conn.create_function("fold", 1, fold_text, deterministic=True)
        _metrics_df.to_sql("input_metrics", conn, if_exists="replace", index=False)
        _orders_df.to_sql("orders", conn, if_exists="replace", index=False)
        _summary_df.to_sql("summary", conn, if_exists="replace", index=False)  # internal; not exposed to the agent
        zone_dim.to_sql("zone_dim", conn, if_exists="replace", index=False)

        _lock_read_only(conn)
        _conn = conn
        return _conn, _metrics_df, _orders_df, _summary_df
