"""Security + behaviour tests for the structured query engine. No network, no LLM."""
import json
import sqlite3

import pytest
from pydantic import ValidationError

from utils.data_loader import load_data
from utils.query_engine import METHOD_DOCS, QueryEngine, canonical_request, get_engine, parse_request


@pytest.fixture(scope="module")
def engine() -> QueryEngine:
    return get_engine()


@pytest.fixture(scope="module")
def conn() -> sqlite3.Connection:
    return load_data()[0]


def n_orders(conn) -> int:
    return conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]


# ── the connection itself is read-only ──
@pytest.mark.parametrize("sql", [
    "DELETE FROM orders",
    "DELETE FROM orders WHERE COUNTRY = 'MX'",
    "DROP TABLE orders",
    "INSERT INTO orders (COUNTRY) VALUES ('XX')",
    "UPDATE input_metrics SET L0W = 0",
    "CREATE TABLE evil (a)",
    "ALTER TABLE orders ADD COLUMN x",
    "PRAGMA query_only = OFF",
    "ATTACH DATABASE 'evil.db' AS evil",
    "SELECT load_extension('x')",
])
def test_connection_rejects_anything_but_reads(conn, sql):
    before = n_orders(conn)
    with pytest.raises(sqlite3.Error):
        conn.execute(sql)
    assert n_orders(conn) == before


# ── the agent cannot express SQL, only a closed grammar ──
@pytest.mark.parametrize("payload", [
    {"method": "ranking", "metric": "Perfect Orders", "sql": "DELETE FROM orders"},          # unknown field
    {"method": "ranking", "metric": "Perfect Orders", "week": "L0W; DROP TABLE orders"},     # week not in whitelist
    {"method": "ranking", "metric": "Perfect Orders'; DROP TABLE orders; --"},               # metric not in catalog
    {"method": "aggregate", "metric": "Orders", "group_by": ["ZONE; DROP TABLE orders"]},    # dimension not in whitelist
    {"method": "ranking", "metric": "Perfect Orders", "limit": 10_000},                      # row cap
    {"method": "drop_table"},                                                                # unknown method
    {"method": "ranking", "metric": "Perfect Orders", "filters": {"country": ["MX'; --"]}},  # country not a code
    {"method": "ranking", "metric": "Perfect Orders", "filters": {"raw": "1=1"}},            # unknown filter
])
def test_malformed_or_malicious_requests_are_rejected(engine, conn, payload):
    before = n_orders(conn)
    out = json.loads(engine.run_json(payload))
    assert "error" in out and "data" not in out
    assert n_orders(conn) == before


@pytest.mark.parametrize("text", [
    "x'; DROP TABLE orders; --",
    "' OR '1'='1",
    "%",
    "Robert'); DROP TABLE input_metrics;--",
])
def test_free_text_is_bound_as_a_parameter(engine, conn, text):
    before = n_orders(conn)
    for request in (
        {"method": "trend", "metric": "Perfect Orders", "filters": {"zone": text, "city": text}},
        {"method": "lookup", "text": text},
    ):
        out = engine.run(request)
        assert out["rows"] == 0  # never matches everything, never executes
    assert n_orders(conn) == before


# ── semantics ──
def test_metric_aliases_and_typos():
    assert parse_request({"method": "ranking", "metric": "Pro Adoption"}).metric == "Pro Adoption (Last Week Status)"
    assert parse_request({"method": "ranking", "metric": "perfect orders"}).metric == "Perfect Orders"
    with pytest.raises(ValidationError) as exc:
        parse_request({"method": "ranking", "metric": "Perfect Ordrs"})
    assert "Perfect Orders" in str(exc.value)  # suggests the right name


def test_country_names_and_strings_are_coerced():
    req = parse_request({"method": "ranking", "metric": "Perfect Orders", "filters": {"country": "México"}})
    assert req.filters.country == ["MX"]


def test_accent_and_underscore_insensitive_zone_matching(engine):
    assert engine.run({"method": "lookup", "text": "bariloche centro"})["rows"] >= 1
    assert engine.run({"method": "lookup", "text": "usaquen"})["rows"] >= 1


def test_ranking_respects_polarity(engine):
    best = engine.run({"method": "ranking", "metric": "Restaurants Markdowns / GMV", "order": "best", "limit": 3})
    highest = engine.run({"method": "ranking", "metric": "Restaurants Markdowns / GMV", "order": "highest", "limit": 3})
    assert best["data"][0]["value"] < highest["data"][0]["value"]


def test_truncation_is_explicit(engine):
    out = engine.run({"method": "ranking", "metric": "Perfect Orders", "limit": 5})
    assert out["returned"] == 5 and out["rows"] > 5 and out["truncated"] is True


def test_out_of_range_values_are_flagged(engine):
    out = engine.run({"method": "aggregate", "metric": "Lead Penetration", "group_by": ["COUNTRY"]})
    assert any("CALIDAD DE DATOS" in w for w in out["warnings"])
    clean = engine.run({"method": "aggregate", "metric": "Perfect Orders", "group_by": ["COUNTRY"]})
    assert "warnings" not in clean


def test_trend_per_zone_includes_country_and_city(engine):
    out = engine.run({"method": "trend", "metric": "Perfect Orders", "group_by": ["ZONE"], "filters": {"zone": "Chapinero"}})
    assert {"COUNTRY", "CITY", "ZONE", "L0W"} <= set(out["columns"])


def test_percentile_screen_reports_thresholds(engine):
    out = engine.run({"method": "screen", "conditions": [
        {"metric": "Lead Penetration", "op": ">=", "percentile": 0.75},
        {"metric": "Perfect Orders", "op": "<=", "percentile": 0.25}]})
    assert "Umbrales" in out["notes"][0] and out["rows"] > 0


def test_condition_needs_exactly_one_threshold():
    with pytest.raises(ValidationError):
        parse_request({"method": "screen", "conditions": [
            {"metric": "Perfect Orders", "op": ">", "value": 1, "percentile": 0.5}]})
    with pytest.raises(ValidationError):
        parse_request({"method": "screen", "conditions": [{"metric": "Perfect Orders", "op": ">"}]})


def test_week_order_is_validated():
    with pytest.raises(ValidationError):
        parse_request({"method": "change", "metric": "Orders", "from_week": "L0W", "to_week": "L5W"})


def test_profile_ambiguity_gives_actionable_error(engine):
    out = json.loads(engine.run_json({"method": "profile", "zone": "Centro"}))
    assert "error" in out and "lookup" in out["hint"]


def test_flat_arguments_are_wrapped_but_still_strictly_validated():
    from utils.bot import query_data, wrap_flat_args

    flat = {"method": "ranking", "metric": "Perfect Orders", "limit": 3}
    assert json.loads(query_data.invoke(wrap_flat_args(flat)))["returned"] == 3
    assert wrap_flat_args({"request": flat}) == {"request": flat}  # already nested: untouched
    with pytest.raises(ValidationError):  # wrapping must not loosen validation
        query_data.invoke(wrap_flat_args({**flat, "sql": "DELETE FROM orders"}))


def test_canonical_request_ignores_cosmetic_differences():
    a = canonical_request({"method": "ranking", "metric": "pro adoption", "limit": 10, "week": "L0W"})
    b = canonical_request({"method": "ranking", "metric": "Pro Adoption (Last Week Status)"})
    assert a == b


@pytest.mark.parametrize("name,_when,example", METHOD_DOCS, ids=[d[0] for d in METHOD_DOCS])
def test_documented_examples_are_valid_and_run(engine, name, _when, example):
    assert "error" not in json.loads(engine.run_json(example))


def test_engine_is_safe_under_concurrent_use(engine):
    """Regression: parallel agent runs share one locked connection; this used to deadlock."""
    from concurrent.futures import ThreadPoolExecutor

    requests = [
        {"method": "ranking", "metric": "Perfect Orders", "limit": 3},
        {"method": "aggregate", "metric": "Orders", "group_by": ["COUNTRY"]},
        {"method": "screen", "conditions": [{"metric": "Perfect Orders", "op": "<=", "percentile": 0.25}]},
    ] * 8
    with ThreadPoolExecutor(max_workers=6) as pool:
        outs = list(pool.map(lambda r: engine.run_json(r), requests, timeout=60))
    assert all('"error"' not in o[:12] for o in outs)
    assert engine.fingerprint()["orders"] == 1242


def test_common_model_slips_are_normalized_before_strict_validation():
    from utils.bot import query_data, wrap_flat_args

    slip = {"method": "ranking", "metric": "Gross Profit UE", "limit": 3,
            "filters": {"country": ["BR"], "zone_type": ["Wealthy"], "ZONE_PRIORITIZATION": ["High Priority"]}}
    assert json.loads(query_data.invoke(wrap_flat_args(slip)))["rows"] > 0
    with pytest.raises(ValidationError):  # a wrong *value* is still rejected
        query_data.invoke(wrap_flat_args({**slip, "filters": {"zone_type": ["Rich"]}}))
