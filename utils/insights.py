import json
import math

from langchain_core.messages import HumanMessage, SystemMessage
from utils.llm import DEFAULT_MODEL, build_chat_model, is_free, model_id, price_table
from utils.telemetry import span
import numpy as np
import pandas as pd

from utils.data_loader import METRIC_DESCRIPTIONS, load_data

WEEKS = [f"L{i}W" for i in range(8, -1, -1)]

def _pct(value: float) -> str:
    return f"{value:.1%}"


def _safe_json(obj) -> str:
    def default(v):
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return None
        raise TypeError
    return json.dumps(obj, default=default)



def detect_anomalies(df: pd.DataFrame, threshold: float = 0.10) -> pd.DataFrame:
    """Zones with |WoW change| ≥ threshold for any metric (requires meaningful baseline)."""
    d = df.copy()
    d = d[d["L1W"].abs() >= 0.01]
    d["wow_pct"] = (d["L0W"] - d["L1W"]) / d["L1W"].abs()
    d["wow_pct"] = d["wow_pct"].clip(-5, 5)
    mask = d["wow_pct"].abs() >= threshold
    return (
        d[mask]
        .sort_values("wow_pct", key=abs, ascending=False)
        [["COUNTRY", "CITY", "ZONE", "ZONE_TYPE", "METRIC", "L1W", "L0W", "wow_pct"]]
        .head(20)
        .reset_index(drop=True)
    )


def detect_deteriorating_trends(df: pd.DataFrame, min_streak: int = 3) -> pd.DataFrame:
    """Metrics with ≥ min_streak consecutive weekly declines."""
    d = df.copy()
    week_values = d[WEEKS].values.astype(float)
    diffs = np.diff(week_values, axis=1)

    def max_neg_streak(arr: np.ndarray) -> int:
        count = max_count = 0
        for v in arr:
            if not np.isnan(v) and v < 0:
                count += 1
                max_count = max(max_count, count)
            else:
                count = 0
        return max_count

    d["decline_streak"] = [max_neg_streak(row) for row in diffs]
    d = d[d["decline_streak"] >= min_streak].copy()
    d["change_4w_pct"] = (d["L0W"] - d["L4W"]) / d["L4W"].abs().replace(0, np.nan) * 100
    return (
        d.sort_values("decline_streak", ascending=False)
        [["COUNTRY", "CITY", "ZONE", "ZONE_TYPE", "METRIC", "decline_streak", "change_4w_pct", "L4W", "L0W"]]
        .head(20)
        .reset_index(drop=True)
    )


def detect_benchmarking(df: pd.DataFrame, z_threshold: float = 1.5) -> pd.DataFrame:
    """Zones significantly above/below peers (same country + zone_type)."""
    d = df.copy()
    grp = d.groupby(["COUNTRY", "ZONE_TYPE", "METRIC"])["L0W"]
    d["peer_mean"] = grp.transform("mean")
    d["peer_std"] = grp.transform("std")
    d["z_score"] = (d["L0W"] - d["peer_mean"]) / d["peer_std"].replace(0, np.nan)
    mask = d["z_score"].abs() >= z_threshold
    return (
        d[mask]
        .sort_values("z_score", key=abs, ascending=False)
        [["COUNTRY", "CITY", "ZONE", "ZONE_TYPE", "METRIC", "L0W", "peer_mean", "z_score"]]
        .head(20)
        .reset_index(drop=True)
    )


def detect_correlations(df: pd.DataFrame, min_corr: float = 0.5) -> pd.DataFrame:
    """Strong correlations between metric pairs across all zones."""
    pivot = df.pivot_table(index=["COUNTRY", "ZONE"], columns="METRIC", values="L0W")
    corr = pivot.corr()
    metrics = list(corr.columns)
    pairs = []
    for i in range(len(metrics)):
        for j in range(i + 1, len(metrics)):
            val = corr.iloc[i, j]
            if not np.isnan(val) and abs(val) >= min_corr:
                pairs.append({
                    "metric_1": metrics[i],
                    "metric_2": metrics[j],
                    "correlation": round(val, 3),
                    "direction": "positive" if val > 0 else "negative",
                })
    return (
        pd.DataFrame(pairs)
        .sort_values("correlation", key=abs, ascending=False)
        .head(10)
        .reset_index(drop=True)
    )


def detect_opportunities(orders_df: pd.DataFrame, metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Zones with strong 3-week order growth worth prioritizing."""
    o = orders_df.copy()
    o = o[o["L3W"] >= 50].copy()
    o["growth_3w_pct"] = (o["L0W"] - o["L3W"]) / o["L3W"] * 100

    po = metrics_df[metrics_df["METRIC"] == "Perfect Orders"][
        ["COUNTRY", "CITY", "ZONE", "L0W"]
    ].rename(columns={"L0W": "perfect_orders"})

    lead = metrics_df[metrics_df["METRIC"] == "Lead Penetration"][
        ["COUNTRY", "CITY", "ZONE", "L0W"]
    ].rename(columns={"L0W": "lead_penetration"})

    merged = (
        o.merge(po, on=["COUNTRY", "CITY", "ZONE"], how="left")
        .merge(lead, on=["COUNTRY", "CITY", "ZONE"], how="left")
    )
    growing = merged[merged["growth_3w_pct"] > 5].copy()
    growing["opportunity_type"] = growing.apply(
        lambda r: "Quality gap"
        if pd.notna(r["perfect_orders"]) and r["perfect_orders"] < 0.85
        else "High growth",
        axis=1,
    )
    return (
        growing.sort_values("growth_3w_pct", ascending=False)
        [["COUNTRY", "CITY", "ZONE", "L0W", "growth_3w_pct", "perfect_orders", "lead_penetration", "opportunity_type"]]
        .head(20)
        .reset_index(drop=True)
    )


def _findings_to_json(anomalies, trends, benchmarks, correlations, opportunities) -> str:
    def df_to_list(df: pd.DataFrame) -> list:
        return json.loads(df.to_json(orient="records"))

    findings = {
        "anomalies_wow_gt10pct": df_to_list(anomalies),
        "deteriorating_trends_3plus_weeks": df_to_list(trends),
        "benchmarking_outliers_z_gt1_5": df_to_list(benchmarks),
        "metric_correlations": df_to_list(correlations),
        "growth_opportunities": df_to_list(opportunities),
    }
    return _safe_json(findings)


_SYSTEM_INSIGHTS = """\
You are Rappi's Chief Analytics Officer. Based on statistical findings provided by the user, \
write a comprehensive executive insights report in Markdown.

## Metric Descriptions
{metric_desc}

## Report Structure (follow exactly)
# Rappi Operations — Weekly Intelligence Report

## Executive Summary
(3–5 bullet points, each ≤ 2 sentences. Focus on the most critical and actionable findings.)

## 1. Anomalies — Sudden Changes
(List top 5 anomalous zone-metric combinations. Explain business impact of each.)

## 2. Deteriorating Trends — Sustained Decline
(List top 5 zones/metrics with 3+ consecutive weeks of decline. Explain urgency.)

## 3. Benchmarking — Outlier Zones
(List top 5 zones that significantly over- or under-perform vs peers. Explain why this matters.)

## 4. Metric Correlations — Key Relationships
(Describe the strongest correlations and their strategic implications.)

## 5. Growth Opportunities
(List top 5 zones with the highest order growth. Note any quality gaps to address.)

## Recommended Actions
(7 specific, actionable recommendations for operations teams. Who should do what.)

---
Guidelines: Use actual numbers from the data. Be specific about countries/zones/metrics. \
Keep executive summary ≤ 150 words. Total report ≤ 900 words. Write in Spanish.
"""

_USER_INSIGHTS = """\
## Statistical Findings
```json
{findings}
```

Write the executive report now.
"""

def generate_report(
    anomalies: pd.DataFrame,
    trends: pd.DataFrame,
    benchmarks: pd.DataFrame,
    correlations: pd.DataFrame,
    opportunities: pd.DataFrame,
    model_name: str = DEFAULT_MODEL,
) -> tuple[str, float]:
    findings_json = _findings_to_json(anomalies, trends, benchmarks, correlations, opportunities)
    metric_desc = "\n".join(f"- {k}: {v}" for k, v in METRIC_DESCRIPTIONS.items())
    system_text = _SYSTEM_INSIGHTS.format(metric_desc=metric_desc)
    if is_free(model_name):
        system = SystemMessage(content=system_text)
    else:
        system = SystemMessage(content=[{"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}])

    with span("insights.report", **{"gen_ai.request.model": model_id(model_name)}) as sp:
        response = build_chat_model(model_name, max_tokens=3000).invoke(
            [system, HumanMessage(content=_USER_INSIGHTS.format(findings=findings_json))]
        )
        meta = response.usage_metadata or {}
        n_in, n_out = meta.get("input_tokens", 0), meta.get("output_tokens", 0)
        details = meta.get("input_token_details", {}) or {}
        sp.set_attribute("gen_ai.usage.input_tokens", n_in)
        sp.set_attribute("gen_ai.usage.output_tokens", n_out)

    p_in, p_out, p_cr, p_cw = price_table(model_name)
    cost = round(
        n_in * p_in + n_out * p_out
        + details.get("cache_read", 0) * p_cr + details.get("cache_creation", 0) * p_cw,
        4,
    )
    text = response.content if isinstance(response.content, str) else "".join(
        b.get("text", "") for b in response.content if isinstance(b, dict)
    )
    return text, cost


def run_insights() -> tuple[str, dict[str, pd.DataFrame], float]:
    """Compute all insights and return (markdown_report, raw_dataframes, cost_usd)."""
    _, metrics_df, orders_df, _ = load_data()

    anomalies = detect_anomalies(metrics_df)
    trends = detect_deteriorating_trends(metrics_df)
    benchmarks = detect_benchmarking(metrics_df)
    correlations = detect_correlations(metrics_df)
    opportunities = detect_opportunities(orders_df, metrics_df)

    report, cost = generate_report(anomalies, trends, benchmarks, correlations, opportunities)

    raw = {
        "anomalies": anomalies,
        "deteriorating_trends": trends,
        "benchmarking": benchmarks,
        "correlations": correlations,
        "opportunities": opportunities,
    }
    return report, raw, cost
