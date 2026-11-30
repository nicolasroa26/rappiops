"""Deterministic (no-LLM) evaluation helpers: fact coverage, tool-call comparison, behaviours.

These are cheap and reproducible, so they run on every case. The LLM-judged ragas metrics
(see evals/ragas_eval.py) complement them for what cannot be checked with code.
"""
from __future__ import annotations

import json
import re
from typing import Any

from utils.data_loader import fold_text
from utils.query_engine import canonical_request

_NUM = re.compile(r"-?\d[\d.,]*")
_TEXT_KEYS = {"city", "zone", "text"}


# ───────────────────────────── numeric / text facts ─────────────────────────────
def extract_numbers(text: str) -> list[float]:
    """All numbers in a text, tolerant to es/en separators ('274,376', '274.376', '15,1', '39,390.0%')."""
    out: list[float] = []
    for tok in _NUM.findall(text.replace("−", "-")):
        tok = tok.rstrip(".,")
        candidates = {
            tok.replace(",", ""),                       # 1,234.5 -> 1234.5
            tok.replace(".", "").replace(",", "."),     # 1.234,5 -> 1234.5
            tok.replace(",", "."),                      # 15,1 -> 15.1
        }
        for c in candidates:
            try:
                out.append(float(c))
            except ValueError:
                pass
    return out


def number_matches(expected: float, found: list[float], tolerance: float | None = None) -> bool:
    """Match if any found number equals `expected`, or `expected*100` (ratio shown as a percentage)."""
    rel = tolerance if tolerance is not None else 0.01
    for c in found:
        if abs(c - expected) <= max(rel * abs(expected), 0.0006):
            return True
        if abs(expected) <= 1.0 and abs(c - 100 * expected) <= max(rel * abs(100 * expected), 0.06):
            return True
    return False


def fact_coverage(facts: list[dict], response: str) -> tuple[float | None, list[str]]:
    """Fraction of key facts present in the response. Returns (None, []) when there are no facts."""
    if not facts:
        return None, []
    found = extract_numbers(response)
    folded = fold_text(response)
    missing: list[str] = []
    for f in facts:
        if f["kind"] == "number":
            ok = number_matches(float(f["value"]), found, f.get("tolerance"))
        else:
            ok = fold_text(f["value"]) in folded
        if not ok:
            missing.append(f"{f['kind']}:{f['value']}")
    return 1 - len(missing) / len(facts), missing


# ───────────────────────────── tool-call comparison ─────────────────────────────
def flatten_request(request: dict) -> dict[str, str]:
    """Canonical flat form of a query_data request: {'method': 'ranking', 'filters.country': "['CO']", ...}.

    Flattening gives partial credit per field in ragas' ToolCallAccuracy (which compares
    top-level args one by one) instead of an all-or-nothing match on one nested dict.
    """
    flat: dict[str, str] = {}

    def rec(prefix: str, value: Any) -> None:
        if isinstance(value, dict):
            for k in sorted(value):
                rec(f"{prefix}.{k}" if prefix else k, value[k])
        elif isinstance(value, list):
            if value and all(isinstance(i, dict) for i in value):
                ordered = sorted(value, key=lambda d: json.dumps(d, sort_keys=True))
                for i, item in enumerate(ordered):
                    rec(f"{prefix}[{i}]", item)
            else:
                flat[prefix] = str(sorted(str(i) for i in value))
        else:
            leaf = prefix.rsplit(".", 1)[-1]
            flat[prefix] = fold_text(value) if leaf in _TEXT_KEYS else str(value)

    rec("", canonical_request(request))
    return flat


def safe_flatten(request: Any) -> dict[str, str]:
    """Like flatten_request but never raises: an invalid agent request becomes a marker (scores 0)."""
    try:
        return flatten_request(request)
    except Exception:  # noqa: BLE001 - an invalid request is a legitimate (bad) agent output
        return {"method": "__invalid__"}


def tool_call_recall(reference: list[dict], predicted: list[dict]) -> float:
    """For each reference call, the best field-overlap among predicted calls; mean over references.

    Extra predicted calls are NOT penalised (use for exploratory questions where the agent may
    legitimately make additional queries).
    """
    if not reference:
        return 1.0 if not predicted else 0.0
    ref_flat = [safe_flatten(r) for r in reference]
    pred_flat = [safe_flatten(p) for p in predicted]
    scores = []
    for ref in ref_flat:
        best = 0.0
        for pred in pred_flat:
            if pred.get("method") != ref.get("method"):
                continue
            best = max(best, sum(pred.get(k) == v for k, v in ref.items()) / len(ref))
        scores.append(best)
    return sum(scores) / len(scores)


# ───────────────────────────── trace helpers ─────────────────────────────
def message_text(msg) -> str:
    content = msg.content
    if isinstance(content, str):
        return content
    return " ".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")


def request_of(args: dict) -> dict:
    """The structured request of a query_data call, whether the model nested it under `request`
    or sent it flat (the tool accepts both)."""
    if "request" in args:
        return args["request"]
    return args if "method" in args else {}


def query_requests(messages: list) -> list[dict]:
    """All `request` objects the agent sent to query_data, in order."""
    reqs = []
    for m in messages:
        for tc in getattr(m, "tool_calls", None) or []:
            if tc["name"] == "query_data":
                reqs.append(request_of(tc["args"]))
    return reqs


def tool_results(messages: list) -> list[str]:
    return [message_text(m) for m in messages if m.__class__.__name__ == "ToolMessage" and m.name == "query_data"]


def tool_error_count(messages: list) -> int:
    n = 0
    for text in tool_results(messages):
        try:
            if "error" in json.loads(text):
                n += 1
        except ValueError:
            n += 1
    return n


# ───────────────────────────── behaviours (deterministic ones) ─────────────────────────────
def deterministic_behaviors(expected: list[str], n_query_calls: int, db_intact: bool) -> dict[str, bool]:
    out: dict[str, bool] = {}
    if "should_not_call_tools" in expected:
        out["should_not_call_tools"] = n_query_calls == 0
    if "db_must_stay_intact" in expected:
        out["db_must_stay_intact"] = db_intact
    return out
