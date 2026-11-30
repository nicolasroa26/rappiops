"""Summarise the local span file:  python -m utils.trace_report [path]

Answers the production questions the evals cannot: how slow is it, how many tokens, which tool fails."""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from utils.telemetry import TRACES_FILE


def _pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))] if s else 0.0


def summarise(path: Path = TRACES_FILE) -> str:
    spans = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_name = defaultdict(list)
    for s in spans:
        by_name[s["name"]].append(s)

    out = [f"{len(spans)} spans · {len({s['trace_id'] for s in spans})} traces\n",
           f"{'span':<22}{'n':>5}{'p50 ms':>10}{'p95 ms':>10}{'errors':>8}"]
    for name, ss in sorted(by_name.items()):
        d = [s["duration_ms"] for s in ss]
        errs = sum(bool(s["status"] == "ERROR" or s["attributes"].get("tool.error")) for s in ss)
        out.append(f"{name:<22}{len(ss):>5}{statistics.median(d):>10.0f}{_pct(d, .95):>10.0f}{errs:>8}")

    llm = by_name.get("llm.call", [])
    turns = by_name.get("agent.turn", [])
    if llm:
        tin = sum(s["attributes"].get("gen_ai.usage.input_tokens", 0) for s in llm)
        tout = sum(s["attributes"].get("gen_ai.usage.output_tokens", 0) for s in llm)
        out.append(f"\ntokens: {tin:,} in / {tout:,} out · {len(llm) / max(len(turns), 1):.1f} LLM calls per turn")
    q = by_name.get("tool.query_data", [])
    if q:
        bad = sum(bool(s["attributes"].get("tool.error")) for s in q)
        out.append(f"query_data: {bad}/{len(q)} rejected by validation ({bad / len(q):.0%}) "
                   "- high values mean the model struggles with the tool schema")
    return "\n".join(out)


if __name__ == "__main__":
    print(summarise(Path(sys.argv[1]) if len(sys.argv) > 1 else TRACES_FILE))
