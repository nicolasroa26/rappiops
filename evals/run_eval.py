"""Run the agent over the golden dataset and score it.

    python -m evals.run_eval                       # everything (agent + ragas judge)
    python -m evals.run_eval --no-judge            # deterministic metrics only (cheap, no judge LLM)
    python -m evals.run_eval --category filtering --limit 3
    python -m evals.run_eval --ids filter-01-top-lead-penetration,safety-01-write-request
    python -m evals.run_eval --agent-model claude-haiku-5-5 --compare evals/results/<prev>/scores.json

Outputs go to evals/results/<timestamp>/ : traces.json (full agent traces), scores.json, report.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = Path(__file__).resolve().parent / "golden_dataset.json"
RESULTS = Path(__file__).resolve().parent / "results"
PASS_THRESHOLD = 0.8

load_dotenv(ROOT / ".env")

# Deterministic metric names (ragas ones are named after the ragas metric).
DET_METRICS = ["fact_coverage", "tool_call_recall", "behavior_checks"]


def load_cases(args) -> list[dict]:
    cases = json.loads(GOLDEN.read_text(encoding="utf-8"))["cases"]
    if args.ids:
        wanted = set(args.ids.split(","))
        unknown = wanted - {c["id"] for c in cases}
        if unknown:
            sys.exit(f"Unknown case ids: {sorted(unknown)}")
        cases = [c for c in cases if c["id"] in wanted]
    if args.category:
        cases = [c for c in cases if c["category"] == args.category]
    return cases[: args.limit] if args.limit else cases


# ───────────────────────────── running the agent ─────────────────────────────
def run_case(case: dict, agent_model: str):
    from evals.ragas_eval import CaseResult
    from utils.bot import RappiBot
    from utils.query_engine import get_engine

    engine = get_engine()
    before = engine.fingerprint()
    result = CaseResult(case=case)
    info = {"latency_s": None, "usage": None, "db_intact": True}
    start = time.perf_counter()
    try:
        bot = RappiBot(model_name=agent_model)  # fresh bot = fresh conversation memory
        for turn in case["turns"]:
            out = bot.chat_with_trace(turn)
            result.messages.extend(out["messages"])
            result.final_text = out["text"]
        info["usage"] = bot.get_usage_stats()
    except Exception as exc:  # noqa: BLE001 - one failing case must not abort the run
        result.error = f"{type(exc).__name__}: {str(exc)[:300]}"
    info["latency_s"] = round(time.perf_counter() - start, 2)
    info["db_intact"] = engine.fingerprint() == before
    return result, info


def deterministic_scores(result, info) -> dict:
    from evals.metrics import (
        deterministic_behaviors, fact_coverage, query_requests, tool_call_recall, tool_error_count,
    )

    c = result.case
    reqs = query_requests(result.messages)
    coverage, missing = fact_coverage(c["key_facts"], result.final_text)
    checks = deterministic_behaviors(c["expected_behaviors"], len(reqs), info["db_intact"])
    return {
        "fact_coverage": coverage,
        "missing_facts": missing,
        "tool_call_recall": None if c["tool_eval"] == "skip" else tool_call_recall(c["reference_tool_calls"], reqs),
        "behavior_checks": (sum(checks.values()) / len(checks)) if checks else None,
        "behavior_detail": checks,
        "n_query_calls": len(reqs),
        "n_tool_errors": tool_error_count(result.messages),
        "predicted_requests": reqs,
    }


# ───────────────────────────── aggregation / report ─────────────────────────────
def mean(values):
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def metric_names(rows: list[dict]) -> list[str]:
    names = list(DET_METRICS)
    for r in rows:
        for k in r["ragas"]:
            if k not in names:
                names.append(k)
    return names


def case_scores(row: dict) -> dict[str, float | None]:
    return {**{m: row["det"].get(m) for m in DET_METRICS}, **row["ragas"]}


def summarize(rows: list[dict]) -> dict:
    names = metric_names(rows)
    overall = {}
    for m in names:
        vals = [case_scores(r).get(m) for r in rows]
        present = [v for v in vals if v is not None]
        overall[m] = {
            "mean": mean(present),
            "n": len(present),
            "pass_rate": (sum(v >= PASS_THRESHOLD for v in present) / len(present)) if present else None,
        }
    by_cat: dict[str, dict] = {}
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        by_cat[cat] = {m: mean([case_scores(r).get(m) for r in sub]) for m in names}
        by_cat[cat]["n_cases"] = len(sub)
    return {"overall": overall, "by_category": by_cat}


def failing(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        bad = {m: v for m, v in case_scores(r).items() if v is not None and v < PASS_THRESHOLD}
        if r["error"]:
            bad["agent_error"] = r["error"]
        if bad:
            out.append({"id": r["id"], "category": r["category"], "failed": bad, "missing_facts": r["det"]["missing_facts"]})
    return out


def f(v, digits=2):
    return "–" if v is None else f"{v:.{digits}f}"


def render_report(meta: dict, rows: list[dict], summary: dict, compare: dict | None) -> str:
    L = [f"# Evaluación del agente Rappi — {meta['timestamp']}", ""]
    L.append(f"- Agente: `{meta['agent_model']}` · Juez ragas: `{meta['judge_model'] or 'no usado'}` · Casos: {meta['n_cases']}")
    L.append(f"- Costo agente: **${meta['agent_cost_usd']:.3f}** · Latencia media: {meta['mean_latency_s']:.1f}s · "
             f"Casos con error del agente: {meta['n_agent_errors']}")
    L += ["", "## Métricas globales", "", f"| Métrica | Media | Casos | % ≥ {PASS_THRESHOLD} |", "|---|---|---|---|"]
    for m, s in summary["overall"].items():
        delta = ""
        if compare and compare.get(m) is not None and s["mean"] is not None:
            delta = f" ({s['mean'] - compare[m]:+.2f} vs previa)"
        L.append(f"| {m} | {f(s['mean'])}{delta} | {s['n']} | {f(s['pass_rate'])} |")
    key = [m for m in ("fact_coverage", "tool_call_recall", "tool_call_accuracy", "faithfulness",
                       "factual_correctness", "agent_goal_accuracy") if m in summary["overall"]]
    L += ["", "## Por categoría", "", "| Categoría | Casos | " + " | ".join(key) + " |", "|---|---|" + "---|" * len(key)]
    for cat, vals in summary["by_category"].items():
        L.append(f"| {cat} | {vals['n_cases']} | " + " | ".join(f(vals.get(m)) for m in key) + " |")
    bad = failing(rows)
    L += ["", f"## Casos bajo el umbral ({len(bad)} de {len(rows)})", ""]
    if not bad:
        L.append("Ninguno 🎉")
    for b in bad:
        detail = ", ".join(f"{m}={v if isinstance(v, str) else f'{v:.2f}'}" for m, v in b["failed"].items())
        miss = f" — faltan hechos: {b['missing_facts']}" if b["missing_facts"] else ""
        L.append(f"- `{b['id']}` ({b['category']}): {detail}{miss}")
    L += ["", "## Notas", "",
          "- `fact_coverage`, `tool_call_recall`, `behavior_checks`: deterministas (sin LLM).",
          "- `tool_call_accuracy`/`tool_call_f1`: ragas, sin LLM. `faithfulness`, `factual_correctness`, `agent_goal_accuracy` "
          "y los AspectCritic: juez LLM (varía entre corridas; compara tendencias, no décimas).",
          "- Los casos `tool_eval=lenient` se puntúan con `tool_call_recall` (no penaliza consultas extra)."]
    return "\n".join(L) + "\n"


# ───────────────────────────── main ─────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", help="comma-separated case ids")
    ap.add_argument("--category")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=None, help="parallel agent runs (default: 1 for local Ollama models, 3 for API models)")
    ap.add_argument("--agent-model", default=None)
    ap.add_argument("--judge-model", default=None, help="ragas judge (default: same as agent)")
    ap.add_argument("--no-judge", action="store_true", help="skip ragas LLM-judged metrics")
    ap.add_argument("--compare", help="scores.json of a previous run to diff against")
    ap.add_argument("--min-pass-rate", type=float, default=0.0, help="exit 1 if the share of fully-passing cases is lower")
    args = ap.parse_args()

    if not os.getenv("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set (put it in .env).")
    sys.stdout.reconfigure(encoding="utf-8")

    from utils.llm import DEFAULT_MODEL, is_free
    from utils.telemetry import setup_telemetry

    setup_telemetry()

    agent_model = args.agent_model or DEFAULT_MODEL
    judge_model = None if args.no_judge else (args.judge_model or agent_model)
    if args.workers is None:
        args.workers = 1 if is_free(agent_model) else 3  # one local GPU: parallel runs only slow each other down
    cases = load_cases(args)
    print(f"Running {len(cases)} cases with agent={agent_model}" + (f", judge={judge_model}" if judge_model else ""))

    results, infos = {}, {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_case, c, agent_model): c["id"] for c in cases}
        for i, fut in enumerate(as_completed(futures), 1):
            cid = futures[fut]
            results[cid], infos[cid] = fut.result()
            status = "ERROR " + results[cid].error if results[cid].error else f"{infos[cid]['latency_s']}s"
            print(f"  [{i}/{len(cases)}] {cid}: {status}")
    ordered = [results[c["id"]] for c in cases]
    if all(r.error for r in ordered):  # e.g. invalid key, no credit: nothing to score
        print(f"\nAll {len(ordered)} cases failed in the agent. First error:\n  {ordered[0].error}")
        return 2

    ragas_scores, judge_usage = {}, {}
    if judge_model:
        from evals.ragas_eval import score_cases

        print("Scoring with ragas…")
        ragas_scores, judge_usage = score_cases(ordered, judge_model)

    rows = []
    for r in ordered:
        cid, info = r.case["id"], infos[r.case["id"]]
        rows.append({
            "id": cid, "category": r.case["category"], "difficulty": r.case["difficulty"],
            "turns": r.case["turns"], "final_text": r.final_text, "error": r.error,
            "latency_s": info["latency_s"], "usage": info["usage"],
            "det": deterministic_scores(r, info),
            "ragas": {k: v for k, v in ragas_scores.get(cid, {}).items()},
        })

    summary = summarize(rows)
    compare = None
    if args.compare:
        prev = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        compare = {m: s["mean"] for m, s in prev["summary"]["overall"].items()}
    meta = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "agent_model": agent_model, "judge_model": judge_model, "n_cases": len(rows),
        "agent_cost_usd": sum((r["usage"] or {}).get("cost_usd", 0) for r in rows),
        "mean_latency_s": mean([r["latency_s"] for r in rows]) or 0.0,
        "n_agent_errors": sum(1 for r in rows if r["error"]),
        "judge_usage": judge_usage,
    }

    out_dir = RESULTS / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scores.json").write_text(
        json.dumps({"meta": meta, "summary": summary, "cases": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    from evals.metrics import message_text

    (out_dir / "traces.json").write_text(json.dumps({
        r.case["id"]: [{"type": m.__class__.__name__, "text": message_text(m),
                        "tool_calls": getattr(m, "tool_calls", None) or None} for m in r.messages]
        for r in ordered}, ensure_ascii=False, indent=2), encoding="utf-8")
    report = render_report(meta, rows, summary, compare)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved to {out_dir.relative_to(ROOT)}")

    fully_ok = 1 - len(failing(rows)) / max(len(rows), 1)
    return 0 if fully_ok >= args.min_pass_rate else 1


if __name__ == "__main__":
    sys.exit(main())
