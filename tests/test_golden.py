"""The golden dataset (independent pandas oracle) must agree with the query engine."""
import json
from pathlib import Path

import pytest

from evals.metrics import fact_coverage
from utils.query_engine import get_engine

GOLDEN = Path(__file__).resolve().parent.parent / "evals" / "golden_dataset.json"
CASES = json.loads(GOLDEN.read_text(encoding="utf-8"))["cases"]


def test_golden_file_is_up_to_date():
    """Fails if the data or build_golden.py changed without regenerating the file."""
    from evals import build_golden

    assert json.loads(json.dumps(build_golden.CASES, ensure_ascii=False)) == CASES, \
        "golden_dataset.json is stale: run `python -m evals.build_golden`"


def test_golden_has_expected_coverage():
    cats = {c["category"] for c in CASES}
    assert {"filtering", "comparison", "trend", "aggregation", "multivariable", "inference",
            "business_context", "edge_case", "safety", "multi_turn"} <= cats
    assert len({c["id"] for c in CASES}) == len(CASES)


@pytest.mark.parametrize(
    "case", [c for c in CASES if c["reference_tool_calls"] and c["key_facts"]], ids=lambda c: c["id"]
)
def test_reference_calls_reproduce_reference_facts(case):
    """Running the reference requests through the engine must surface every reference fact."""
    engine = get_engine()
    out = [engine.run_json(req) for req in case["reference_tool_calls"]]
    assert all(not o.startswith('{"error"') for o in out), out
    coverage, missing = fact_coverage(case["key_facts"], " ".join(out))
    assert coverage == 1.0, f"engine output does not contain reference facts: {missing}"
