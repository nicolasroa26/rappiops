"""Telemetry must never change behaviour and must not leak content by default. No network, no LLM."""
import json

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from utils import telemetry
from utils.telemetry import JsonlSpanExporter, preview, span


def test_spans_nest_record_errors_and_drop_none(tmp_path):
    out = tmp_path / "spans.jsonl"
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(out)))
    tracer = provider.get_tracer("t")

    # use the real helper against a private provider
    original = telemetry.tracer
    telemetry.tracer = lambda: tracer
    try:
        try:
            with span("parent", a=1, secret=None):
                with span("child"):
                    raise ValueError("boom")
        except ValueError:
            pass
    finally:
        telemetry.tracer = original

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    child, parent = rows  # child ends first
    assert child["parent_id"] == parent["span_id"] and child["trace_id"] == parent["trace_id"]
    assert child["status"] == "ERROR" and parent["status"] == "ERROR"
    assert parent["attributes"] == {"a": 1}  # None attribute dropped


def test_content_is_not_captured_by_default():
    assert telemetry.CAPTURE_CONTENT is False
    assert preview("¿ventas de la zona X?") is None
