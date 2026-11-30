"""OpenTelemetry setup + tiny helpers. Tracing is always safe to call: with no exporter configured
the API returns no-op spans, so importing this module never changes behaviour.

Exporters (set in .env):
    OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318   -> send to Jaeger / Phoenix / Grafana Tempo / Langfuse...
    OTEL_CONSOLE=1                                      -> print spans to stdout
    (default)                                           -> append spans as JSON lines to traces/spans.jsonl

Span attributes follow the OpenTelemetry GenAI semantic conventions (gen_ai.*) where one exists.
Message *content* is NOT recorded by default (it can contain business data): set OTEL_CAPTURE_CONTENT=1 to
include the user question and the tool request/response previews.
"""
from __future__ import annotations

import json
import os
import threading
from contextlib import contextmanager
from pathlib import Path

from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Status, StatusCode

SERVICE_NAME = "rappi-analytics-bot"
TRACES_FILE = Path(__file__).parent.parent / "traces" / "spans.jsonl"
CAPTURE_CONTENT = os.getenv("OTEL_CAPTURE_CONTENT", "0") == "1"

_setup_lock = threading.Lock()
_configured = False


class JsonlSpanExporter(SpanExporter):
    """Zero-dependency local backend: one JSON object per span, easy to grep or load with pandas."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def export(self, spans) -> SpanExportResult:
        lines = []
        for s in spans:
            ctx = s.get_span_context()
            lines.append(json.dumps({
                "trace_id": f"{ctx.trace_id:032x}",
                "span_id": f"{ctx.span_id:016x}",
                "parent_id": f"{s.parent.span_id:016x}" if s.parent else None,
                "name": s.name,
                "start_ns": s.start_time,
                "duration_ms": round((s.end_time - s.start_time) / 1e6, 2),
                "status": s.status.status_code.name,
                "attributes": dict(s.attributes or {}),
            }, ensure_ascii=False, default=str))
        with self._lock, self._path.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        return SpanExportResult.SUCCESS


def setup_telemetry() -> None:
    """Idempotent. Call once at startup (app.py, eval runner)."""
    global _configured
    with _setup_lock:
        if _configured:
            return
        provider = TracerProvider(resource=Resource.create({"service.name": SERVICE_NAME}))

        endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
        if endpoint:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        elif os.getenv("OTEL_TRACES_FILE", "1") == "1":
            provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(TRACES_FILE)))
        if os.getenv("OTEL_CONSOLE") == "1":
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

        trace.set_tracer_provider(provider)
        metrics.set_meter_provider(MeterProvider(resource=Resource.create({"service.name": SERVICE_NAME})))
        _configured = True


def tracer():
    return trace.get_tracer(SERVICE_NAME)


_meter = None
_instruments: dict = {}


def _instrument(name: str):
    global _meter
    if _meter is None:
        _meter = metrics.get_meter(SERVICE_NAME)
    if not _instruments:
        _instruments["tokens"] = _meter.create_counter("gen_ai.client.token.usage", unit="{token}")
        _instruments["llm_ms"] = _meter.create_histogram("gen_ai.client.operation.duration", unit="ms")
        _instruments["tool_ms"] = _meter.create_histogram("rappi.tool.duration", unit="ms")
        _instruments["errors"] = _meter.create_counter("rappi.tool.errors")
    return _instruments[name]


def record_llm(model: str, input_tokens: int, output_tokens: int, duration_ms: float) -> None:
    attrs = {"gen_ai.request.model": model}
    _instrument("tokens").add(input_tokens, {**attrs, "gen_ai.token.type": "input"})
    _instrument("tokens").add(output_tokens, {**attrs, "gen_ai.token.type": "output"})
    _instrument("llm_ms").record(duration_ms, attrs)


def record_tool(name: str, duration_ms: float, ok: bool) -> None:
    _instrument("tool_ms").record(duration_ms, {"tool": name})
    if not ok:
        _instrument("errors").add(1, {"tool": name})


def preview(value, limit: int = 500) -> str | None:
    """Truncated text for span attributes; None unless content capture is enabled."""
    if not CAPTURE_CONTENT:
        return None
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text[:limit]


@contextmanager
def span(name: str, **attributes):
    """Span that records exceptions and sets ERROR status. None-valued attributes are dropped."""
    with tracer().start_as_current_span(name) as sp:
        for k, v in attributes.items():
            if v is not None:
                sp.set_attribute(k, v)
        try:
            yield sp
        except Exception as exc:
            sp.record_exception(exc)
            sp.set_status(Status(StatusCode.ERROR, str(exc)))
            raise
