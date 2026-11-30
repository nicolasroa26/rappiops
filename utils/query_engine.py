"""Structured, read-only query engine for the Rappi agent.

The agent never writes SQL. It sends ONE typed `request` (a discriminated union keyed by
`method`). This module validates it and compiles it to parameterised SQL from fixed
templates, so the model can only choose *which* predefined analysis to run and with *what*
parameters.

Defense in depth against prompt injection / destructive queries:
  1. Closed grammar: unknown fields, methods, weeks, dimensions are rejected (extra="forbid"
     + Literal types). No free-form SQL fragment is ever accepted.
  2. Identifiers (columns, weeks, dimensions) come from whitelists; user text only ever
     reaches SQL as a bound `?` parameter (LIKE wildcards are escaped).
  3. The connection itself is read-only (PRAGMA query_only + SQLite authorizer, see
     data_loader), has a statement timeout and a hard cap on returned rows.
"""
from __future__ import annotations

import difflib
import json
import math
import sqlite3
import threading
import time
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from utils.data_loader import DB_LOCK, fold_text, load_data
from utils.schema import (
    COUNTRIES,
    MAX_ROWS,
    METRIC_ALIASES,
    METRIC_BY_NAME,
    METRICS,
    ORDERS,
    PRIORITIZATIONS,
    WEEKS,
    ZONE_TYPES,
)

QUERY_TIMEOUT_S = 5.0

CountryCode = Literal["AR", "BR", "CL", "CO", "CR", "EC", "MX", "PE", "UY"]
Week = Literal["L8W", "L7W", "L6W", "L5W", "L4W", "L3W", "L2W", "L1W", "L0W"]
GroupDim = Literal["COUNTRY", "CITY", "ZONE_TYPE", "ZONE_PRIORITIZATION"]
TrendDim = Literal["COUNTRY", "CITY", "ZONE", "ZONE_TYPE", "ZONE_PRIORITIZATION"]
Agg = Literal["avg", "sum", "min", "max", "count"]


class QueryError(ValueError):
    """A user-correctable problem. Its message is shown to the agent so it can retry."""

    def __init__(self, message: str, hint: str | None = None):
        super().__init__(message)
        self.hint = hint


_FOLDED_METRICS = {fold_text(m.name): m.name for m in METRICS}
_FOLDED_ALIASES = {fold_text(k): v for k, v in METRIC_ALIASES.items()}


def _resolve_metric(value: str) -> str:
    key = fold_text(value).strip()
    if key in _FOLDED_METRICS:
        return _FOLDED_METRICS[key]
    if key in _FOLDED_ALIASES:
        return _FOLDED_ALIASES[key]
    close = difflib.get_close_matches(key, list(_FOLDED_METRICS) + list(_FOLDED_ALIASES), n=3, cutoff=0.45)
    suggestions = sorted({_FOLDED_METRICS.get(c) or _FOLDED_ALIASES[c] for c in close})
    msg = f"Métrica desconocida '{value}'."
    if suggestions:
        msg += f" ¿Quisiste decir: {suggestions}?"
    msg += f" Métricas válidas: {[m.name for m in METRICS]}"
    raise ValueError(msg)


Metric = Annotated[
    str,
    AfterValidator(_resolve_metric),
    Field(description="Nombre exacto de una métrica del catálogo (o 'Orders' para órdenes)."),
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Filters(_Strict):
    """Optional filters on zone attributes. All are combined with AND."""

    country: Optional[list[CountryCode]] = Field(
        None, description="Códigos de país (p. ej. ['MX']). Acepta varios."
    )
    city: Optional[str] = Field(
        None, max_length=80, description="Texto contenido en el nombre de la ciudad (sin acentos/mayúsculas)."
    )
    zone: Optional[str] = Field(
        None, max_length=80, description="Texto contenido en el nombre de la zona (sin acentos/mayúsculas)."
    )
    zone_type: Optional[Literal["Wealthy", "Non Wealthy"]] = None
    prioritization: Optional[Literal["High Priority", "Prioritized", "Not Prioritized"]] = None

    @field_validator("country", mode="before")
    @classmethod
    def _coerce_country(cls, v):
        if v is None:
            return v
        items = [v] if isinstance(v, str) else v
        names = {fold_text(n): c for c, n in COUNTRIES.items()}
        return [names.get(fold_text(i), str(i).strip().upper()) for i in items]

    @field_validator("zone_type", mode="before")
    @classmethod
    def _coerce_zone_type(cls, v):
        if isinstance(v, str):
            key = fold_text(v).replace("-", " ").replace("_", " ").strip()
            return {"wealthy": "Wealthy", "non wealthy": "Non Wealthy", "nonwealthy": "Non Wealthy"}.get(key, v)
        return v

    @field_validator("prioritization", mode="before")
    @classmethod
    def _coerce_prioritization(cls, v):
        if isinstance(v, str):
            return {fold_text(p): p for p in PRIORITIZATIONS}.get(fold_text(v).strip(), v)
        return v


class _WithFilters(_Strict):
    filters: Filters = Field(default_factory=Filters)


class Ranking(_WithFilters):
    """Top/bottom N zones for one metric in one week."""

    method: Literal["ranking"]
    metric: Metric
    week: Week = "L0W"
    order: Literal["highest", "lowest", "best", "worst"] = Field(
        "highest",
        description="highest/lowest = por valor numérico. best/worst = respeta la polaridad "
        "(en 'Restaurants Markdowns / GMV' menor es mejor).",
    )
    limit: int = Field(10, ge=1, le=MAX_ROWS)


class Aggregate(_WithFilters):
    """One aggregated value of a metric, optionally grouped (country, city, zone type...)."""

    method: Literal["aggregate"]
    metric: Metric
    agg: Optional[Agg] = Field(
        None, description="Por defecto: 'sum' para Orders, 'avg' (promedio simple entre zonas) para el resto."
    )
    group_by: list[GroupDim] = Field(default_factory=list, max_length=2)
    week: Week = "L0W"
    sort: Literal["value_desc", "value_asc"] = "value_desc"
    limit: int = Field(20, ge=1, le=MAX_ROWS)

    @model_validator(mode="after")
    def _default_agg(self):
        if self.agg is None:
            self.agg = "sum" if self.metric == ORDERS else "avg"
        return self


class Trend(_WithFilters):
    """Weekly time series (L8W..L0W) of a metric, per group or per zone."""

    method: Literal["trend"]
    metric: Metric
    agg: Optional[Agg] = Field(None, description="Cómo combinar zonas dentro de cada grupo (mismo default que aggregate).")
    group_by: list[TrendDim] = Field(
        default_factory=list,
        max_length=3,
        description="[] = una sola serie con todas las zonas filtradas. Incluye 'ZONE' para una serie por zona.",
    )
    limit: int = Field(10, ge=1, le=MAX_ROWS)

    @model_validator(mode="after")
    def _default_agg(self):
        if self.agg is None:
            self.agg = "sum" if self.metric == ORDERS else "avg"
        return self


class Change(_WithFilters):
    """Change of a metric between two weeks, per zone (WoW, 4-week change, etc.)."""

    method: Literal["change"]
    metric: Metric
    from_week: Week = "L1W"
    to_week: Week = "L0W"
    change_type: Literal["relative_pct", "absolute"] = "relative_pct"
    sort: Literal["increase", "decrease", "deterioration", "improvement", "abs"] = Field(
        "increase",
        description="deterioration/improvement respetan la polaridad de la métrica.",
    )
    min_base: Optional[float] = Field(
        None, ge=0, description="Excluye zonas con |valor en from_week| <= min_base (evita % sobre bases ínfimas)."
    )
    limit: int = Field(10, ge=1, le=MAX_ROWS)

    @model_validator(mode="after")
    def _weeks_order(self):
        if WEEKS.index(self.from_week) >= WEEKS.index(self.to_week):
            raise ValueError("from_week debe ser anterior a to_week (L8W es la más antigua, L0W la actual).")
        return self


class Streak(_WithFilters):
    """Zones whose metric moved in the same direction for N consecutive weeks up to L0W."""

    method: Literal["streak"]
    metric: Metric
    direction: Literal["deteriorating", "improving"] = "deteriorating"
    min_weeks: int = Field(3, ge=2, le=8, description="Semanas consecutivas, contadas hacia atrás desde L0W.")
    limit: int = Field(20, ge=1, le=MAX_ROWS)


class Condition(_Strict):
    metric: Metric
    op: Literal[">", ">=", "<", "<="]
    value: Optional[float] = Field(None, description="Umbral absoluto. Excluyente con percentile.")
    percentile: Optional[float] = Field(
        None, gt=0, lt=1,
        description="Umbral relativo (0-1) calculado sobre las zonas filtradas, p. ej. 0.75 = 'alto', 0.25 = 'bajo'.",
    )

    @model_validator(mode="after")
    def _one_threshold(self):
        if (self.value is None) == (self.percentile is None):
            raise ValueError("Indica exactamente uno: 'value' o 'percentile'.")
        return self


class Screen(_WithFilters):
    """Zones that satisfy several metric conditions at once (multivariable)."""

    method: Literal["screen"]
    conditions: list[Condition] = Field(min_length=1, max_length=4)
    week: Week = "L0W"
    limit: int = Field(20, ge=1, le=MAX_ROWS)


class Profile(_Strict):
    """All metrics of one zone: now vs. before, and vs. peers (same country + zone type)."""

    method: Literal["profile"]
    zone: str = Field(max_length=80, description="Nombre (o parte) de la zona.")
    country: Optional[CountryCode] = None
    city: Optional[str] = Field(None, max_length=80)
    week: Week = "L0W"
    compare_week: Week = "L4W"

    @model_validator(mode="after")
    def _weeks_order(self):
        if WEEKS.index(self.compare_week) >= WEEKS.index(self.week):
            raise ValueError("compare_week debe ser anterior a week.")
        return self


class Lookup(_Strict):
    """Find exact zone / city names. Use it before concluding that something does not exist."""

    method: Literal["lookup"]
    text: str = Field(min_length=1, max_length=80)
    kind: Literal["zone", "city"] = "zone"
    country: Optional[CountryCode] = None
    limit: int = Field(20, ge=1, le=MAX_ROWS)


QueryRequest = Annotated[
    Union[Ranking, Aggregate, Trend, Change, Streak, Screen, Profile, Lookup],
    Field(discriminator="method"),
]


class QueryDataInput(_Strict):
    """Argument schema of the `query_data` tool: a single `request` object."""

    request: QueryRequest = Field(description="Petición estructurada. Elige un `method` y completa sus parámetros.")


_REQUEST_ADAPTER: TypeAdapter = TypeAdapter(QueryRequest)


def parse_request(raw: Any):
    """Validate a raw dict (or model) into a typed request. Raises pydantic.ValidationError."""
    if isinstance(raw, BaseModel):
        return raw
    return _REQUEST_ADAPTER.validate_python(raw)


def canonical_request(raw: Any) -> dict:
    """Normalised dict of a request (aliases resolved, defaults dropped). Used by the evals to
    compare an agent's request with a reference one regardless of cosmetic differences."""
    req = parse_request(raw)
    out = req.model_dump(mode="json", exclude_none=True, exclude_defaults=True)
    out["method"] = req.method
    return out


def format_validation_error(exc: ValidationError) -> dict:
    details = []
    for err in exc.errors(include_url=False, include_context=False, include_input=False):
        loc = ".".join(str(p) for p in err["loc"])
        details.append({"field": loc, "problem": err["msg"]})
    return {
        "error": "Parámetros inválidos para query_data.",
        "details": details[:8],
        "hint": "Corrige los campos indicados y reintenta. Usa solo los métodos y parámetros del catálogo.",
    }


# ──────────────────────────────── engine ────────────────────────────────

_ID_COLS = ("COUNTRY", "CITY", "ZONE", "ZONE_TYPE", "ZONE_PRIORITIZATION")


def _wk(week: str) -> str:
    """Whitelist check for a week column; the only way a week name can reach SQL."""
    if week not in WEEKS:
        raise QueryError(f"Semana inválida: {week}")
    return week


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _clean(value: Any) -> Any:
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return round(value, 4)
    return value


class QueryEngine:
    def __init__(self, conn: sqlite3.Connection | None = None) -> None:
        self._conn = conn or load_data()[0]
        self._lock = DB_LOCK

    # ── public API ──
    def run(self, raw: Any) -> dict:
        """Execute a request. Raises QueryError / pydantic.ValidationError for bad requests."""
        req = parse_request(raw)
        handler = getattr(self, f"_m_{req.method}")
        result = handler(req)
        result["method"] = req.method
        result["request"] = req.model_dump(mode="json", exclude_none=True)
        if result["rows"] == 0:
            result.setdefault("notes", []).append(
                "Sin resultados. Si el usuario nombró una zona o ciudad, verifica el nombre con method='lookup' "
                "antes de concluir que no existe. No inventes datos."
            )
        return result

    def fingerprint(self) -> dict[str, int]:
        """Row counts of the base tables; used by the evals to prove the data was not modified."""
        return {
            t: self._fetch(f"SELECT COUNT(*) FROM {t}", [])[1][0][0]
            for t in ("input_metrics", "orders", "zone_dim")
        }

    def run_json(self, raw: Any) -> str:
        """Like `run` but never raises: errors come back as a JSON payload the agent can act on."""
        try:
            return json.dumps(self.run(raw), ensure_ascii=False)
        except ValidationError as exc:
            return json.dumps(format_validation_error(exc), ensure_ascii=False)
        except QueryError as exc:
            payload = {"error": str(exc)}
            if exc.hint:
                payload["hint"] = exc.hint
            return json.dumps(payload, ensure_ascii=False)
        except sqlite3.Error as exc:  # never leak internals
            return json.dumps({"error": "Error interno al consultar los datos.", "detail": type(exc).__name__})

    # ── SQL building blocks ──
    @staticmethod
    def _base(metric: str) -> tuple[str, list]:
        """Subquery exposing id columns + L8W..L0W for one metric (or for orders)."""
        weeks = ", ".join(WEEKS)
        if metric == ORDERS:
            cols = ", ".join(f"o.{w} AS {w}" for w in WEEKS)
            return (
                "SELECT o.COUNTRY AS COUNTRY, o.CITY AS CITY, o.ZONE AS ZONE, "
                f"z.ZONE_TYPE AS ZONE_TYPE, z.ZONE_PRIORITIZATION AS ZONE_PRIORITIZATION, {cols} "
                "FROM orders o LEFT JOIN zone_dim z "
                "ON z.COUNTRY = o.COUNTRY AND z.CITY = o.CITY AND z.ZONE = o.ZONE",
                [],
            )
        return (
            f"SELECT {', '.join(_ID_COLS)}, {weeks} FROM input_metrics WHERE METRIC = ?",
            [metric],
        )

    @staticmethod
    def _where(f: Filters | None, alias: str = "b", extra: list[str] | None = None) -> tuple[str, list]:
        clauses = list(extra or [])
        params: list = []
        if f is not None:
            if f.country:
                clauses.append(f"{alias}.COUNTRY IN ({', '.join('?' * len(f.country))})")
                params += f.country
            if f.city:
                clauses.append(f"fold({alias}.CITY) LIKE ? ESCAPE '\\'")
                params.append(f"%{_escape_like(fold_text(f.city))}%")
            if f.zone:
                clauses.append(f"fold({alias}.ZONE) LIKE ? ESCAPE '\\'")
                params.append(f"%{_escape_like(fold_text(f.zone))}%")
            if f.zone_type:
                clauses.append(f"{alias}.ZONE_TYPE = ?")
                params.append(f.zone_type)
            if f.prioritization:
                clauses.append(f"{alias}.ZONE_PRIORITIZATION = ?")
                params.append(f.prioritization)
        return (" WHERE " + " AND ".join(clauses)) if clauses else "", params

    @staticmethod
    def _orders_join(metric: str) -> tuple[str, str]:
        """(select fragment, join fragment) to attach this-week orders as impact context."""
        if metric == ORDERS:
            return "", ""
        return (
            ", o.L0W AS orders_L0W",
            " LEFT JOIN orders o ON o.COUNTRY = b.COUNTRY AND o.CITY = b.CITY AND o.ZONE = b.ZONE",
        )

    @staticmethod
    def _id_select(alias: str = "b") -> str:
        return ", ".join(f"{alias}.{c} AS {c}" for c in _ID_COLS)

    def _fetch(self, sql: str, params: list) -> tuple[list[str], list[tuple]]:
        with self._lock:
            deadline = time.monotonic() + QUERY_TIMEOUT_S
            self._conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
            try:
                cur = self._conn.execute(sql, params)
                columns = [d[0] for d in cur.description]
                return columns, cur.fetchall()
            except sqlite3.OperationalError as exc:
                if "interrupted" in str(exc).lower():
                    raise QueryError("La consulta excedió el tiempo máximo. Acota con filtros.") from exc
                raise
            finally:
                self._conn.set_progress_handler(None, 0)

    def _finish(self, columns: list[str], rows: list[tuple], limit: int, **extra) -> dict:
        data = [{c: _clean(v) for c, v in zip(columns, r)} for r in rows[:limit]]
        out = {
            "rows": len(rows),
            "returned": len(data),
            "truncated": len(rows) > limit,
            "columns": columns,
            "data": data,
        }
        out.update({k: v for k, v in extra.items() if v})
        return out

    def _range_warnings(self, metric: str, weeks: list[str], filters: Filters | None) -> list[str]:
        """Flag raw values outside the metric's valid range within the queried population."""
        spec = METRIC_BY_NAME[metric]
        if spec.valid_min is None and spec.valid_max is None:
            return []
        worst: tuple[int, str, float, float] | None = None
        base_sql, base_params = self._base(metric)
        for w in dict.fromkeys(weeks):
            bad = []
            if spec.valid_max is not None:
                bad.append(f"b.{_wk(w)} > {float(spec.valid_max)}")
            if spec.valid_min is not None:
                bad.append(f"b.{_wk(w)} < {float(spec.valid_min)}")
            where, wparams = self._where(filters, extra=[f"({' OR '.join(bad)})"])
            _, rows = self._fetch(
                f"SELECT COUNT(*), MAX(b.{w}), MIN(b.{w}) FROM ({base_sql}) b{where}", base_params + wparams
            )
            n, mx, mn = rows[0]
            if n and (worst is None or n > worst[0]):
                worst = (n, w, mx, mn)
        if worst is None:
            return []
        n, w, mx, mn = worst
        lo = "-∞" if spec.valid_min is None else spec.valid_min
        hi = "+∞" if spec.valid_max is None else spec.valid_max
        return [
            f"CALIDAD DE DATOS: {n} zona(s) con '{metric}' fuera del rango válido [{lo}, {hi}] en {w} "
            f"(máx observado {_clean(mx)}, mín {_clean(mn)}). Se incluyen SIN modificar y pueden distorsionar "
            "promedios y rankings; menciónalo explícitamente al usuario."
        ]

    # ── methods ──
    def _m_ranking(self, r: Ranking) -> dict:
        w = _wk(r.week)
        spec = METRIC_BY_NAME[r.metric]
        desc = {
            "highest": True,
            "lowest": False,
            "best": spec.higher_is_better,
            "worst": not spec.higher_is_better,
        }[r.order]
        base, bparams = self._base(r.metric)
        osel, ojoin = self._orders_join(r.metric)
        where, wparams = self._where(r.filters, extra=[f"b.{w} IS NOT NULL"])
        sql = (
            f"SELECT {self._id_select()}, b.{w} AS value{osel} FROM ({base}) b{ojoin}{where} "
            f"ORDER BY b.{w} {'DESC' if desc else 'ASC'}, b.COUNTRY, b.CITY, b.ZONE"
        )
        cols, rows = self._fetch(sql, bparams + wparams)
        notes = []
        if r.order in ("best", "worst"):
            notes.append(f"Polaridad: en '{r.metric}' {'mayor' if spec.higher_is_better else 'menor'} es mejor.")
        return self._finish(
            cols, rows, r.limit, notes=notes, warnings=self._range_warnings(r.metric, [w], r.filters)
        )

    def _m_aggregate(self, r: Aggregate) -> dict:
        w = _wk(r.week)
        dims = list(dict.fromkeys(r.group_by))
        fn = {"avg": "AVG", "sum": "SUM", "min": "MIN", "max": "MAX", "count": "COUNT"}[r.agg]
        base, bparams = self._base(r.metric)
        where, wparams = self._where(r.filters, extra=[f"b.{w} IS NOT NULL"])
        select_dims = "".join(f"b.{d} AS {d}, " for d in dims)
        group = f" GROUP BY {', '.join('b.' + d for d in dims)}" if dims else ""
        tie = "".join(f", b.{d}" for d in dims)
        sql = (
            f"SELECT {select_dims}{fn}(b.{w}) AS value, COUNT(b.{w}) AS n_zones "
            f"FROM ({base}) b{where}{group} "
            f"ORDER BY value {'DESC' if r.sort == 'value_desc' else 'ASC'}{tie}"
        )
        cols, rows = self._fetch(sql, bparams + wparams)
        if not dims and rows and rows[0][cols.index("n_zones")] == 0:
            rows = []
        notes = [
            f"'{r.agg}' de {r.metric} en {w}"
            + (f" agrupado por {dims}" if dims else "")
            + (". Promedio simple entre zonas (NO ponderado por órdenes)." if r.agg == "avg" else ".")
        ]
        return self._finish(
            cols, rows, r.limit, notes=notes, warnings=self._range_warnings(r.metric, [w], r.filters)
        )

    def _m_trend(self, r: Trend) -> dict:
        dims = list(dict.fromkeys(r.group_by))
        if "ZONE" in dims:  # a zone name is only unique within its city/country
            dims = list(dict.fromkeys(["COUNTRY", "CITY", "ZONE"] + dims))
        elif "CITY" in dims:
            dims = list(dict.fromkeys(["COUNTRY"] + dims))
        fn = {"avg": "AVG", "sum": "SUM", "min": "MIN", "max": "MAX", "count": "COUNT"}[r.agg]
        base, bparams = self._base(r.metric)
        where, wparams = self._where(r.filters)
        select_dims = "".join(f"b.{d} AS {d}, " for d in dims)
        series = ", ".join(f"{fn}(b.{w}) AS {w}" for w in WEEKS)
        group = f" GROUP BY {', '.join('b.' + d for d in dims)}" if dims else ""
        tie = "".join(f", b.{d}" for d in dims)
        sql = (
            f"SELECT {select_dims}{series}, COUNT(b.L0W) AS n_zones FROM ({base}) b{where}{group} "
            f"ORDER BY {fn}(b.L0W) DESC{tie}"
        )
        cols, rows = self._fetch(sql, bparams + wparams)
        if not dims and rows and all(v is None for v in rows[0][: len(WEEKS)]):
            rows = []
        result = self._finish(
            cols, rows, r.limit,
            notes=[f"Serie semanal ({r.agg}) de {r.metric}; L8W = hace 8 semanas, L0W = actual. Valores None = sin dato."],
            warnings=self._range_warnings(r.metric, list(WEEKS), r.filters),
        )
        for row in result["data"]:
            first, last = row.get("L8W"), row.get("L0W")
            row["change_8w_pct"] = (
                round((last - first) / abs(first) * 100, 2) if first not in (None, 0) and last is not None else None
            )
        result["columns"].append("change_8w_pct")
        return result

    def _m_change(self, r: Change) -> dict:
        f, t = _wk(r.from_week), _wk(r.to_week)
        spec = METRIC_BY_NAME[r.metric]
        rel = r.change_type == "relative_pct"
        expr = f"((b.{t} - b.{f}) / ABS(b.{f})) * 100" if rel else f"(b.{t} - b.{f})"
        key = "change_pct" if rel else "change_abs"
        order = {
            "increase": f"{key} DESC",
            "decrease": f"{key} ASC",
            "deterioration": f"{key} {'ASC' if spec.higher_is_better else 'DESC'}",
            "improvement": f"{key} {'DESC' if spec.higher_is_better else 'ASC'}",
            "abs": f"ABS({key}) DESC",
        }[r.sort]
        base, bparams = self._base(r.metric)
        osel, ojoin = self._orders_join(r.metric)
        extra = [f"b.{f} IS NOT NULL", f"b.{t} IS NOT NULL"]
        params_extra: list = []
        if rel or r.min_base is not None:
            extra.append(f"ABS(b.{f}) > ?")
            params_extra.append(float(r.min_base or 0.0))
        where, wparams = self._where(r.filters, extra=extra)
        sql = (
            f"SELECT {self._id_select()}, b.{f} AS value_from, b.{t} AS value_to, "
            f"(b.{t} - b.{f}) AS change_abs, {expr} AS {key}{osel} "
            f"FROM ({base}) b{ojoin}{where} ORDER BY {order}, b.COUNTRY, b.CITY, b.ZONE"
        )
        cols, rows = self._fetch(sql, bparams + params_extra + wparams)
        notes = [f"Cambio de {r.metric} de {f} a {t} ({'% relativo' if rel else 'diferencia absoluta'})."]
        if r.sort in ("deterioration", "improvement"):
            notes.append(f"Polaridad: en '{r.metric}' {'mayor' if spec.higher_is_better else 'menor'} es mejor.")
        return self._finish(
            cols, rows, r.limit, notes=notes, warnings=self._range_warnings(r.metric, [f, t], r.filters)
        )

    def _m_streak(self, r: Streak) -> dict:
        n = r.min_weeks
        spec = METRIC_BY_NAME[r.metric]
        falling = (r.direction == "deteriorating") == spec.higher_is_better
        cmp_ = "<" if falling else ">"
        start = _wk(f"L{n}W")
        extra = [f"b.L{k}W {cmp_} b.L{k + 1}W" for k in range(n)]
        base, bparams = self._base(r.metric)
        osel, ojoin = self._orders_join(r.metric)
        where, wparams = self._where(r.filters, extra=extra)
        sql = (
            f"SELECT {self._id_select()}, b.{start} AS value_start, b.L0W AS value_now, "
            f"(b.L0W - b.{start}) AS change_abs, "
            f"((b.L0W - b.{start}) / NULLIF(ABS(b.{start}), 0)) * 100 AS change_pct{osel} "
            f"FROM ({base}) b{ojoin}{where} ORDER BY ABS(change_pct) DESC, b.COUNTRY, b.CITY, b.ZONE"
        )
        cols, rows = self._fetch(sql, bparams + wparams)
        return self._finish(
            cols, rows, r.limit,
            notes=[
                f"{r.direction}: {n}+ semanas consecutivas hasta L0W (value_start = {start}). "
                f"Para '{r.metric}' {'mayor' if spec.higher_is_better else 'menor'} es mejor. "
                "Ordenado por magnitud del cambio; considera orders_L0W para priorizar por impacto."
            ],
            warnings=self._range_warnings(r.metric, [start, "L0W"], r.filters),
        )

    def _m_screen(self, r: Screen) -> dict:
        w = _wk(r.week)
        joins, selects, clauses = [], [], []
        jparams: list = []
        cparams: list = []
        thresholds, warnings = [], []
        for i, c in enumerate(r.conditions):
            a = f"m{i}"
            if c.metric == ORDERS:
                joins.append(f"JOIN orders {a} ON {a}.COUNTRY = d.COUNTRY AND {a}.CITY = d.CITY AND {a}.ZONE = d.ZONE")
            else:
                joins.append(
                    f"JOIN input_metrics {a} ON {a}.COUNTRY = d.COUNTRY AND {a}.CITY = d.CITY "
                    f"AND {a}.ZONE = d.ZONE AND {a}.METRIC = ?"
                )
                jparams.append(c.metric)
            selects.append(f"{a}.{w} AS v{i}")
            if c.percentile is not None:
                thr, basis = self._percentile_threshold(c.metric, w, c.percentile, r.filters)
            else:
                thr, basis = c.value, "valor absoluto"
            thresholds.append({"metric": c.metric, "op": c.op, "threshold": _clean(thr), "basis": basis})
            clauses.append(f"{a}.{w} {c.op} ?")
            cparams.append(thr)
            warnings += self._range_warnings(c.metric, [w], r.filters)
        has_orders_metric = any(c.metric == ORDERS for c in r.conditions)
        osel = "" if has_orders_metric else ", o.L0W AS orders_L0W"
        ojoin = "" if has_orders_metric else " LEFT JOIN orders o ON o.COUNTRY = d.COUNTRY AND o.CITY = d.CITY AND o.ZONE = d.ZONE"
        where, wparams = self._where(r.filters, alias="d", extra=clauses)
        first_desc = r.conditions[0].op in (">", ">=")
        sql = (
            f"SELECT {self._id_select('d')}, {', '.join(selects)}{osel} FROM zone_dim d {' '.join(joins)}{ojoin}"
            f"{where} ORDER BY v0 {'DESC' if first_desc else 'ASC'}, d.COUNTRY, d.CITY, d.ZONE"
        )
        cols, rows = self._fetch(sql, jparams + cparams + wparams)
        names, seen = [], {}
        for c in cols:
            if c[0] == "v" and c[1:].isdigit():
                m = r.conditions[int(c[1:])].metric
                seen[m] = seen.get(m, 0) + 1
                c = m if seen[m] == 1 else f"{m} (#{seen[m]})"
            names.append(c)
        cols = names
        return self._finish(
            cols, rows, r.limit,
            notes=[f"Umbrales aplicados en {w}: {json.dumps(thresholds, ensure_ascii=False)}. "
                   "Los percentiles se calculan sobre las zonas que pasan los filtros."],
            warnings=list(dict.fromkeys(warnings)),
        )

    def _percentile_threshold(self, metric: str, week: str, p: float, filters: Filters) -> tuple[float, str]:
        base, bparams = self._base(metric)
        where, wparams = self._where(filters, extra=[f"b.{_wk(week)} IS NOT NULL"])
        _, rows = self._fetch(f"SELECT b.{week} FROM ({base}) b{where} ORDER BY b.{week}", bparams + wparams)
        values = [row[0] for row in rows]
        if not values:
            raise QueryError(f"No hay datos de '{metric}' en {week} con esos filtros para calcular el percentil.")
        idx = int(p * (len(values) - 1))  # "lower" interpolation
        return values[idx], f"P{round(p * 100)} de {len(values)} zonas"

    def _zones_sql(self) -> str:
        """All known zones, including zones that only appear in `orders`."""
        return (
            "SELECT COUNTRY, CITY, ZONE, ZONE_TYPE, ZONE_PRIORITIZATION FROM zone_dim "
            "UNION ALL SELECT o.COUNTRY, o.CITY, o.ZONE, NULL, NULL FROM orders o "
            "WHERE NOT EXISTS (SELECT 1 FROM zone_dim z WHERE z.COUNTRY = o.COUNTRY "
            "AND z.CITY = o.CITY AND z.ZONE = o.ZONE)"
        )

    def _m_profile(self, r: Profile) -> dict:
        f = Filters(country=[r.country] if r.country else None, city=r.city, zone=r.zone)
        where, wparams = self._where(f, alias="z")
        _, zrows = self._fetch(f"SELECT * FROM ({self._zones_sql()}) z{where} ORDER BY z.COUNTRY, z.CITY, z.ZONE", wparams)
        exact = [z for z in zrows if fold_text(z[2]) == fold_text(r.zone)]
        zones = exact or zrows
        if len(zones) > 3:
            sample = [f"{z[0]}/{z[1]}/{z[2]}" for z in zones[:10]]
            raise QueryError(
                f"'{r.zone}' coincide con {len(zones)} zonas (p. ej. {sample}).",
                hint="Afina con country/city o usa el nombre exacto (method='lookup').",
            )
        w, cw = _wk(r.week), _wk(r.compare_week)
        columns = ["COUNTRY", "CITY", "ZONE", "ZONE_TYPE", "ZONE_PRIORITIZATION", "METRIC",
                   "value_now", "value_before", "change_abs", "change_pct", "peer_avg", "vs_peers"]
        data: list[dict] = []
        for country, city, zone, ztype, zprio in zones:
            for spec in METRICS:
                if spec.name == ORDERS:
                    sql = f"SELECT {w}, {cw} FROM orders WHERE COUNTRY = ? AND CITY = ? AND ZONE = ?"
                    prm = [country, city, zone]
                    peer_sql = (
                        f"SELECT AVG(o.{w}) FROM orders o JOIN zone_dim z ON z.COUNTRY = o.COUNTRY AND z.CITY = o.CITY "
                        "AND z.ZONE = o.ZONE WHERE z.COUNTRY = ? AND z.ZONE_TYPE = ?"
                    )
                else:
                    sql = f"SELECT {w}, {cw} FROM input_metrics WHERE COUNTRY = ? AND CITY = ? AND ZONE = ? AND METRIC = ?"
                    prm = [country, city, zone, spec.name]
                    peer_sql = f"SELECT AVG({w}) FROM input_metrics WHERE METRIC = ? AND COUNTRY = ? AND ZONE_TYPE = ?"
                _, vals = self._fetch(sql, prm)
                if not vals:
                    continue
                now, before = vals[0]
                peer = None
                if ztype is not None:
                    pp = [country, ztype] if spec.name == ORDERS else [spec.name, country, ztype]
                    peer = self._fetch(peer_sql, pp)[1][0][0]
                diff = None if now is None or peer is None else now - peer
                better = None if diff is None else (diff > 0) == spec.higher_is_better
                data.append({
                    "COUNTRY": country, "CITY": city, "ZONE": zone, "ZONE_TYPE": ztype, "ZONE_PRIORITIZATION": zprio,
                    "METRIC": spec.name,
                    "value_now": _clean(now), "value_before": _clean(before),
                    "change_abs": _clean(None if now is None or before is None else now - before),
                    "change_pct": _clean(None if now is None or not before else (now - before) / abs(before) * 100),
                    "peer_avg": _clean(peer),
                    "vs_peers": None if better is None or diff == 0 else ("better" if better else "worse"),
                })
        return {
            "rows": len(data), "returned": len(data), "truncated": False, "columns": columns, "data": data,
            "notes": [f"Valores en {w} vs {cw}. peer_avg = promedio simple de zonas del mismo país y tipo de zona. "
                      "vs_peers respeta la polaridad de cada métrica."],
        }

    def _m_lookup(self, r: Lookup) -> dict:
        f = Filters(country=[r.country] if r.country else None,
                    zone=r.text if r.kind == "zone" else None, city=r.text if r.kind == "city" else None)
        where, wparams = self._where(f, alias="z")
        if r.kind == "zone":
            sql = f"SELECT z.COUNTRY, z.CITY, z.ZONE, z.ZONE_TYPE, z.ZONE_PRIORITIZATION FROM ({self._zones_sql()}) z{where} ORDER BY z.COUNTRY, z.CITY, z.ZONE"
        else:
            sql = f"SELECT z.COUNTRY, z.CITY, COUNT(*) AS n_zones FROM ({self._zones_sql()}) z{where} GROUP BY z.COUNTRY, z.CITY ORDER BY z.COUNTRY, z.CITY"
        cols, rows = self._fetch(sql, wparams)
        return self._finish(cols, rows, r.limit)


_engine: QueryEngine | None = None
_engine_lock = threading.Lock()


def get_engine() -> QueryEngine:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = QueryEngine()
        return _engine


# ──────────────────────────────── capabilities text for the agent ────────────────────────────────

METHOD_DOCS: list[tuple[str, str, dict]] = [
    ("ranking", "Top/bottom N zonas por una métrica en una semana (filtrar 'las 5 mejores/peores zonas').",
     {"method": "ranking", "metric": "Perfect Orders", "order": "lowest", "limit": 5,
      "filters": {"country": ["CO"]}}),
    ("aggregate", "Un valor agregado, opcionalmente por grupo (comparaciones y promedios por país/ciudad/tipo de zona).",
     {"method": "aggregate", "metric": "Perfect Orders", "group_by": ["ZONE_TYPE"],
      "filters": {"country": ["MX"]}}),
    ("trend", "Serie semanal L8W..L0W de una métrica (evolución). group_by=['ZONE'] da una serie por zona.",
     {"method": "trend", "metric": "Gross Profit UE", "group_by": ["ZONE"], "filters": {"zone": "Chapinero"}}),
    ("change", "Cambio entre dos semanas por zona (WoW, últimas 5 semanas, mayores caídas/crecimientos).",
     {"method": "change", "metric": "Orders", "from_week": "L5W", "to_week": "L0W", "sort": "increase",
      "min_base": 50, "limit": 5}),
    ("streak", "Zonas con N+ semanas consecutivas de deterioro (o mejora) hasta hoy.",
     {"method": "streak", "metric": "Perfect Orders", "direction": "deteriorating", "min_weeks": 3,
      "filters": {"country": ["PE"]}}),
    ("screen", "Zonas que cumplen varias condiciones a la vez (alto X pero bajo Y).",
     {"method": "screen", "conditions": [
         {"metric": "Lead Penetration", "op": ">=", "percentile": 0.75},
         {"metric": "Perfect Orders", "op": "<=", "percentile": 0.25}]}),
    ("profile", "Radiografía de UNA zona: todas sus métricas ahora vs antes y vs pares (explicar por qué).",
     {"method": "profile", "zone": "Chapinero", "country": "CO"}),
    ("lookup", "Buscar nombres exactos de zonas/ciudades (úsalo ante nombres dudosos o resultados vacíos).",
     {"method": "lookup", "text": "chapi", "kind": "zone"}),
]


def build_capabilities_prompt() -> str:
    """Schema + methods the agent can use. Rendered into the (cached) system prompt."""
    _, metrics_df, orders_df, _ = load_data()
    n_zones = metrics_df[["COUNTRY", "CITY", "ZONE"]].drop_duplicates().shape[0]
    metric_lines = []
    for m in METRICS:
        pol = "mayor es mejor" if m.higher_is_better else "MENOR es mejor"
        rng = ""
        if m.valid_min is not None or m.valid_max is not None:
            rng = f"; rango válido [{m.valid_min if m.valid_min is not None else '-∞'}, {m.valid_max if m.valid_max is not None else '+∞'}]"
        metric_lines.append(f"  - {m.name} ({m.unit}; {pol}{rng}): {m.description}")
    method_lines = []
    for name, when, example in METHOD_DOCS:
        method_lines.append(f"  • {name}: {when}\n    ejemplo: {json.dumps(example, ensure_ascii=False)}")
    countries = ", ".join(f"{c}={n}" for c, n in COUNTRIES.items())
    return f"""## Datos disponibles (solo lectura)
Solo puedes consultar los datos mediante la herramienta `query_data`, enviando UN objeto `request`.
No existe SQL: no escribas consultas. No puedes modificar ni borrar datos.

Tablas lógicas:
  - zone_metrics: una fila por (zona, métrica) con valores semanales. ~{n_zones} zonas con métricas.
  - orders: órdenes semanales por zona (~{len(orders_df)} zonas). Se consulta como la métrica 'Orders'.
Dimensiones: COUNTRY ({countries}), CITY, ZONE,
  ZONE_TYPE ({', '.join(ZONE_TYPES)}), ZONE_PRIORITIZATION ({', '.join(PRIORITIZATIONS)}).
Semanas: L8W (hace 8 semanas, la más antigua) … L0W (semana actual). Solo hay 9 semanas de historia.

Métricas (usa el nombre exacto):
{chr(10).join(metric_lines)}

## Métodos de `query_data` (campo `method`)
{chr(10).join(method_lines)}

## Reglas de uso
- Los filtros (`filters`) aceptan country (lista de códigos), city/zone (texto parcial sin acentos), zone_type, prioritization.
- Cada respuesta incluye `rows` (total real), `returned`, `truncated`, `notes` y `warnings`.
  Si `truncated` es true, dilo: estás viendo solo parte de los resultados.
- Si hay `warnings` de CALIDAD DE DATOS, menciónalos al usuario y no presentes esos valores como normales.
- Los promedios son simples entre zonas (no ponderados por órdenes).
- Si recibes un `error`, corrige los parámetros según el mensaje y reintenta (máx. 2 veces).
"""
