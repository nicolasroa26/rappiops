# Rappi AI Analytics

Sistema de análisis inteligente para operaciones Rappi (caso técnico AI Engineer). Dos módulos sobre un mismo conjunto de datos:

- **Bot conversacional**: un agente (LangGraph) responde preguntas de negocio sobre métricas por zona y país, y genera gráficos.
- **Insights**: detecta anomalías, tendencias en deterioro, outliers vs. pares, correlaciones y oportunidades, y redacta un reporte ejecutivo con un LLM.

## Decisión de diseño central: el agente no escribe SQL

El agente solo puede enviar **una petición tipada** a la herramienta `query_data` (8 métodos: `ranking`, `aggregate`, `trend`, `change`, `streak`, `screen`, `profile`, `lookup`). El motor la valida y la compila a SQL parametrizado desde plantillas fijas. Esto hace al agente más seguro y también **evaluable**: se puede comparar su petición con una de referencia.

Defensa en profundidad (todo en `utils/`):

| Capa | Dónde | Qué hace |
|---|---|---|
| Gramática cerrada | `query_engine.py` | `extra="forbid"`, métodos/semanas/dimensiones como `Literal`; no existe un método que escriba |
| Parámetros enlazados | `query_engine.py` (`_where`) | El texto del usuario solo llega a SQL como `?`, con wildcards de LIKE escapados |
| Conexión de solo lectura | `data_loader.py` | `PRAGMA query_only` + authorizer de SQLite + lista blanca de funciones |
| Límites | `query_engine.py`, `schema.py` | Timeout de 5 s y máximo 50 filas por respuesta |
| Prompt | `bot.py` | Reglas de solo lectura y datos tratados como datos, no instrucciones (capa más débil: depende del modelo) |

Además, el motor lleva semántica de negocio: polaridad por métrica (en `Restaurants Markdowns / GMV` menor es mejor), `warnings` de calidad de datos para valores fuera de rango (p. ej. Lead Penetration > 1), `n_zones`, `truncated` y los umbrales usados.

## Arquitectura

```
Streamlit (app.py)
 ├─ Rappi Bot ── RappiBot (LangGraph: agent ⇄ tools) ── query_data ─▶ QueryEngine ─▶ SQLite :memory: (solo lectura)
 │                       │                                   └─ create_chart ─▶ Plotly
 │                       └─ utils/llm.py: Ollama local (por defecto) o Claude
 └─ Insights ── pandas (detectores) ─▶ LLM ─▶ reporte (PDF / JSON / CSV)

Telemetría: utils/telemetry.py (OpenTelemetry) · Evals: evals/ · Tests: tests/
```

| Archivo | Responsabilidad |
|---|---|
| `utils/schema.py` | Única fuente de verdad: métricas, semanas, países, polaridad, rangos válidos |
| `utils/data_loader.py` | Carga del Excel a SQLite en memoria y bloqueo de solo lectura |
| `utils/query_engine.py` | Gramática, validación y compilación a SQL |
| `utils/bot.py` | Agente LangGraph, herramientas, prompt, historial comprimido |
| `utils/llm.py` | Selección del modelo (Ollama o Anthropic) y precios |
| `utils/insights.py` | Detectores estadísticos y reporte |
| `utils/telemetry.py`, `trace_report.py` | Trazas OpenTelemetry y resumen |

## Puesta en marcha

Requiere Python ≥ 3.11 (probado en 3.14).

```bash
python -m venv env && source env/bin/activate      # Windows: env\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

**Modelo local y gratis (por defecto):**

```bash
ollama pull qwen3:14b
ollama serve
streamlit run app.py
```

**Con Claude:** en `.env` pon `LLM_MODEL=claude-sonnet-4-6` y tu `ANTHROPIC_API_KEY`.

## Tests

```bash
pip install pytest
pytest            # ~10 s, sin red ni LLM
```

Cubren: conexión de solo lectura, rechazo de peticiones maliciosas, texto libre como parámetro, polaridad, truncamiento, warnings de calidad, concurrencia y que el golden dataset coincida con un oráculo independiente en pandas.

## Evaluación

Detalle completo en [`evals/README.md`](evals/README.md). Resumen: golden dataset de 33 casos (con trampas deliberadas), métricas deterministas y métricas ragas con juez LLM.

```bash
pip install -r requirements-eval.txt && pip install --no-deps ragas==0.4.4
python -m evals.run_eval --no-judge        # deterministas
python -m evals.run_eval                   # + juez ragas
```

### Resultados actuales (honestos)

Última corrida completa, agente `qwen3:14b` local, **sin juez**:

| Métrica | Media | Casos ≥ 0.8 |
|---|---|---|
| `fact_coverage` | 0.57 | 52 % |
| `tool_call_recall` | 0.65 | 66 % |
| `behavior_checks` | 1.00 | 100 % |

13 de 33 casos quedaron bajo el umbral; las categorías más débiles son `multivariable` y `aggregation`. **Las métricas con juez LLM (faithfulness, goal accuracy, rúbricas de comportamiento) aún no se han ejecutado**, así que no hay medición de anti-alucinación ni de rechazo de escrituras más allá del chequeo de integridad de la base.

## Observabilidad

Cada turno es una traza OpenTelemetry (`agent.turn` → `llm.call` / `tool.*`) con atributos `gen_ai.*`. Por defecto se escribe en `traces/spans.jsonl`; con `OTEL_EXPORTER_OTLP_ENDPOINT` va a Jaeger, Phoenix, Tempo, etc. El contenido de las preguntas **no** se guarda salvo `OTEL_CAPTURE_CONTENT=1`. Ver [`docs_observabilidad.md`](docs_observabilidad.md).

```bash
python -m utils.trace_report
```

## Limitaciones conocidas

- El módulo Insights aún no comparte la lógica de polaridad ni la definición de "deterioro" con el bot.
- Las métricas OpenTelemetry (tokens, duración) se registran pero todavía no tienen exportador configurado; las trazas sí funcionan.
- `create_chart` no valida que los datos del gráfico provengan de resultados reales.
- Sin manejo explícito de caída del LLM (Ollama apagado) en la UI.
- La app no tiene autenticación: no exponerla a internet.
