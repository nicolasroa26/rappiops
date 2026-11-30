# Observabilidad (OpenTelemetry)

Los evals (`evals/`) dicen si el agente **responde bien** sobre casos conocidos. La telemetría dice **qué pasa en uso real**:
cuánto tarda, cuántos tokens gasta, qué herramienta falla. Se complementan.

## Qué se mide

Cada turno de conversación es una traza con spans anidados:

```
agent.turn                 session.id, turn.llm_calls, turn.tool_calls
├─ llm.call                gen_ai.request.model, gen_ai.usage.input_tokens / output_tokens, llm.tool_calls
├─ tool.query_data         tool.method, tool.rows, tool.warnings, tool.error
└─ llm.call
```

Métricas: `gen_ai.client.token.usage`, `gen_ai.client.operation.duration`, `rappi.tool.duration`, `rappi.tool.errors`.
Los nombres `gen_ai.*` siguen las convenciones semánticas de OpenTelemetry para GenAI.

## Dónde van las trazas (variables de `.env`)

| Configuración | Destino |
|---|---|
| (por defecto) | `traces/spans.jsonl`, un span por línea |
| `OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318` | cualquier backend OTLP: Jaeger, Phoenix, Grafana Tempo, Langfuse… |
| `OTEL_CONSOLE=1` | además imprime en consola |
| `OTEL_CAPTURE_CONTENT=1` | también guarda la pregunta y la petición a la herramienta (por defecto **no**: pueden contener datos de negocio) |

## Resumen rápido

```bash
python -m utils.trace_report          # latencia p50/p95 por span, tokens, % de peticiones rechazadas por validación
```

Ver las trazas en una UI (opcional, requiere Docker):

```bash
docker run --rm -p 16686:16686 -p 4318:4318 jaegertracing/all-in-one
# .env: OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318   → abrir http://localhost:16686
```

## Cómo leerlo

- `tool.query_data` con muchos `tool.error` → el modelo no entiende el esquema de la herramienta (mejora el catálogo del prompt).
- `llm.call` lento con `input_tokens` alto → el prompt crece; revisa `_compress_history`.
- `agent.turn` con `turn.llm_calls` > 4 → el agente da vueltas; mira los reintentos.
- Un caso del golden que falla en CI: busca su patrón en `traces/` para ver si fue lentitud, error de herramienta o mala interpretación.
