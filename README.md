# Rappi AI Analytics — Sistema de Análisis Inteligente para Operaciones

Solución al caso técnico para el rol de **AI Engineer en Rappi**.  
Sistema que democratiza el acceso a datos operacionales y automatiza la generación de insights accionables para los equipos de SP&A y Operations.

---

## Problema que resuelve

Rappi opera en 9 países con cientos de zonas geográficas. Los equipos de Strategy, Planning & Analytics enfrentan dos problemas:

1. **Acceso fragmentado:** Responder preguntas de negocio requiere conocimiento técnico de SQL y Python.
2. **Análisis manual repetitivo:** Cada semana se dedican horas a identificar zonas problemáticas, oportunidades y anomalías.

Esta solución resuelve ambos con dos módulos: un **bot conversacional** y un **sistema de insights automáticos**.

---

## Demo

![Demo placeholder](https://via.placeholder.com/800x400?text=Demo+Screenshot)

---

## Arquitectura

```
┌─────────────────────────────────────────────────────┐
│                   Streamlit UI (app.py)              │
│                                                      │
│   ┌─────────────────┐     ┌───────────────────────┐  │
│   │   Rappi Bot      │     │   Insights Automáticos│  │
│   │                  │     │                       │  │
│   │  LangGraph Agent │     │  Análisis estadístico │  │
│   │  ┌────────────┐  │     │  + Claude report      │  │
│   │  │execute_sql │  │     │                       │  │
│   │  │create_chart│  │     │  Anomalías            │  │
│   │  └────────────┘  │     │  Tendencias           │  │
│   │  MemorySaver     │     │  Benchmarking         │  │
│   └────────┬─────────┘     │  Correlaciones        │  │
│            │               │  Oportunidades        │  │
└────────────┼───────────────┴───────────────────────┘──┘
             │
   ┌─────────▼──────────┐
   │  SQLite (in-memory) │  ← cargado desde Excel con pandas
   │  • input_metrics    │
   │  • orders           │
   │  • summary          │
   └────────────────────┘
             │
   ┌─────────▼──────────┐
   │  Claude Sonnet 4.6  │  (Anthropic API + prompt caching)
   └────────────────────┘
```

**Flujo del bot:**
1. El usuario hace una pregunta en lenguaje natural.
2. El agente LangGraph decide qué herramientas usar.
3. `execute_sql` consulta la base de datos SQLite en memoria.
4. `create_chart` encola gráficos Plotly cuando aplica.
5. Claude genera una respuesta en lenguaje de negocio.
6. El historial se comprime para optimizar el uso de tokens.

**Flujo de insights:**
1. Se ejecutan 5 análisis estadísticos sobre los datos (pandas/numpy).
2. Los hallazgos se serializan a JSON y se envían a Claude como contexto.
3. Claude genera un reporte ejecutivo en Markdown (~900 palabras, en español).

---

## Stack Tecnológico

| Capa | Tecnología | Versión | Motivo |
|---|---|---|---|
| Frontend | Streamlit | 1.57 | UI rápida para datos, sin frontend propio |
| LLM | Claude Sonnet 4.6 | anthropic 0.101 | Mejor balance costo/calidad para análisis de datos |
| Agente | LangGraph | 1.1.10 | Control explícito del ciclo de razonamiento (ReAct) |
| LLM binding | LangChain Anthropic | 1.4.3 | Integración LangGraph ↔ Claude |
| Base de datos | SQLite in-memory | stdlib | Sin dependencias externas, carga rápida desde Excel |
| Análisis | pandas + numpy | 3.0 / 2.4 | Estadística descriptiva para insights |
| Visualización | Plotly | 6.7 | Gráficos interactivos embebidos en Streamlit |
| PDF export | fpdf2 | 2.8.7 | Generación de reportes PDF sin dependencias pesadas |
| Config | python-dotenv | 1.2.2 | Gestión segura de API keys |

---

## Decisiones Técnicas Clave

### ¿Por qué LangGraph sobre una cadena simple?
LangGraph permite controlar explícitamente el ciclo agent → tools → agent con checkpointing, lo que habilita la memoria conversacional persistente y el streaming de eventos (el usuario ve en tiempo real qué SQL se ejecuta).

### ¿Por qué SQLite en memoria?
Evita configuración de base de datos externa. El Excel (~MB) se carga en ~300ms al inicio, y SQLite soporta todo el SQL necesario para las queries de negocio. En producción se reemplazaría por el data warehouse existente de Rappi.

### ¿Por qué prompt caching?
El system prompt con el esquema de la base de datos (~2K tokens) se cachea en cada request. Con `cache_read` a $0.30/M tokens vs $3.00/M tokens del input normal, el costo de una sesión larga cae ~85% después del primer mensaje.

### ¿Por qué compresión de historial?
Los resultados SQL completos de turnos anteriores se reemplazan por resúmenes (`rows`, `columns`, `[abridged]`). Mantiene el contexto conversacional sin que el historial crezca O(n) con cada mensaje.

---

## Costos Estimados

Precios de **Claude Sonnet 4.6** (Mayo 2026):

| Token type | Precio |
|---|---|
| Input | $3.00 / 1M tokens |
| Output | $15.00 / 1M tokens |
| Cache write | $3.75 / 1M tokens |
| Cache read | $0.30 / 1M tokens |

**Estimaciones por uso:**

| Escenario | Costo estimado |
|---|---|
| Pregunta simple (1 pregunta) | ~$0.04 USD |
| Pregunta compleja (1 pregunta) | ~$0.26 USD |
| **Sesión de 10 preguntas simples** | **~$0.40 USD** |
| **Sesión de 10 preguntas complejas** | **~$2.60 USD** |
| **Rango típico por sesión de 10 preguntas** | **$0.40 – $2.60 USD** |
| Generación de reporte de insights | ~$0.07 USD |

> El costo varía según la complejidad de las preguntas, el número de queries SQL ejecutadas y la longitud del historial conversacional. El prompt caching reduce el costo en preguntas simples (lecturas de caché a $0.30/M vs $3.00/M de input normal), pero en preguntas complejas con múltiples llamadas a herramientas el costo por pregunta puede ser significativamente mayor.

---

## Estructura del Proyecto

```
solucionCaso2/
├── app.py                  # Aplicación principal Streamlit
├── utils/
│   ├── bot.py              # RappiBot: agente LangGraph + herramientas SQL/chart
│   ├── data_loader.py      # Carga Excel → SQLite, esquema de BD
│   └── insights.py         # Análisis estadístico + generación de reporte Claude
├── data/
│   └── *.xlsx              # Dataset operacional de Rappi
├── requirements.txt
├── .env.example
└── README.md
```

---

## Instalación y Ejecución

### Requisitos previos
- Python 3.10+
- API Key de Anthropic ([console.anthropic.com](https://console.anthropic.com))

### Pasos

```bash
# 1. Clonar el repositorio
git clone <url-del-repo>
cd solucionCaso2

# 2. Crear entorno virtual
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Configurar API Key
cp .env.example .env
# Editar .env y agregar tu ANTHROPIC_API_KEY

# 5. Ejecutar
streamlit run app.py
```

La aplicación abrirá automáticamente en `http://localhost:8501`.

### Variables de entorno

```env
ANTHROPIC_API_KEY=sk-ant-api03-...
```

También puedes ingresar la API key directamente en la barra lateral de la app.

---

## Funcionalidades

### Módulo 1: Rappi Bot

- **Lenguaje natural a SQL:** El bot traduce preguntas de negocio a queries SQL y ejecuta sobre los datos reales.
- **Tipos de análisis soportados:**
  - Filtrado: *"¿Cuáles son las 5 zonas con mayor Lead Penetration?"*
  - Comparación: *"Compara Perfect Orders entre zonas Wealthy y Non Wealthy en México"*
  - Tendencias: *"Muestra la evolución de Gross Profit UE en Chapinero las últimas 8 semanas"*
  - Agregaciones: *"¿Cuál es el promedio de Lead Penetration por país?"*
  - Multivariable: *"¿Qué zonas tienen alto Lead Penetration pero bajo Perfect Orders?"*
  - Inferencia: *"¿Qué zonas crecen más en órdenes y qué podría explicarlo?"*
- **Memoria conversacional:** El historial se mantiene durante la sesión con compresión inteligente.
- **Visualizaciones automáticas:** Genera gráficos de línea, barras y dispersión según el tipo de pregunta.
- **Sugerencias proactivas:** Muestra preguntas de ejemplo al iniciar la conversación.
- **Exportar conversación:** Descarga el historial en JSON.
- **Nueva conversación:** Reinicia el agente y el historial con un clic.

### Módulo 2: Insights Automáticos

Análisis estadístico automático en 5 categorías:

| Categoría | Metodología |
|---|---|
| **Anomalías** | Cambio WoW > 10% en cualquier métrica |
| **Tendencias deterioradas** | 3+ semanas consecutivas de caída |
| **Benchmarking** | Z-score > 1.5 vs. pares (mismo país + tipo de zona) |
| **Correlaciones** | Correlaciones de Pearson \|r\| > 0.5 entre métricas |
| **Oportunidades** | Crecimiento de órdenes > 5% en 3 semanas |

- **Reporte ejecutivo:** Claude genera un análisis narrativo en español (~900 palabras) con resumen ejecutivo, detalle por categoría y recomendaciones accionables.
- **Exportación:** PDF, JSON o CSV (ZIP con tablas de datos).

---

## Limitaciones y Próximos Pasos

**Limitaciones actuales:**
- Los datos se cargan en memoria al iniciar; con datasets muy grandes (>500K filas) convendría migrar a DuckDB o un warehouse real.
- El bot usa `bot.chat()` (blocking) sin streaming token a token; en producción sería mejor streaming completo.
- Sin autenticación: cualquiera con acceso a la URL puede usar la app.

**Con más tiempo:**
- Conexión directa al data warehouse de Rappi (BigQuery/Redshift) en lugar de Excel.
- Envío automático del reporte semanal por email/Slack.
- Panel de administración para ver uso de tokens y costos por usuario.
- Deployment en Streamlit Cloud o Railway para acceso remoto sin instalación local.
- Evaluación automática de la calidad de las respuestas del bot (LLM-as-judge).

---

## Métricas del Dataset

| Métrica | Descripción |
|---|---|
| Lead Penetration | Tiendas habilitadas / (Prospectos + Habilitadas + Left Rappi) |
| Perfect Orders | Pedidos sin incidencias / Total pedidos |
| Gross Profit UE | Margen bruto / Total pedidos |
| % PRO Users Who Breakeven | Usuarios Pro que recuperan el costo de membresía |
| MLTV Top Verticals Adoption | Usuarios multi-vertical / Total usuarios |

---

## Contacto

Desarrollado por **Nicolas Roa** como solución al caso técnico de Rappi.
