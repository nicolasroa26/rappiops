import io
import os
import json
import re
import zipfile
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from utils.llm import DEFAULT_MODEL, is_free, model_id
from utils.telemetry import setup_telemetry

setup_telemetry()

st.set_page_config(
  page_title="Rappi Analytics", 
  page_icon="🏍️",
  layout = "wide",
  initial_sidebar_state="expanded",
)


with st.sidebar:
  st.markdown("## 🏍️ Rappi AI Analytics")
  st.markdown("---")

  if is_free(DEFAULT_MODEL):
    api_key = "not-needed"  # local model: no key
  else:
    api_key = st.text_input(
      "Anthropic API Key",
      type="password",
      value=os.getenv("ANTHROPIC_API_KEY", ""),
      help="Obtén tu clave en console.anthropic.com",
    )
    if api_key:
      os.environ["ANTHROPIC_API_KEY"] = api_key

  st.markdown("---")
  page = st.radio(
    "Módulo",
    ["Rappi Bot", "Insights"],
    label_visibility="collapsed",
  )

  if page == "Rappi Bot":
    st.markdown("---")
    if st.button("Nueva conversación", use_container_width=True):
      if "bot" in st.session_state:
        st.session_state.bot.reset()
      st.session_state.chat_history = []
      st.rerun()

    if st.session_state.get("chat_history"):
      st.download_button(
        "Exportar chat",
        data=json.dumps(st.session_state.chat_history, indent=2),
        file_name="chat_history.json",
        mime="application/json",
        use_container_width=True
      )

    if "bot" in st.session_state:
      stats = st.session_state.bot.get_usage_stats()
      if stats["input_tokens"] > 0:
        st.markdown("---")
        st.markdown("**Costo aproximado:**")
        c1, c2 = st.columns(2)
        c1.metric("Input tokens", f"{stats['input_tokens']:,}")
        c2.metric("Output tokens", f"{stats['output_tokens']:,}")
        if stats["cache_read_tokens"] > 0:
          st.caption(
            f"Cache hit: {stats['cache_read_tokens']:,} tokens recuperados"
          )
        st.metric("Costo acumulado", f"${stats['cost_usd']:.4f} USD")

  st.markdown("---")
  if is_free(DEFAULT_MODEL):
    st.caption(f"Modelo local: {model_id(DEFAULT_MODEL)} (Ollama)\nCosto: gratis")
  else:
    st.caption(f"Modelo: {model_id(DEFAULT_MODEL)}")


if not api_key:
  st.warning("Ingresa tu Anthropic API Key para empezar")
  st.stop()


def get_bot():
  if "bot" not in st.session_state:
    from utils.bot import RappiBot
    st.session_state.bot = RappiBot()
  return st.session_state.bot


def make_plotly_fig(chart_spec: dict) -> go.Figure:
  chart_type = chart_spec.get("chart_type", "bar")
  title = chart_spec.get("title", "")
  x_label = chart_spec.get("x_label", "")
  y_label = chart_spec.get("y_label", "")
  series = chart_spec.get("series", [])

  fig = go.Figure()
  colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7", "#DDA0DD"]

  for i, s in enumerate(series):
    color = colors[i%len(colors)]
    x,y,name = s.get("x",[]), s.get("y",[]), s.get("name",[])
    if chart_type == "line":
      fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines+markers", line=dict(color=color,width=2)))
    elif chart_type == "bar":
      fig.add_trace(go.Bar(x=x, y=y, name=name, marker_color=color))
    elif chart_type == "scatter":
      fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="markers", marker=dict(color=color,size=8)))

  fig.update_layout(
    title=dict(text=title,font=dict(size=15)),
    xaxis_title=x_label,
    yaxis_title=y_label,
    template="plotly_white",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    height=380,
    margin=dict(l=40, r=20, t=60, b=40),
  )
  if chart_type == "bar" and len(series) > 1:
    fig.update_layout(barmode="group")
  return fig


def render_message(msg: dict) -> None:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        for chart in msg.get("charts", []):
            st.plotly_chart(make_plotly_fig(chart), use_container_width=True)


def run_bot_streaming(bot, user_message: str) -> tuple[str, list[dict]]:
    """Runs chat_stream and shows live SQL steps via st.status. Returns (text, charts)."""
    final_text = ""
    final_charts = []

    with st.status("Consultando datos...", expanded=True) as status:
        for event_type, payload in bot.chat_stream(user_message):
            if event_type == "tool_call":
                if payload["name"] == "query_data":
                    req = json.dumps(payload["args"].get("request", {}), ensure_ascii=False)
                    preview = req[:160] + ("..." if len(req) > 160 else "")
                    st.write(f"**Consulta →** `{preview}`")
                elif payload["name"] == "create_chart":
                    title = payload["args"].get("title", "Gráfico")
                    st.write(f"**Gráfico →** {title}")
            elif event_type == "done":
                final_text, final_charts = payload

        status.update(label="Análisis completado", state="complete", expanded=False)

    return final_text, final_charts


def _safe_latin(text: str) -> str:
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _export_json(report: str, raw: dict) -> bytes:
    data = {
        "report": report,
        "data": {k: json.loads(df.to_json(orient="records")) for k, df in raw.items()},
    }
    return json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")


def _export_csv_zip(report: str, raw: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("reporte_ejecutivo.md", report.encode("utf-8"))
        for name, df in raw.items():
            zf.writestr(f"{name}.csv", df.to_csv(index=False))
    return buf.getvalue()


def _render_markdown_to_pdf(pdf, report: str) -> None:
    from fpdf.enums import XPos, YPos

    def _cell(h, text, bold=False, size=10):
        pdf.set_font("Helvetica", "B" if bold else "", size)
        pdf.multi_cell(0, h, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    for line in report.splitlines():
        stripped = line.strip()
        if not stripped:
            pdf.ln(3)
            continue
        if stripped.startswith("---"):
            y = pdf.get_y()
            pdf.set_draw_color(200, 200, 200)
            pdf.line(pdf.l_margin, y, pdf.w - pdf.r_margin, y)
            pdf.ln(5)
            continue
        if stripped.startswith("```"):
            continue
        clean = re.sub(r"\*\*(.+?)\*\*", r"\1", stripped)
        clean = re.sub(r"`(.+?)`", r"\1", clean)
        clean = _safe_latin(clean)
        if stripped.startswith("# ") and not stripped.startswith("## "):
            _cell(9, clean[2:], bold=True, size=16)
            pdf.ln(2)
        elif stripped.startswith("## "):
            _cell(8, clean[3:], bold=True, size=13)
            pdf.ln(1)
        elif stripped.startswith("- ") or stripped.startswith("* "):
            _cell(6, "  * " + clean[2:])
        else:
            _cell(6, clean)


def _export_insights_pdf(report: str, raw: dict) -> bytes:
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    _render_markdown_to_pdf(pdf, report)

    section_labels = {
        "anomalies": "Anomalias (cambio WoW > 10%)",
        "deteriorating_trends": "Tendencias en deterioro (3+ semanas)",
        "benchmarking": "Benchmarking (z-score > 1.5)",
        "correlations": "Correlaciones fuertes (|r| > 0.5)",
        "opportunities": "Oportunidades de crecimiento",
    }

    for key, label in section_labels.items():
        df = raw.get(key)
        if df is None or df.empty:
            continue

        pdf.add_page()
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 9, _safe_latin(label), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_draw_color(200, 200, 200)
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
        pdf.ln(4)

        cols = list(df.columns)
        col_w = min(40, (pdf.w - pdf.l_margin - pdf.r_margin) / max(len(cols), 1))

        pdf.set_font("Helvetica", "B", 8)
        for col in cols:
            pdf.cell(col_w, 6, _safe_latin(str(col))[:18], border=1)
        pdf.ln()

        pdf.set_font("Helvetica", "", 7)
        for _, row in df.head(50).iterrows():
            for col in cols:
                val = _safe_latin(str(row[col]))[:18]
                pdf.cell(col_w, 5, val, border=1)
            pdf.ln()

    return bytes(pdf.output())


def _export_chat_pdf(chat_history: list[dict]) -> bytes:
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, "Rappi AI Analytics - Conversacion", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_draw_color(180, 180, 180)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(6)

    for msg in chat_history:
        role = msg["role"]
        content = msg.get("content", "")
        charts = msg.get("charts", [])

        if role == "user":
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_fill_color(225, 235, 255)
            pdf.cell(0, 7, "  Usuario", fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        else:
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_fill_color(230, 250, 235)
            pdf.cell(0, 7, "  Asistente (Rappi AI)", fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        pdf.set_font("Helvetica", "", 9)
        clean = re.sub(r"\*\*(.+?)\*\*", r"\1", content)
        clean = re.sub(r"`(.+?)`", r"\1", clean)
        clean = re.sub(r"#{1,6}\s*", "", clean)

        for line in clean.splitlines():
            stripped = line.strip()
            if not stripped:
                pdf.ln(2)
                continue
            if stripped.startswith("- ") or stripped.startswith("* "):
                pdf.multi_cell(0, 5, _safe_latin("  * " + stripped[2:]), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            else:
                pdf.multi_cell(0, 5, _safe_latin(stripped), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        for chart in charts:
            chart_title = chart.get("title", "Grafico")
            pdf.set_font("Helvetica", "I", 8)
            pdf.set_text_color(120, 120, 120)
            pdf.cell(0, 5, _safe_latin(f"[Grafico: {chart_title}]"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.set_text_color(0, 0, 0)

        pdf.ln(5)

    return bytes(pdf.output())


SUGGESTIONS = [
    "¿Cuáles son las 5 zonas con mayor Lead Penetration esta semana?",
    "Compara el Perfect Orders entre zonas Wealthy y Non Wealthy en México",
    "Muestra la evolución de Gross Profit UE en Chapinero las últimas 8 semanas",
    "¿Cuál es el promedio de Lead Penetration por país?",
    "¿Qué zonas tienen alto Lead Penetration pero bajo Perfect Orders?",
    "¿Cuáles son las zonas que más crecen en órdenes en las últimas 5 semanas y qué podría explicar el crecimiento?",
]


if page == "Rappi Bot":
    st.title("Bot Conversacional de Datos")
    st.caption("Pregunta sobre las meticas operacionales de Rappi en Latinoamérica.")

    bot = get_bot()

    if "chat_history" not in st.session_state:
      st.session_state.chat_history = []

    if not st.session_state.chat_history:
      st.markdown("¿Qué quieres analizar hoy?")
      cols = st.columns(2)
      for i, q in enumerate(SUGGESTIONS):
        if cols[i%2].button(q, key="sug" + str(i), use_container_width=True):
          st.session_state._auto_q = q
          st.rerun()

    for msg in st.session_state.chat_history:
      render_message(msg)
      
    if "_auto_q" in st.session_state:
      user_q = st.session_state.pop("_auto_q")
      st.session_state.chat_history.append({"role": "user", "content": user_q, "charts": []})
      with st.chat_message("user"):
        st.markdown(user_q)
      with st.chat_message("assistant"):
        with st.spinner("Consultando datos..."):
          text, charts = bot.chat(user_q)
          st.markdown(text)
          for chart in charts:
            st.plotly_chart(make_plotly_fig(chart), use_container_width=True)
        st.session_state.chat_history.append({"role": "assistant", "content": text, "charts": charts})
    
    if user_input:= st.chat_input("Escribe tu pregunta"):
      st.session_state.chat_history.append({"role": "user", "content": user_input, "charts": []})
      with st.chat_message("user"):
        st.markdown(user_input)
      with st.chat_message("assistant"):
        with st.spinner("Consultando datos..."):
          text, charts = bot.chat(user_input)
          st.markdown(text)
          for chart in charts:
            st.plotly_chart(make_plotly_fig(chart), use_container_width=True)
        st.session_state.chat_history.append({"role": "assistant", "content": text, "charts": charts})

elif page == "Insights":
    st.title("Sistema de Insights")
    st.caption(
        "Análisis estadístico completo: anomalías, tendencias, benchmarking, correlaciones y oportunidades. "
        "Claude genera un reporte ejecutivo con hallazgos accionables."
    )

    gen_col, fmt_col, dl_col = st.columns([2, 1, 1])
    with gen_col:
        generate = st.button("Generar Reporte", type="primary", use_container_width=True)
    
    if "insights_report" in st.session_state:
        report_text = st.session_state.insights_report
        raw_data = st.session_state.insights_raw
        with fmt_col:
            fmt = st.selectbox(
                "Formato",
                ["PDF", "JSON", "CSV (ZIP)"],
                label_visibility="collapsed",
            )
        with dl_col:
            if fmt == "JSON":
                st.download_button(
                    "Descargar",
                    data=_export_json(report_text, raw_data),
                    file_name="rappi_insights.json",
                    mime="application/json",
                    use_container_width=True,
                )
            elif fmt == "CSV (ZIP)":
                st.download_button(
                    "Descargar",
                    data=_export_csv_zip(report_text, raw_data),
                    file_name="rappi_insights.zip",
                    mime="application/zip",
                    use_container_width=True,
                )
            else:
                st.download_button(
                    "Descargar",
                    data=_export_insights_pdf(report_text, raw_data),
                    file_name="rappi_insights.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )

    if generate:
        with st.spinner("Analizando datos y generando reporte... (30–60 segundos)"):
            from utils.insights import run_insights
            report, raw, report_cost = run_insights()
            st.session_state.insights_report = report
            st.session_state.insights_raw = raw
            st.session_state.insights_cost = report_cost
        st.success(f"Reporte generado exitosamente. Costo: ${st.session_state.insights_cost:.4f} USD")
        st.rerun()

    if "insights_report" in st.session_state:
        st.markdown("---")
        st.markdown(st.session_state.insights_report)

        st.markdown("---")
        st.markdown("### Datos detallados por categoría")

        raw = st.session_state.insights_raw
        tabs = st.tabs(["Anomalías", "Tendencias", "Benchmarking", "Correlaciones", "Oportunidades"])

        with tabs[0]:
            st.caption("Zonas con cambio semana-a-semana > 10%")
            st.dataframe(raw["anomalies"], use_container_width=True)

        with tabs[1]:
            st.caption("Métricas en deterioro 3+ semanas consecutivas")
            st.dataframe(raw["deteriorating_trends"], use_container_width=True)

        with tabs[2]:
            st.caption("Zonas que se desvían significativamente de sus pares (z-score > 1.5)")
            st.dataframe(raw["benchmarking"], use_container_width=True)

        with tabs[3]:
            st.caption("Correlaciones fuertes entre métricas (|r| > 0.5)")
            st.dataframe(raw["correlations"], use_container_width=True)

        with tabs[4]:
            st.caption("Zonas con crecimiento de órdenes > 5% en 3 semanas")
            st.dataframe(raw["opportunities"], use_container_width=True)
    else:
        st.info("Haz clic en **Generar Reporte** para iniciar el análisis.")
