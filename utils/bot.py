import json
import math
import time
from typing import Annotated, Any
import pandas as pd
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import (
  AIMessage,
  BaseMessage,
  HumanMessage,
  SystemMessage,
  ToolMessage,
)
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict
from utils.data_loader import get_db_schema, load_data

def _safe_json(obj) -> str:
    def default(v):
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return None
        raise TypeError
    return json.dumps(obj, default=default)

_conn = None

def _get_conn():
    global _conn
    if _conn is None:
        _conn, _, _, _ = load_data()
    return _conn

def _compress_history(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Replace full SQL payloads in completed-exchange ToolMessages with compact summaries.

    Any execute_sql ToolMessage that appears before the last HumanMessage has already
    been incorporated into the prior response — the model only needs the row count and
    column names, not the full JSON, to maintain context.
    """
    last_human_idx = -1
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            last_human_idx = i
            break

    result = []
    for i, msg in enumerate(messages):
        if (
            isinstance(msg, ToolMessage)
            and i < last_human_idx
            and getattr(msg, "name", "") == "execute_sql"
        ):
            try:
                data = json.loads(msg.content)
                if "error" not in data:
                    summary = json.dumps({
                        "rows": data.get("rows", "?"),
                        "columns": data.get("columns", []),
                        "data": "[abridged — already incorporated in prior response]",
                    })
                    result.append(
                        ToolMessage(content=summary, tool_call_id=msg.tool_call_id, name=msg.name)
                    )
                    continue
            except Exception:
                pass
        result.append(msg)
    return result

_PRICE_INPUT = 3.0 / 1_000_000
_PRICE_OUTPUT = 15.0 / 1_000_000
_PRICE_CACHE_WRITE = 3.75 / 1_000_000
_PRICE_CACHE_READ = 0.30 / 1_000_000

@tool
def execute_sql(query: str) -> str:
    """Run a SQL SELECT query on Rappi's operational data.
    Tables: input_metrics, orders, summary.
    Use the summary table for normalized cross-metric zone rankings.
    Always call this before answering — never guess numbers.
    """
    try:
        df = pd.read_sql_query(query, _get_conn())
        if df.empty:
            return _safe_json({
                "rows": 0,
                "data": [],
                "note": "No rows returned. Retry with broader filters (use LIKE, remove WHERE conditions).",
            })
        total = len(df)
        records = json.loads(df.head(20).to_json(orient="records"))
        result: dict = {"rows": total, "columns": list(df.columns), "data": records}
        if total > 10:
            result["warning"] = (
                f"Showing first 10 of {total} rows. "
                "Use GROUP BY / AVG / SUM for the full picture."
            )
        return _safe_json(result)
    except Exception as exc:
        return _safe_json({
            "error": str(exc),
            "hint": "Tables: input_metrics, orders, summary. Week columns: L8W..L0W.",
        })

@tool
def create_chart(
    chart_type: str,
    title: str,
    series: list,
    x_label: str = "",
    y_label: str = "",
) -> str:
    """Queue a Plotly chart for display. Call AFTER execute_sql when data is ready.
    chart_type: 'line' for time trends | 'bar' for comparisons | 'scatter' for correlations.
    Provide all data explicitly in series — do not reference column names.
    """
    return _safe_json({
        "status": "chart_queued",
        "spec": {
            "chart_type": chart_type,
            "title": title,
            "series": series,
            "x_label": x_label,
            "y_label": y_label,
        },
    })

TOOLS = [execute_sql, create_chart]

SYSTEM_PROMPT = """\
You are an expert data analyst for Rappi's Strategy, Planning & Analytics (SP&A) team.
You help operational managers make data-driven decisions about zones across Latin America.

{schema}

## STRICT RULES
- NEVER state a number, ranking, or trend without having retrieved it via execute_sql first.
- NEVER fabricate zone names, metric values, or percentages.
- If execute_sql returns 0 rows, immediately retry with broader filters (LIKE, fewer WHERE clauses).
- Do not use training knowledge about Rappi. All facts must come from the data.

## Response guidelines
1. ALWAYS call execute_sql first — never invent numbers.
2. Format: percentages as "X.X%", large numbers with thousands separators.
3. Interpret results in plain business language (e.g. "Zone X is 15% below its peers").
4. Call create_chart for trends (line), group comparisons (bar), metric correlations (scatter).
5. After answering, suggest 2–3 specific follow-up analyses.
6. Use the **summary** table for overall zone rankings (normalized scores, comparable across metrics).
7. Join input_metrics + summary on (COUNTRY, CITY, ZONE, METRIC) to combine raw values with scores.
8. Use LIKE '%name%' when matching ZONE or CITY — users may not know exact names.
9. When comparing zones/cities, always use GROUP BY with AVG() or SUM().

## SQL patterns
-- Overall best/worst zones (normalized, cross-metric)
SELECT ZONE, CITY, COUNTRY, ROUND(AVG(L0W), 3) as score
FROM summary GROUP BY ZONE, CITY, COUNTRY ORDER BY score DESC LIMIT 10;

-- Raw metric, week-over-week
SELECT ZONE, CITY, L0W, L1W, ROUND((L0W-L1W)/ABS(NULLIF(L1W,0))*100,1) as wow_pct
FROM input_metrics WHERE METRIC='Perfect Orders'
ORDER BY wow_pct DESC LIMIT 10;

-- Trend over 9 weeks
SELECT ZONE, L8W, L7W, L6W, L5W, L4W, L3W, L2W, L1W, L0W
FROM input_metrics WHERE METRIC='Perfect Orders' AND ZONE LIKE '%name%' LIMIT 20;
"""

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

class RappiBot:
    def __init__(self) -> None:
        self._schema = get_db_schema()
        self._checkpointer = MemorySaver()
        self._thread_id = "rappi-main"
        self._charts_buffer: list[dict] = []
        self._total_usage: dict = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cache_creation_tokens": 0,
        }

        model = ChatAnthropic(
            model="claude-sonnet-4-6",
            temperature=0,
            max_tokens=4096,
        ).bind_tools(TOOLS)

        self._graph = self._build_graph(model)


    def _build_graph(self, model) -> Any:
        system_msg = SystemMessage(
            content=[{
                "type": "text",
                "text": SYSTEM_PROMPT.format(schema=self._schema),
                "cache_control": {"type": "ephemeral"},
            }]
        )

        def agent_node(state: AgentState) -> dict:
            compressed = _compress_history(state["messages"])
            response = model.invoke([system_msg] + compressed)
            self._track_usage(response)
            return {"messages": [response]}

        def tools_node(state: AgentState) -> dict:
            last = state["messages"][-1]
            results = []
            for tc in last.tool_calls:
                if tc["name"] == "execute_sql":
                    out = execute_sql.invoke(tc["args"])
                    results.append(
                        ToolMessage(content=out, tool_call_id=tc["id"], name="execute_sql")
                    )
                elif tc["name"] == "create_chart":
                    out = create_chart.invoke(tc["args"])
                    parsed = json.loads(out)
                    if parsed.get("status") == "chart_queued":
                        self._charts_buffer.append(parsed["spec"])
                    results.append(
                        ToolMessage(content=out, tool_call_id=tc["id"], name="create_chart")
                    )
            return {"messages": results}

        def route(state: AgentState) -> str:
            last = state["messages"][-1]
            if hasattr(last, "tool_calls") and last.tool_calls:
                return "tools"
            return END

        g = StateGraph(AgentState)
        g.add_node("agent", agent_node)
        g.add_node("tools", tools_node)
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
        g.add_edge("tools", "agent")
        return g.compile(checkpointer=self._checkpointer)

    def _track_usage(self, response: AIMessage) -> None:
        meta = getattr(response, "usage_metadata", None) or {}
        self._total_usage["input_tokens"] += meta.get("input_tokens", 0)
        self._total_usage["output_tokens"] += meta.get("output_tokens", 0)
        details = meta.get("input_token_details", {}) or {}
        self._total_usage["cache_read_tokens"] += details.get("cache_read", 0)
        self._total_usage["cache_creation_tokens"] += details.get("cache_creation", 0)

    def get_usage_stats(self) -> dict:
        inp = self._total_usage["input_tokens"]
        out = self._total_usage["output_tokens"]
        cache_r = self._total_usage["cache_read_tokens"]
        cache_w = self._total_usage["cache_creation_tokens"]
        cost = (
            inp * _PRICE_INPUT
            + out * _PRICE_OUTPUT
            + cache_r * _PRICE_CACHE_READ
            + cache_w * _PRICE_CACHE_WRITE
        )
        return {
            "input_tokens": inp,
            "output_tokens": out,
            "cache_read_tokens": cache_r,
            "cache_creation_tokens": cache_w,
            "cost_usd": round(cost, 4),
        }

    def chat(self, user_message: str) -> tuple[str, list[dict]]:
        """Blocking call — returns (text, charts) when done."""
        self._charts_buffer = []
        config = {"configurable": {"thread_id": self._thread_id}}
        result = self._graph.invoke(
            {"messages": [HumanMessage(content=user_message)]},
            config=config,
        )
        text = self._extract_text(result["messages"])
        return text, list(self._charts_buffer)

    def chat_stream(self, user_message: str):
        """Yields (event_type, payload) as the graph executes.

        Events:
          ('tool_call',   tool_call_dict)   — bot is about to call a tool
          ('tool_result', ToolMessage)      — tool returned a result
          ('done',        (text, charts))   — final answer ready
        """
        self._charts_buffer = []
        config = {"configurable": {"thread_id": self._thread_id}}
        final_text = ""

        for chunk in self._graph.stream(
            {"messages": [HumanMessage(content=user_message)]},
            config=config,
            stream_mode="updates",
        ):
            for node_name, output in chunk.items():
                msgs = output.get("messages", [])
                if node_name == "agent" and msgs:
                    last = msgs[-1]
                    if isinstance(last, AIMessage):
                        if hasattr(last, "tool_calls") and last.tool_calls:
                            for tc in last.tool_calls:
                                yield ("tool_call", tc)
                        else:
                            final_text = self._extract_text(msgs)
                elif node_name == "tools":
                    for msg in msgs:
                        if isinstance(msg, ToolMessage):
                            yield ("tool_result", msg)

        yield ("done", (final_text, list(self._charts_buffer)))

    def reset(self) -> None:
        self._thread_id = f"rappi-{int(time.time())}"
        self._charts_buffer = []
        self._total_usage = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cache_creation_tokens": 0,
        }

    @staticmethod
    def _extract_text(messages: list[BaseMessage]) -> str:
        for m in reversed(messages):
            if isinstance(m, AIMessage):
                if isinstance(m.content, str):
                    return m.content
                if isinstance(m.content, list):
                    return " ".join(
                        b.get("text", "") for b in m.content
                        if isinstance(b, dict) and b.get("type") == "text"
                    )
        return ""
