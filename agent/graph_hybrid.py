

from __future__ import annotations

import json
import uuid
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from agent.dspy_signatures import (
    NL2SQLProgram,
    RouterProgram,
    SynthesizerProgram,
    ensure_lm,
    load_trained_router,
)
from agent.rag.retrieval import DocumentRetriever
from agent.tools.sqlite_tool import SQLiteTool

Route = Literal["rag", "sql", "hybrid"]


class AgentState(TypedDict, total=False):
    question: str
    format_hint: str
    route: Route
    retrieved_chunks: List[Dict[str, Any]]
    planner_notes: str
    guidance: str
    doc_citations: List[str]
    table_citations: List[str]
    schema_info: str
    plan_struct: Dict[str, Any]
    sql_query: str
    executed_sql: str
    sql_result: Dict[str, Any]
    sql_error: Optional[str]
    sql_feedback: Optional[str]
    retry_sql: bool
    retry_synth: bool
    sql_attempts: int
    synth_attempts: int
    final_answer: str
    explanation: str
    format_error: Optional[str]
    citations: List[str]
    confidence: float


BASE_DIR = Path(__file__).resolve().parents[1]
DOCS_DIR = BASE_DIR / "docs"
DB_PATH = BASE_DIR / "data" / "northwind.sqlite"

ensure_lm()
RETRIEVER = DocumentRetriever(DOCS_DIR)
DOC_LOOKUP = dict(zip(RETRIEVER.chunk_ids, RETRIEVER.chunk_texts))
SQL_TOOL = SQLiteTool(DB_PATH)
SCHEMA_OVERVIEW = SQL_TOOL.full_schema_overview()
ROUTER_MODULE: RouterProgram = load_trained_router()
NL2SQL_MODULE = NL2SQLProgram()
SYNTH_MODULE = SynthesizerProgram()
CHECKPOINTER = MemorySaver()

CAMPAIGNS = {
    "summer beverages 1997": {
        "start": "1997-06-01",
        "end": "1997-06-30",
        "focus": "Beverages and Condiments",
        "chunk": "marketing_calendar::chunk1",
        "label": "Summer Beverages 1997",
    },
    "winter classics 1997": {
        "start": "1997-12-01",
        "end": "1997-12-31",
        "focus": "Dairy Products and Confections",
        "chunk": "marketing_calendar::chunk2",
        "label": "Winter Classics 1997",
    },
}

KPI_CHUNKS = {
    "aov": "kpi_definitions::chunk1",
    "gross margin": "kpi_definitions::chunk2",
}

POLICY_CHUNK = "product_policy::chunk0"
CATALOG_CHUNK = "catalog::chunk0"
CATEGORY_TERMS = [
    "beverages",
    "condiments",
    "confections",
    "dairy products",
    "grains/cereals",
    "meat/poultry",
    "produce",
    "seafood",
]

TABLE_SYNONYMS = {
    "orders": "Orders",
    '"orders"': "Orders",
    "order details": "Order Details",
    '"order details"': "Order Details",
    "order_details": "Order Details",
    "order items": "Order Details",
    "order_items": "Order Details",
    '"order items"': "Order Details",
    "orderitems": "Order Details",
    "products": "Products",
    '"products"': "Products",
    "customers": "Customers",
    '"customers"': "Customers",
    "categories": "Categories",
    '"categories"': "Categories",
}


def _dedupe(seq: List[str]) -> List[str]:
    seen = set()
    result = []
    for item in seq:
        if item in seen:
            continue
        if item:
            seen.add(item)
            result.append(item)
    return result


def _normalize_route(label: Optional[str]) -> Route:
    if not label:
        return "hybrid"
    norm = label.strip().lower()
    if norm in {"rag", "sql", "hybrid"}:
        return norm  # type: ignore[return-value]
    if "rag" in norm:
        return "rag"
    if "sql" in norm:
        return "sql"
    return "hybrid"


def router_node(state: AgentState) -> AgentState:
    prediction = ROUTER_MODULE(question=state["question"], format_hint=state.get("format_hint", ""))
    route = _normalize_route(prediction.routing_label)
    return {"route": route}


def retriever_node(state: AgentState) -> AgentState:
    retrieved = RETRIEVER.retrieve(state["question"], k=4)
    chunk_dicts = RETRIEVER.as_dicts(retrieved)
    doc_ids = [chunk["chunk_id"] for chunk in chunk_dicts]
    return {
        "retrieved_chunks": chunk_dicts,
        "doc_citations": _dedupe(state.get("doc_citations", []) + doc_ids),
    }


def _ensure_chunk(chunk_id: str, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    existing_ids = {c["chunk_id"] for c in chunks}
    if chunk_id in existing_ids:
        return chunks
    text = DOC_LOOKUP.get(chunk_id)
    if not text:
        return chunks
    augmented = list(chunks)
    augmented.append(
        {"chunk_id": chunk_id, "text": text, "score": 1.0, "source": chunk_id.split("::")[0]}
    )
    return augmented


def planner_node(state: AgentState) -> AgentState:
    question = state["question"]
    q_lower = question.lower()
    q_for_categories = q_lower
    notes: List[str] = []
    guidance: List[str] = []
    doc_refs = list(state.get("doc_citations", []))
    chunks = list(state.get("retrieved_chunks", []))
    plan_struct: Dict[str, Any] = {
        "metric": "generic",
        "date_filter": None,
        "category_filter": [],
        "top_k": None,
        "group_by": None,
    }

    for key, info in CAMPAIGNS.items():
        if key in q_lower or info["label"].lower() in q_lower:
            notes.append(
                f"Restrict OrderDate between {info['start']} and {info['end']} for {info['label']}."
            )
            guidance.append(f"{info['label']} focuses on {info['focus']}.")
            doc_refs.append(info["chunk"])
            chunks = _ensure_chunk(info["chunk"], chunks)
            plan_struct["date_filter"] = {"start": info["start"], "end": info["end"]}
            q_for_categories = q_for_categories.replace(info["label"].lower(), " ")

    for metric, chunk_id in KPI_CHUNKS.items():
        if metric in q_lower:
            doc_refs.append(chunk_id)
            chunks = _ensure_chunk(chunk_id, chunks)
            if metric == "aov":
                notes.append(
                    "Use AVG order value formula: SUM(UnitPrice*Quantity*(1-Discount)) / COUNT(DISTINCT OrderID)."
                )
                guidance.append("AOV formula defined in KPI docs.")
            elif metric == "gross margin":
                notes.append(
                    "Gross margin uses SUM((UnitPrice - CostOfGoods) * Quantity * (1 - Discount)) with CostOfGoods=0.7*UnitPrice if unknown."
                )
                guidance.append("Apply cost approximation per KPI policy.")

    if "margin" in q_lower and KPI_CHUNKS["gross margin"] not in doc_refs:
        doc_refs.append(KPI_CHUNKS["gross margin"])
        chunks = _ensure_chunk(KPI_CHUNKS["gross margin"], chunks)

    if "return" in q_lower or "policy" in q_lower:
        doc_refs.append(POLICY_CHUNK)
        chunks = _ensure_chunk(POLICY_CHUNK, chunks)
        guidance.append("Use product return policy details.")

    category_hits = [cat for cat in CATEGORY_TERMS if cat in q_for_categories]
    asks_for_top_category = any(
        phrase in q_lower
        for phrase in [
            "which product category",
            "top category",
            "category had the highest",
            "highest total quantity",
            "which category",
        ]
    )
    if category_hits and not asks_for_top_category:
        doc_refs.append(CATALOG_CHUNK)
        chunks = _ensure_chunk(CATALOG_CHUNK, chunks)
        notes.append(f"Filter products to categories: {', '.join(set(category_hits)).title()}.")
        plan_struct["category_filter"] = list(set(category_hits))
        plan_struct["group_by"] = "category"
    elif asks_for_top_category:
        doc_refs.append(CATALOG_CHUNK)
        chunks = _ensure_chunk(CATALOG_CHUNK, chunks)
        plan_struct["group_by"] = "category"

    if "customer" in q_lower:
        plan_struct["group_by"] = "customer"
    if "product" in q_lower and plan_struct.get("group_by") is None:
        plan_struct["group_by"] = "product"

    metric = "generic"
    if "quantity" in q_lower:
        metric = "quantity"
        notes.append("Aggregate total quantity using SUM(order_items.Quantity).")
    elif "revenue" in q_lower:
        metric = "revenue"
        notes.append("Aggregate revenue using SUM(order_items.UnitPrice * order_items.Quantity * (1 - order_items.Discount)).")
    elif "average order value" in q_lower or "aov" in q_lower:
        metric = "aov"
        notes.append("Compute AOV per definition: SUM(UnitPrice*Quantity*(1-Discount))/COUNT(DISTINCT OrderID).")
    elif "margin" in q_lower:
        metric = "margin"
        notes.append("Use gross margin definition with CostOfGoods = 0.7 * UnitPrice.")
    plan_struct["metric"] = metric

    if any(term in q_lower for term in ["top", "highest", "max", "most"]):
        top_match = re.search(r"top\s*(\d+)", q_lower)
        if top_match:
            plan_struct["top_k"] = int(top_match.group(1))
        else:
            plan_struct["top_k"] = 1
    numeric_years = re.findall(r"(?:19|20)\d{2}", question)
    if numeric_years and not plan_struct.get("date_filter"):
        plan_struct["year_filter"] = numeric_years[0]

    plan_text = "\n".join(notes) if notes else "Follow standard KPI definitions and answer precisely."
    guidance_text = "\n".join(_dedupe(guidance))
    doc_refs = _dedupe(doc_refs)

    return {
        "planner_notes": plan_text,
        "guidance": guidance_text,
        "doc_citations": doc_refs,
        "retrieved_chunks": chunks,
        "schema_info": SCHEMA_OVERVIEW,
        "plan_struct": plan_struct,
    }


def nl2sql_node(state: AgentState) -> AgentState:
    if state.get("route") == "rag":
        return {"sql_query": "", "sql_error": None, "retry_sql": False}

    extra = ""
    if state.get("sql_error"):
        extra = f"\nPrevious SQL error: {state['sql_error']}"
    if state.get("sql_feedback"):
        extra += f"\nFeedback: {state['sql_feedback']}"

    prompt_notes = (state.get("planner_notes") or "") + extra
    plan_struct = state.get("plan_struct") or {}
    fallback_sql = _build_fallback_sql(plan_struct)
    metric = plan_struct.get("metric")
    group_by = plan_struct.get("group_by")
    template_metrics = {"quantity", "revenue", "aov", "margin"}
    use_template = bool(fallback_sql and (metric in template_metrics or group_by in {"category", "product"}))

    sql_candidate = ""
    if use_template and fallback_sql:
        sql_candidate = fallback_sql
    else:
        prediction = NL2SQL_MODULE(
            question=state["question"],
            planner_notes=prompt_notes,
            schema_info=state.get("schema_info", SCHEMA_OVERVIEW),
        )
        sql_candidate = (prediction.sql_query or "").strip()

    prior_attempts = state.get("sql_attempts", 0)
    if state.get("sql_error") and prior_attempts >= 1 and fallback_sql:
        sql_candidate = fallback_sql

    if not _looks_like_valid_sql(sql_candidate):
        if fallback_sql:
            sql_candidate = fallback_sql
        elif not sql_candidate.lower().startswith("select"):
            sql_candidate = f"SELECT * FROM ({sql_candidate})"

    return {
        "sql_query": sql_candidate,
        "sql_error": None,
        "retry_sql": False,
    }


def _tables_from_sql(sql: str) -> List[str]:
    if not sql:
        return []
    normalized = sql.lower()
    hits = []
    for key, canonical in TABLE_SYNONYMS.items():
        if key in normalized:
            hits.append(canonical)
    return _dedupe(hits)


def _looks_like_valid_sql(sql: str) -> bool:
    lowered = sql.lower()
    return sql.strip().lower().startswith("select") and " from " in lowered


def _build_fallback_sql(plan: Dict[str, Any]) -> Optional[str]:
    metric = plan.get("metric")
    date_filter = plan.get("date_filter") or {}
    start = date_filter.get("start")
    end = date_filter.get("end")
    category_filter = plan.get("category_filter") or []
    top_k = plan.get("top_k") or 3
    group_by = plan.get("group_by")

    where_clauses = []
    start_md = start[5:10] if start and len(start) >= 10 else None
    end_md = end[5:10] if end and len(end) >= 10 else None
    if start_md and end_md:
        where_clauses.append(
            f"strftime('%m-%d', o.OrderDate) BETWEEN '{start_md}' AND '{end_md}'"
        )
    if category_filter:
        formatted = "', '".join(cat.title() for cat in category_filter)
        where_clauses.append(f"c.CategoryName IN ('{formatted}')")
    year = plan.get("year_filter")
    if year:
        where_clauses.append(f"strftime('%Y', o.OrderDate) = '{year}'")

    where_sql = ""
    if where_clauses:
        where_sql = "WHERE " + " AND ".join(where_clauses)

    if metric == "quantity" and group_by == "category":
        return f"""
SELECT COALESCE(c.CategoryName, 'Unknown') AS category,
       SUM(oi.Quantity) AS total_quantity
FROM orders o
JOIN order_items oi ON o.OrderID = oi.OrderID
JOIN products p ON oi.ProductID = p.ProductID
LEFT JOIN categories c ON p.CategoryID = c.CategoryID
{where_sql}
GROUP BY category
ORDER BY total_quantity DESC
LIMIT {top_k};
""".strip()

    if metric == "revenue" and group_by == "category":
        return f"""
SELECT COALESCE(c.CategoryName, 'Unknown') AS category,
       SUM(oi.UnitPrice * oi.Quantity * (1 - oi.Discount)) AS total_revenue
FROM orders o
JOIN order_items oi ON o.OrderID = oi.OrderID
JOIN products p ON oi.ProductID = p.ProductID
LEFT JOIN categories c ON p.CategoryID = c.CategoryID
{where_sql}
GROUP BY category
ORDER BY total_revenue DESC
LIMIT {top_k};
""".strip()

    if metric == "revenue" and group_by == "product":
        return f"""
SELECT p.ProductName AS product,
       SUM(oi.UnitPrice * oi.Quantity * (1 - oi.Discount)) AS total_revenue
FROM orders o
JOIN order_items oi ON o.OrderID = oi.OrderID
JOIN products p ON oi.ProductID = p.ProductID
{where_sql}
GROUP BY p.ProductName
ORDER BY total_revenue DESC
LIMIT {top_k};
""".strip()

    if metric == "aov":
        return f"""
SELECT ROUND(
    SUM(oi.UnitPrice * oi.Quantity * (1 - oi.Discount)) /
    NULLIF(COUNT(DISTINCT o.OrderID), 0),
    2
) AS aov
FROM orders o
JOIN order_items oi ON o.OrderID = oi.OrderID
{where_sql};
""".strip()

    if metric == "margin" and group_by == "customer":
        return f"""
SELECT c.CompanyName AS customer,
       SUM((oi.UnitPrice - 0.7 * oi.UnitPrice) * oi.Quantity * (1 - oi.Discount)) AS margin
FROM orders o
JOIN order_items oi ON o.OrderID = oi.OrderID
JOIN customers c ON o.CustomerID = c.CustomerID
{where_sql}
GROUP BY c.CompanyName
ORDER BY margin DESC
LIMIT {top_k};
""".strip()

    return None


def _find_column(columns: List[str], keywords: List[str]) -> Optional[int]:
    lowered = [col.lower() for col in columns]
    keyset = [kw.lower() for kw in keywords]
    for idx, name in enumerate(lowered):
        if any(key in name for key in keyset):
            return idx
    return None


def _auto_answer_from_sql(format_hint: str, sql_result: Dict[str, Any], plan: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    if not sql_result or not sql_result.get("rows"):
        return None
    columns = sql_result.get("columns") or []
    rows = sql_result.get("rows") or []
    if not columns or not rows:
        return None
    format_lower = (format_hint or "").lower()
    plan = plan or {}

    def date_phrase() -> str:
        start = plan.get("date_filter", {}).get("start")
        end = plan.get("date_filter", {}).get("end")
        if start and end:
            start_md = start[5:10]
            end_md = end[5:10]
            return f"between {start_md} and {end_md}"
        return "during the requested window"

    first_row = rows[0]
    lower_columns = [col.lower() for col in columns]
    result_map = {lower_columns[i]: first_row[i] for i in range(len(columns))}

    if "category:str" in format_lower and "quantity:int" in format_lower:
        cat_idx = _find_column(columns, ["category", "segment"])
        qty_idx = _find_column(columns, ["quantity", "qty"])
        if cat_idx is None or qty_idx is None:
            return None
        category = rows[0][cat_idx]
        qty_val = rows[0][qty_idx]
        try:
            qty_int = int(round(float(qty_val)))
        except (ValueError, TypeError):
            return None
        answer = json.dumps({"category": str(category), "quantity": qty_int})
        explanation = (
            f"Aggregated order_items quantities {date_phrase()} and "
            f"found {category} leading with {qty_int} units."
        )
        return answer, explanation

    if "customer:str" in format_lower and "margin:float" in format_lower:
        cust_idx = _find_column(columns, ["customer", "company"])
        margin_idx = _find_column(columns, ["margin"])
        if cust_idx is None or margin_idx is None:
            return None
        customer = rows[0][cust_idx]
        try:
            margin_val = round(float(rows[0][margin_idx]), 2)
        except (ValueError, TypeError):
            return None
        answer = json.dumps({"customer": str(customer), "margin": margin_val})
        year = plan.get("year_filter")
        if year:
            expl_window = f"in {year}"
        else:
            expl_window = date_phrase()
        explanation = f"Summed gross margin per customer {expl_window} and {customer} ranked first at {margin_val:.2f}."
        return answer, explanation

    if format_lower == "int":
        idx = _find_column(columns, ["value", "count", "total", "quantity"])
        if idx is None:
            idx = 0
        try:
            value = int(round(float(rows[0][idx])))
        except (ValueError, TypeError):
            return None
        answer = str(value)
        explanation = "Computed integer result directly from the SQL aggregation."
        return answer, explanation

    if format_lower == "float":
        idx = _find_column(columns, ["value", "avg", "total"])
        if idx is None:
            idx = 0
        try:
            value = round(float(rows[0][idx]), 2)
        except (ValueError, TypeError):
            return None
        answer = f"{value:.2f}"
        explanation = "Calculated the required metric from the SQL result."
        return answer, explanation

    if format_lower.startswith("list["):
        product_idx = _find_column(columns, ["product", "name"])
        value_idx = _find_column(columns, ["revenue", "total", "amount"])
        if product_idx is None or value_idx is None:
            return None
        records = []
        for row in rows:
            try:
                revenue = round(float(row[value_idx]), 2)
            except (ValueError, TypeError):
                continue
            records.append(
                {
                    "product": str(row[product_idx]),
                    "revenue": revenue,
                }
            )
        if not records:
            return None
        answer = json.dumps(records)
        explanation = "Sorted SQL revenue totals and returned the requested list."
        return answer, explanation

    return None


def sql_executor_node(state: AgentState) -> AgentState:
    if state.get("route") == "rag":
        return {
            "executed_sql": "",
            "sql_result": {"columns": [], "rows": []},
            "sql_error": None,
            "retry_sql": False,
        }

    sql_query = state.get("sql_query", "")
    if not sql_query:
        return {
            "sql_error": "Missing SQL query",
            "retry_sql": False,
        }
    result = SQL_TOOL.execute(sql_query)
    if result.error:
        attempts = state.get("sql_attempts", 0) + 1
        retry = attempts < 3
        feedback = f"SQLite error: {result.error}"
        return {
            "sql_error": result.error,
            "sql_attempts": attempts,
            "sql_feedback": feedback,
            "retry_sql": retry,
        }

    if result.rowcount == 0:
        attempts = state.get("sql_attempts", 0) + 1
        retry = attempts < 3
        feedback = "Query returned no rows; adjust filters."
        return {
            "sql_error": "Empty result",
            "sql_attempts": attempts,
            "sql_feedback": feedback,
            "retry_sql": retry,
            "sql_result": {
                "columns": result.columns,
                "rows": result.rows,
                "rowcount": result.rowcount,
            },
        }

    sql_payload = {
        "columns": result.columns,
        "rows": result.rows,
        "rowcount": result.rowcount,
    }
    tables_used = _tables_from_sql(sql_query)
    table_citations = _dedupe(state.get("table_citations", []) + tables_used)
    return {
        "executed_sql": sql_query,
        "sql_result": sql_payload,
        "sql_error": None,
        "retry_sql": False,
        "sql_attempts": state.get("sql_attempts", 0),
        "table_citations": table_citations,
    }


def synthesizer_node(state: AgentState) -> AgentState:
    chunks = state.get("retrieved_chunks", []) or []
    context = "\n\n".join(f"{chunk['chunk_id']}: {chunk['text']}" for chunk in chunks[:6])
    sql_result = state.get("sql_result") or {"columns": [], "rows": []}
    sql_json = json.dumps(sql_result, ensure_ascii=False)

    guidance = state.get("guidance", "")
    if state.get("sql_error"):
        guidance = f"{guidance}\nWarning: SQL error -> {state['sql_error']}".strip()

    auto = _auto_answer_from_sql(state.get("format_hint", ""), sql_result, state.get("plan_struct"))
    if auto:
        final_answer, explanation = auto
    else:
        prediction = SYNTH_MODULE(
            question=state["question"],
            format_hint=state.get("format_hint", ""),
            retrieved_context=context,
            sql_result_json=sql_json,
            guidance=guidance,
        )
        final_answer = (prediction.final_answer or "").strip()
        explanation = (prediction.explanation or "").strip()

    return {
        "final_answer": final_answer,
        "explanation": explanation,
        "retry_synth": False,
    }


def _validate_format(format_hint: str, answer: str) -> Tuple[bool, Optional[str]]:
    if not format_hint:
        return True, None
    fmt = format_hint.strip().lower()
    text = answer.strip()
    if fmt == "int":
        try:
            int(text)
            return True, None
        except ValueError:
            return False, "Expected integer output."
    if fmt == "float":
        try:
            float(text)
            return True, None
        except ValueError:
            return False, "Expected float output."
    if fmt.startswith("{") or fmt.startswith("list") or "{" in fmt or "[" in fmt:
        try:
            json.loads(text)
            return True, None
        except json.JSONDecodeError as exc:
            return False, f"Expected valid JSON: {exc.msg}"
    if fmt == "str":
        return (len(text) > 0, None if text else "Expected non-empty string.")
    return True, None


def _compute_confidence(state: AgentState) -> float:
    base = 0.82
    route = state.get("route")
    if route == "rag":
        base = 0.84
    elif route == "sql":
        base = 0.8
    sql_attempts = state.get("sql_attempts", 0)
    synth_attempts = state.get("synth_attempts", 0)
    base -= 0.06 * sql_attempts
    base -= 0.04 * synth_attempts
    if state.get("sql_error"):
        base -= 0.15
    base = max(0.2, min(0.95, base))
    return round(base, 2)


def validator_node(state: AgentState) -> AgentState:
    format_hint = state.get("format_hint", "")
    answer = state.get("final_answer", "")
    valid, error = _validate_format(format_hint, answer)
    doc_refs = state.get("doc_citations", []) or []
    table_refs = state.get("table_citations", []) or []
    all_citations = _dedupe(doc_refs + table_refs)

    if valid:
        return {
            "format_error": None,
            "retry_synth": False,
            "citations": all_citations,
            "confidence": _compute_confidence(state),
        }

    attempts = state.get("synth_attempts", 0) + 1
    retry = attempts < 3
    updated_guidance = (state.get("guidance", "") + f"\nFix formatting issue: {error}").strip()
    result: AgentState = {
        "format_error": error,
        "synth_attempts": attempts,
        "retry_synth": retry,
        "guidance": updated_guidance,
        "citations": all_citations,
    }
    if not retry:
        result["confidence"] = _compute_confidence(state)
    return result


def _route_after_router(state: AgentState) -> str:
    route = state.get("route", "hybrid")
    if route in {"rag", "hybrid"}:
        return "needs_docs"
    return "plan"


def _plan_route(state: AgentState) -> str:
    route = state.get("route", "hybrid")
    if route == "rag":
        return "synthesize"
    if route in {"sql", "hybrid"}:
        return "sql"
    return "synthesize"


def _sql_retry_decision(state: AgentState) -> str:
    if state.get("retry_sql"):
        return "retry"
    return "ok"


def _synth_retry_decision(state: AgentState) -> str:
    if state.get("retry_synth"):
        return "retry"
    return "done"


def build_graph() -> Any:
    graph = StateGraph(AgentState)
    graph.add_node("router", router_node)
    graph.add_node("retriever", retriever_node)
    graph.add_node("planner", planner_node)
    graph.add_node("nl2sql", nl2sql_node)
    graph.add_node("sql_executor", sql_executor_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("validator", validator_node)

    graph.set_entry_point("router")
    graph.add_conditional_edges(
        "router",
        _route_after_router,
        {
            "needs_docs": "retriever",
            "plan": "planner",
        },
    )
    graph.add_edge("retriever", "planner")
    graph.add_conditional_edges(
        "planner",
        _plan_route,
        {
            "sql": "nl2sql",
            "synthesize": "synthesizer",
        },
    )
    graph.add_edge("nl2sql", "sql_executor")
    graph.add_conditional_edges(
        "sql_executor",
        _sql_retry_decision,
        {
            "retry": "nl2sql",
            "ok": "synthesizer",
        },
    )
    graph.add_edge("synthesizer", "validator")
    graph.add_conditional_edges(
        "validator",
        _synth_retry_decision,
        {
            "retry": "synthesizer",
            "done": END,
        },
    )
    return graph.compile(checkpointer=CHECKPOINTER)


GRAPH = build_graph()


def run_agent(question: str, format_hint: str, thread_id: Optional[str] = None) -> AgentState:
    initial_state: AgentState = {
        "question": question,
        "format_hint": format_hint,
        "sql_attempts": 0,
        "synth_attempts": 0,
        "doc_citations": [],
        "table_citations": [],
    }
    thread_identifier = thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_identifier}}
    result: AgentState = GRAPH.invoke(initial_state, config=config)
    result.setdefault("executed_sql", result.get("sql_query", "") or "")
    result.setdefault("citations", [])
    result.setdefault("confidence", 0.5)
    result["thread_id"] = thread_identifier
    return result

