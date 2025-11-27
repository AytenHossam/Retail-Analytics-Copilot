
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace
import re
from typing import Dict, List, Optional, Sequence

import dspy
from dspy import settings
from dspy.clients.base_lm import BaseLM
from dspy.primitives.prediction import Prediction
from dspy.teleprompt.bootstrap import BootstrapFewShot
from dspy.utils.exceptions import AdapterParseError
from ollama import Client

ROUTE_LABELS = {"rag", "sql", "hybrid"}
DEFAULT_MODEL = os.getenv("RETAIL_LLM_MODEL", "phi3.5:3.8b-mini-instruct-q4_K_M")
ROUTER_DATA_PATH = Path(__file__).with_name("router_training_data.json")
ROUTER_PROGRAM_PATH = Path(__file__).with_name("router_program.pkl")
ROUTER_METRICS_PATH = Path(__file__).with_name("router_metrics.json")


class OllamaLM(BaseLM):

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        host: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 192,
    ) -> None:
        super().__init__(model=model, model_type="chat", temperature=temperature, max_tokens=max_tokens)
        self.client = Client(host=host) if host else Client()

    def forward(self, prompt=None, messages=None, **kwargs):
        if messages is None:
            if prompt is None:
                raise ValueError("prompt or messages must be provided")
            messages = [{"role": "user", "content": prompt}]
        merged_options = {
            "temperature": kwargs.get("temperature", self.kwargs.get("temperature", 0.2)),
            "num_predict": kwargs.get("max_tokens", self.kwargs.get("max_tokens", 192)),
        }
        response = self.client.chat(model=self.model, messages=messages, options=merged_options)
        content = getattr(response.message, "content", None)
        if content is None and isinstance(response, dict):
            content = response["message"]["content"]
        choice = SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=getattr(response, "done_reason", "stop"))
        usage = {
            "prompt_tokens": getattr(response, "prompt_eval_count", 0),
            "completion_tokens": getattr(response, "eval_count", 0),
            "total_tokens": getattr(response, "prompt_eval_count", 0) + getattr(response, "eval_count", 0),
        }
        return SimpleNamespace(choices=[choice], usage=usage, model=self.model)


_LM_SINGLETON: Optional[OllamaLM] = None


def ensure_lm(model_name: Optional[str] = None) -> OllamaLM:
    global _LM_SINGLETON
    model_to_use = model_name or DEFAULT_MODEL
    if _LM_SINGLETON is None or _LM_SINGLETON.model != model_to_use:
        _LM_SINGLETON = OllamaLM(model=model_to_use)
    if settings.lm is None or settings.lm.model != _LM_SINGLETON.model:
        settings.configure(lm=_LM_SINGLETON)
    return _LM_SINGLETON


def _call_freeform_lm(prompt: str) -> str:
    lm = ensure_lm()
    outputs = lm(prompt=prompt)
    if isinstance(outputs, list) and outputs:
        first = outputs[0]
        if isinstance(first, str):
            return first.strip()
        if isinstance(first, dict):
            return str(first.get("text") or first.get("output") or "").strip()
    if isinstance(outputs, str):
        return outputs.strip()
    return str(outputs).strip()


def _extract_label(text: str) -> str:
    match = re.search(r"(rag|sql|hybrid)", text.lower())
    return match.group(1) if match else "hybrid"


def _extract_field(text: str, field: str) -> Optional[str]:
    pattern = re.compile(rf"{field}\s*[:\-]\s*(.+)", re.IGNORECASE)
    match = pattern.search(text)
    if match:
        return match.group(1).strip().strip("`").strip()
    return None


def _extract_sql(text: str) -> str:
    candidate = _extract_field(text, "sql_query") or ""
    search_space = candidate or text
    select_match = re.search(r"(SELECT[\s\S]+)", search_space, re.IGNORECASE)
    if select_match:
        sql = select_match.group(1).strip()
        sql = sql.rstrip("`").strip()
        return sql
    return candidate.strip()


class RouterSignature(dspy.Signature):
    """Decide whether a query is rag, sql, or hybrid."""

    question = dspy.InputField(desc="Retail analytics question.")
    format_hint = dspy.InputField(desc="Requested answer format.")
    routing_label = dspy.OutputField(desc="One of: rag | sql | hybrid.")


class NL2SQLSignature(dspy.Signature):
    """Translate planner notes into SQL query."""

    question = dspy.InputField()
    planner_notes = dspy.InputField(desc="Structured constraints (dates, filters, metrics).")
    schema_info = dspy.InputField(desc="Key tables and columns.")
    sql_query = dspy.OutputField(desc="Single SELECT statement with necessary joins.")


class SynthesizerSignature(dspy.Signature):

    question = dspy.InputField()
    format_hint = dspy.InputField()
    retrieved_context = dspy.InputField(desc="Relevant doc snippets.")
    sql_result_json = dspy.InputField(desc="Rows returned from SQLite (JSON).")
    guidance = dspy.InputField(desc="Instructions such as KPI formulas or policies.")
    final_answer = dspy.OutputField(desc="Answer matching format_hint exactly.")
    explanation = dspy.OutputField(desc="<= 2 sentences summarizing reasoning.")


ROUTER_PROMPT = """Classify each retail question as exactly one of:
- rag: answer purely from docs (policy, calendar, KPI).
- sql: answer purely from database analytics.
- hybrid: must combine docs + SQL.

Answer with a single line in the format:
routing_label: rag|sql|hybrid"""


SQL_PROMPT = """Write a single SQLite SELECT that answers the question.
Rules:
- Use orders, order_items, products, customers views.
- Join on keys (orders.OrderID = order_items.OrderID, order_items.ProductID = products.ProductID, orders.CustomerID = customers.CustomerID).
- Apply date filters using OrderDate BETWEEN <start> AND <end>.
- Use SUM(UnitPrice * Quantity * (1 - Discount)) for revenue.
- Return aggregated results with clear aliases.

Respond with:
reasoning: <short plan>
sql_query: SELECT ..."""


SYNTH_PROMPT = """You summarize retail analytics answers.
- Always follow the format_hint exactly (valid JSON for objects/lists).
- Round floats to 2 decimals unless int requested.
- Cite doc chunk IDs and DB tables explicitly in final wording.
- Keep explanation <= 2 short sentences.

Respond with:
reasoning: <brief notes>
final_answer: <matches format_hint exactly>
explanation: <<=2 sentences>"""


class RouterProgram(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cot = dspy.ChainOfThought(RouterSignature, instructions=ROUTER_PROMPT)

    def forward(self, question: str, format_hint: str = "") -> Prediction:
        try:
            prediction = self.cot(question=question, format_hint=format_hint)
            label = (prediction.routing_label or "").strip().lower()
        except AdapterParseError:
            raw = _call_freeform_lm(
                f"{ROUTER_PROMPT}\nQuestion: {question}\nFormat hint: {format_hint}\nAnswer:"
            )
            label = _extract_label(raw)
        if label not in ROUTE_LABELS:
            label = "hybrid"
        return Prediction(routing_label=label)


class NL2SQLProgram(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cot = dspy.ChainOfThought(NL2SQLSignature, instructions=SQL_PROMPT)

    def forward(self, question: str, planner_notes: str, schema_info: str) -> Prediction:
        try:
            prediction = self.cot(question=question, planner_notes=planner_notes, schema_info=schema_info)
            sql = (prediction.sql_query or "").strip()
        except AdapterParseError:
            prompt = (
                f"{SQL_PROMPT}\nQuestion: {question}\nPlanner notes:\n{planner_notes}\nSchema info:\n{schema_info}\nAnswer:"
            )
            raw = _call_freeform_lm(prompt)
            sql = _extract_sql(raw)
        return Prediction(sql_query=sql)


class SynthesizerProgram(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cot = dspy.ChainOfThought(SynthesizerSignature, instructions=SYNTH_PROMPT)

    def forward(
        self,
        question: str,
        format_hint: str,
        retrieved_context: str,
        sql_result_json: str,
        guidance: str,
    ) -> Prediction:
        try:
            prediction = self.cot(
                question=question,
                format_hint=format_hint,
                retrieved_context=retrieved_context,
                sql_result_json=sql_result_json,
                guidance=guidance,
            )
            final_answer = prediction.final_answer
            explanation = prediction.explanation
        except AdapterParseError:
            prompt = (
                f"{SYNTH_PROMPT}\nQuestion: {question}\nFormat hint: {format_hint}\n"
                f"Retrieved context:\n{retrieved_context}\nSQL result:\n{sql_result_json}\nGuidance:\n{guidance}\nAnswer:"
            )
            raw = _call_freeform_lm(prompt)
            final_answer = _extract_field(raw, "final_answer") or raw.strip()
            explanation = _extract_field(raw, "explanation") or ""
        return Prediction(
            final_answer=final_answer,
            explanation=explanation,
        )


def load_router_dataset(path: Path = ROUTER_DATA_PATH) -> List[Dict[str, str]]:
    data = json.loads(path.read_text())
    return data


def _to_examples(items: Sequence[Dict[str, str]]) -> List[dspy.Example]:
    examples = []
    for row in items:
        ex = dspy.Example(
            question=row["question"],
            format_hint=row.get("format_hint", ""),
            routing_label=row["label"],
        )
        ex = ex.with_inputs("question", "format_hint")
        examples.append(ex)
    return examples


def evaluate_router(module: RouterProgram, dataset: Sequence[Dict[str, str]]) -> float:
    ensure_lm()
    correct = 0
    for row in dataset:
        pred = module(question=row["question"], format_hint=row.get("format_hint", ""))
        label = (pred.routing_label or "").strip().lower()
        if label == row["label"]:
            correct += 1
    return correct / max(len(dataset), 1)


def train_router(model_name: Optional[str] = None, seed: int = 42) -> Dict[str, float]:
    ensure_lm(model_name)
    data = load_router_dataset()
    rng = random.Random(seed)
    rng.shuffle(data)
    split = int(0.75 * len(data))
    train_rows = data[:split]
    dev_rows = data[split:]

    base_module = RouterProgram()
    before = evaluate_router(base_module, dev_rows)

    train_examples = _to_examples(train_rows)
    teleprompter = BootstrapFewShot(metric=lambda ex, pred, _: (pred.routing_label or "").strip().lower() == ex.routing_label, max_bootstrapped_demos=6, max_labeled_demos=18)
    compiled = teleprompter.compile(student=base_module, trainset=train_examples)

    after = evaluate_router(compiled, dev_rows)
    ROUTER_PROGRAM_PATH.parent.mkdir(parents=True, exist_ok=True)
    compiled.save(ROUTER_PROGRAM_PATH)

    metrics = {
        "model": compiled.__class__.__name__,
        "train_size": len(train_rows),
        "dev_size": len(dev_rows),
        "before_accuracy": round(before, 3),
        "after_accuracy": round(after, 3),
        "delta": round(after - before, 3),
        "lm": ensure_lm().model,
    }
    ROUTER_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    ROUTER_METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return metrics


def load_trained_router() -> RouterProgram:
    router = RouterProgram()
    if ROUTER_PROGRAM_PATH.exists():
        router.load(ROUTER_PROGRAM_PATH)
    return router


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DSPy helper utilities.")
    parser.add_argument("--train-router", action="store_true", help="Run BootstrapFewShot on the router signature.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Override Ollama model name.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.train_router:
        metrics = train_router(model_name=args.model)
        print(json.dumps(metrics, indent=2))
    else:
        print("Nothing to do. Pass --train-router to optimize the router.")


if __name__ == "__main__":
    main()

