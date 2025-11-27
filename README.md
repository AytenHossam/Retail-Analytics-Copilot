## Retail Analytics Copilot

### Overview
Local hybrid agent that blends TF-IDF document retrieval, SQLite analytics over Northwind, and Phi-3.5-mini (via Ollama) inside a LangGraph workflow. Answers always include typed outputs, SQL (when used), citations covering both doc chunks and database tables, and a confidence score. DSPy’s BootstrapFewShot optimized the router module; the trained program lives in `agent/router_program.pkl` along with accuracy metrics from the train/dev split.

### Architecture
- `agent/graph_hybrid.py`: LangGraph with router → retriever → planner → NL→SQL → SQL executor → synthesizer → validator, plus checkpointing and repair loops.
- `agent/rag/retrieval.py`: TF-IDF chunker with IDs like `marketing_calendar::chunk1` for precise citations.
- `agent/tools/sqlite_tool.py`: Safe DB wrapper and schema helper (includes lowercase views for orders/order_items/etc.).
- `agent/dspy_signatures.py`: DSPy signatures, Ollama LM wrapper, router training CLI, and fallback logic for SQL/synthesis.
- Deterministic SQL templates cover common patterns (top categories, revenue lists, AOV, gross margin) when DSPy can’t produce executable statements.

### Assumptions & Notes
- Marketing campaigns reference 1997, but the SQLite dump has 2012–2023 dates, so date filters use `strftime('%m-%d', OrderDate)` to emulate the same windows.
- KPI definitions follow `docs/kpi_definitions.md` (e.g., CostOfGoods = 0.7 × UnitPrice when absent).
- Citations must list both doc chunk IDs and every DB table touched.
- If SQL returns zero rows or errors, the graph retries with the template query before surfacing a structured failure.

### Run & Test
1. **Install deps & start Ollama**
   ```bash
   pip install -r requirements.txt
   ollama pull phi3.5:3.8b-mini-instruct-q4_K_M
   ollama serve  # keep running in another terminal
   ```
2. **Single question**
   ```bash
   python run_agent_hybrid.py \
     --question "According to the product policy, what is the return window?" \
     --format-hint int
   ```
3. **Batch evaluation**
   ```bash
   python run_agent_hybrid.py \
     --batch sample_questions_hybrid_eval.jsonl \
     --out outputs_hybrid.jsonl
   ```
   Inspect each JSON line: `final_answer` should match the format hint, `sql` shows the executed query (empty for RAG-only), and `citations` list doc chunks plus tables.

### Status
- `data/northwind.sqlite` already contains the required views (
  `orders`, `order_items`, `products`, `customers`, `categories`).
- Router optimized via BootstrapFewShot (see `agent/router_metrics.json`).
- Deterministic SQL templates validated for the evaluation prompts (campaign windows, AOV, top revenue products, gross margin by customer).
