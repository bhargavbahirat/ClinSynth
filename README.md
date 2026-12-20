# ClinSynth

**ClinSynth** is a multi-agent **Google Gemini Clinical, Medical & Schema-Adaptive Synthetic Data Generation** platform written in **Python 3.11+** (`google-genai`, `langgraph`, `pydantic`, `pandas`, `pytest`) with two interchangeable frontend options:

1. **Option A — React 19 UI + Python FastAPI Backend** (`fastapi_server.py` + `src/`)
2. **Option B — Standalone Python Streamlit Console** (`streamlit_app.py` on port `8501`)

## Multi-Agent Architecture (`agentic_clinical/`)

- **`agentic_clinical/domains.py`**: Frozen `DomainConfig`, `ColumnSpec`, and `VariationDimension` dataclasses registering `clinical_ae_augmentation`.
- **`agentic_clinical/seed_generator.py`**: Deterministic 30-row fictional seed generator (`seed=42`) preserved under `data/original/clinical_ae_seed_30.csv` + CSV upload schema validator.
- **`agentic_clinical/llm_client.py`**: Pure Google Gemini `LLMClient` (`google-genai`) with Pydantic v2 structured output (`GeneratedClinicalFields`, `JudgeScoreOutput`), bounded retries, exponential backoff, timeouts, partial-failure reporting, and 400/600 call `BudgetTracker`.
- **`agentic_clinical/validation.py` & `evaluation.py`**: Rule validation (`pass`/`warn`/`fail`), trigram Jaccard diversity (cap 120), exact/near duplicates (threshold 0.75, cap 300), categorical drift, and variation coverage.
- **`agentic_clinical/agents.py`**: LangGraph `StateGraph` inside `create_deep_agent()` orchestrating the **Supervisor** (`read_user_feedback`, `write_todos`, `task`, `save_run_report`) and three specialist sub-agents (`profiler`, `generation_runner`, `qa_evaluator`) with code-enforced `MAX_REFINEMENT_ITERATIONS = 2`.
- **`agentic_clinical/runtime_store.py`**: Live state store (`RUNS`, `LATEST_RUN_ID`, `LAST_ARTIFACTS`), Server-Sent Events pub/sub, and **Multi-Agent Workflow & Call Trace Graphviz `.dot` builder** persisted to `runtime/logs/*.dot`.

## Local Setup in VS Code

### 1. Create Python 3.11+ Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Configure `.env`
```bash
cp .env.example .env
```
Set your Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey):
```env
GEMINI_API_KEY="YOUR_ACTUAL_GEMINI_API_KEY"
GEMINI_MODEL="gemini-2.5-flash"
```

### 3. Run Python `pytest` Verification Suite
```bash
pytest -v pytest_tests/test_repository.py
```

### 4A. Option A — Launch Python FastAPI + React UI
- **Terminal 1 (Python FastAPI Backend on port 8000):**
  ```bash
  uvicorn fastapi_server:app --reload --port 8000
  ```
- **Terminal 2 (React UI on port 5173 proxied to FastAPI):**
  ```bash
  npm install
  npm run dev:fastapi
  ```
  Open **http://localhost:5173** (or run `npm run build` once and open **http://localhost:8000** directly from FastAPI).

### 4B. Option B — Launch Standalone Python Streamlit App (Port 8501)
```bash
streamlit run streamlit_app.py --server.port 8501
```
Open **http://localhost:8501**.
