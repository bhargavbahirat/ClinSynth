from __future__ import annotations

import asyncio
import os
import shutil
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agentic_clinical.agents import start_augmentation_run_background
from agentic_clinical.domains import get_domain
from agentic_clinical.llm_client import (
    AVAILABLE_GEMINI_MODELS,
    DEFAULT_BUDGET,
    DEFAULT_GEMINI_MODEL,
    GEMINI_API_KEY_ENV,
    HARD_CAP,
    MAX_REFINEMENT_ITERATIONS,
)
from agentic_clinical.runtime_store import (
    LAST_ARTIFACTS,
    RUNS,
    append_user_feedback,
    emit_run_event,
    ensure_runtime_dirs,
    get_augmented_csv_columns,
    get_latest_run_id,
    hydrate_runs_from_disk,
    persist_run_artifacts,
    read_user_feedback_entries,
    records_to_csv_string,
    subscribe_run_updates,
    unsubscribe_run_updates,
)
from agentic_clinical.seed_generator import (
    ensure_original_seed_dataset,
    validate_seed_csv_content,
)

load_dotenv()


class SeedUploadRequest(BaseModel):
    csvContent: str = ""


class StartRunRequest(BaseModel):
    model: Optional[str] = None
    multiplier: int = 2
    seedRowLimit: int = 10
    shuffleSeed: bool = False
    allowBudgetOverride: bool = False
    reworkFromRunId: Optional[str] = None
    humanFeedback: Optional[str] = None


class AcceptRunRequest(BaseModel):
    comment: Optional[str] = "Approved by human reviewer."


class ReworkRunRequest(BaseModel):
    comment: str = ""
    targetRecordIds: Optional[List[str]] = None


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    ensure_original_seed_dataset()
    ensure_runtime_dirs()
    hydrate_runs_from_disk()
    yield


app = FastAPI(
    title="ClinSynth — Python FastAPI Backend",
    version="1.3.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/config")
def api_get_config() -> Dict[str, Any]:
    raw_key = os.environ.get(GEMINI_API_KEY_ENV, "").strip()
    gemini_configured = bool(raw_key) and raw_key != "MY_GEMINI_API_KEY"
    domain = get_domain("clinical_ae_augmentation")
    default_model = os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL

    return {
        "domain": domain.to_frontend_dict(),
        "defaults": {
            "defaultGeminiModel": default_model,
            "availableGeminiModels": list(AVAILABLE_GEMINI_MODELS),
            "defaultBudget": DEFAULT_BUDGET,
            "hardCap": HARD_CAP,
            "maxRefinementIterations": MAX_REFINEMENT_ITERATIONS,
        },
        "credentialsStatus": {
            "geminiConfigured": gemini_configured,
        },
    }


@app.get("/api/seed")
def api_get_seed() -> Dict[str, Any]:
    ensured = ensure_original_seed_dataset()
    records = ensured["records"]
    return {
        "columns": ensured["columns"],
        "rowCount": len(records),
        "isOriginal": ensured["is_original"],
        "records": records,
    }


@app.post("/api/seed/upload")
def api_upload_seed(payload: SeedUploadRequest) -> Response:
    valid, errors, cleaned_df = validate_seed_csv_content(payload.csvContent)
    if not valid:
        return Response(
            content=json_dumps({"valid": False, "errors": errors}),
            status_code=400,
            media_type="application/json",
        )

    ensured = ensure_original_seed_dataset()
    active_path: Path = ensured["active_path"]
    cleaned_df.to_csv(active_path, index=False)
    records = cleaned_df.to_dict(orient="records")
    return Response(
        content=json_dumps(
            {
                "valid": True,
                "columns": [str(c).strip() for c in cleaned_df.columns],
                "rowCount": len(records),
                "isOriginal": False,
                "records": records,
            }
        ),
        status_code=200,
        media_type="application/json",
    )


@app.post("/api/seed/reset")
def api_reset_seed() -> Dict[str, Any]:
    ensured = ensure_original_seed_dataset()
    original_path: Path = ensured["original_path"]
    active_path: Path = ensured["active_path"]
    shutil.copyfile(original_path, active_path)
    refreshed = ensure_original_seed_dataset()
    records = refreshed["records"]
    return {
        "valid": True,
        "columns": refreshed["columns"],
        "rowCount": len(records),
        "isOriginal": True,
        "records": records,
    }


@app.get("/api/seed/download")
def api_download_seed() -> Response:
    ensured = ensure_original_seed_dataset()
    active_path: Path = ensured["active_path"]
    csv_text = active_path.read_text(encoding="utf-8")
    filename = "clinical_ae_seed.csv" if ensured["is_original"] else "active_seed_dataset.csv"
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/state")
def api_get_state() -> Dict[str, Any]:
    sorted_runs = sorted(
        RUNS.values(),
        key=lambda r: str(r.get("createdAt", "")),
        reverse=True,
    )
    run_list = [
        {
            "runId": r["runId"],
            "createdAt": r["createdAt"],
            "status": r["status"],
            "verdict": r.get("verdict"),
            "domainTitle": (r.get("domain") or {}).get("title"),
            "model": r["config"]["model"],
            "seedRowCount": r["seedRowCount"],
            "generatedCount": len(r.get("records", [])),
            "rulePassRate": ((r.get("qualityReport") or {}).get("validation") or {}).get(
                "rulePassRate"
            ),
            "meanGrounding": ((r.get("qualityReport") or {}).get("judge") or {}).get(
                "meanGroundingScore"
            ),
        }
        for r in sorted_runs
    ]

    latest_id = get_latest_run_id()
    feedback = list(reversed(read_user_feedback_entries()[-10:]))

    return {
        "latestRunId": latest_id,
        "latestRun": RUNS.get(latest_id) if latest_id else None,
        "runs": run_list,
        "hasLastArtifacts": bool((LAST_ARTIFACTS.get("records") or [])),
        "lastArtifactsRunId": LAST_ARTIFACTS.get("runId"),
        "feedbackHistory": feedback,
    }


@app.get("/api/runs/{run_id}")
def api_get_run(run_id: str) -> Dict[str, Any]:
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f'Run "{run_id}" not found')
    return run


@app.get("/api/runs/{run_id}/stream")
async def api_stream_run(run_id: str, request: Request) -> StreamingResponse:
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()

    def _on_update(updated_state: Dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, dict(updated_state))

    subscribe_run_updates(run_id, _on_update)

    async def _event_generator() -> AsyncGenerator[str, None]:
        try:
            yield f"data: {json_dumps(run)}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    next_state = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {json_dumps(next_state)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            unsubscribe_run_updates(run_id, _on_update)

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/runs")
def api_start_run(payload: StartRunRequest) -> Dict[str, Any]:
    if payload.multiplier < 1 or payload.multiplier > 50:
        raise HTTPException(
            status_code=400,
            detail="Multiplier must be an integer between 1 and 50.",
        )

    ensured = ensure_original_seed_dataset()
    seed_records: List[Dict[str, Any]] = ensured["records"]
    if not seed_records:
        raise HTTPException(status_code=400, detail="Active seed dataset is empty.")

    requested_model = (payload.model or "").strip() or (
        os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
    )
    effective_limit = (
        min(payload.seedRowLimit, len(seed_records))
        if payload.seedRowLimit > 0
        else len(seed_records)
    )

    config: Dict[str, Any] = {
        "model": requested_model,
        "multiplier": payload.multiplier,
        "seedRowLimit": effective_limit,
        "shuffleSeed": bool(payload.shuffleSeed),
        "allowBudgetOverride": bool(payload.allowBudgetOverride),
    }
    if payload.reworkFromRunId:
        config["reworkFromRunId"] = payload.reworkFromRunId
    if payload.humanFeedback:
        config["humanFeedback"] = payload.humanFeedback

    run_state = start_augmentation_run_background(config, seed_records[:effective_limit])
    return {
        "started": True,
        "runId": run_state["runId"],
        "run": run_state,
    }


@app.post("/api/runs/{run_id}/accept")
def api_accept_run(run_id: str, payload: AcceptRunRequest) -> Dict[str, Any]:
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    if not run.get("records"):
        raise HTTPException(
            status_code=400,
            detail="Cannot accept a run with 0 generated records.",
        )

    comment = (payload.comment or "Approved by human reviewer.").strip()
    append_user_feedback(
        {
            "id": f"fb-{int(datetime.now(timezone.utc).timestamp() * 1000)}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "runId": run["runId"],
            "decision": "accept",
            "comment": comment,
        }
    )

    run["status"] = "accepted"
    run["verdict"] = "Approved"
    if comment:
        run["verdictRationale"] = comment
    persist_run_artifacts(run)
    emit_run_event(run["runId"], run)

    return {"accepted": True, "run": run}


@app.post("/api/runs/{run_id}/rework")
def api_rework_run(run_id: str, payload: ReworkRunRequest) -> Dict[str, Any]:
    prev_run = RUNS.get(run_id)
    if not prev_run:
        raise HTTPException(status_code=404, detail="Run not found")

    comment = (payload.comment or "").strip()
    if not comment:
        raise HTTPException(
            status_code=400,
            detail="Please enter rework instructions before submitting.",
        )

    append_user_feedback(
        {
            "id": f"fb-{int(datetime.now(timezone.utc).timestamp() * 1000)}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "runId": prev_run["runId"],
            "decision": "rework",
            "comment": comment,
            "targetRecordIds": payload.targetRecordIds or [],
        }
    )

    prev_run["status"] = "rework_requested"
    persist_run_artifacts(prev_run)

    ensured = ensure_original_seed_dataset()
    seed_records: List[Dict[str, Any]] = ensured["records"]
    rework_config = {
        **prev_run["config"],
        "reworkFromRunId": prev_run["runId"],
        "humanFeedback": comment,
    }
    limit = int(rework_config.get("seedRowLimit", len(seed_records)))
    run_state = start_augmentation_run_background(rework_config, seed_records[:limit])

    return {
        "started": True,
        "runId": run_state["runId"],
        "run": run_state,
    }


@app.get("/api/runs/{run_id}/download/{kind}")
def api_download_artifact(run_id: str, kind: str) -> Response:
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")

    if kind == "dot":
        return PlainTextResponse(
            content=run.get("dotGraph", ""),
            media_type="text/vnd.graphviz; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{run["runId"]}_workflow.dot"'
            },
        )

    if kind == "approved" and run.get("status") != "accepted":
        raise HTTPException(status_code=400, detail="Dataset has not been approved yet.")

    csv_cols = get_augmented_csv_columns(run)
    csv_text = records_to_csv_string(run.get("records", []), csv_cols)
    domain_slug = str((run.get("domain") or {}).get("name") or "synthetic_augmented")
    filename = (
        f"approved_{domain_slug}_records.csv"
        if kind == "approved"
        else f"generated_{domain_slug}_records.csv"
    )
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def json_dumps(obj: Any) -> str:
    import json

    return json.dumps(obj)


# Optional: Serve built React SPA (`dist/`) directly from FastAPI when `npm run build` has been run
_DIST_DIR = Path(__file__).resolve().parent / "dist"
if (_DIST_DIR / "index.html").exists():
    if (_DIST_DIR / "assets").exists():
        app.mount("/assets", StaticFiles(directory=str(_DIST_DIR / "assets")), name="assets")

    @app.get("/{full_path:path}")
    def serve_react_spa(full_path: str) -> FileResponse:
        candidate = _DIST_DIR / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(_DIST_DIR / "index.html"))


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("FASTAPI_PORT", "8000"))
    uvicorn.run("fastapi_server:app", host="0.0.0.0", port=port, reload=True)
