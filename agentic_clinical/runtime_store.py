from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

RUNS: Dict[str, Dict[str, Any]] = {}
LATEST_RUN_ID: Optional[str] = None
LAST_ARTIFACTS: Dict[str, Any] = {}

_SUBSCRIBERS_LOCK = threading.Lock()
_RUN_SUBSCRIBERS: Dict[str, List[Callable[[Dict[str, Any]], None]]] = {}

AUGMENTED_CSV_COLUMNS: Tuple[str, ...] = (
    "augmented_id",
    "seed_record_id",
    "trial_arm",
    "age_band",
    "sex",
    "primary_comorbidity",
    "adverse_event_term",
    "severity_profile",
    "event_onset",
    "reporting_style",
    "generation_variant",
    "ae_severity",
    "ae_narrative",
    "ae_outcome",
    "ae_action_taken",
    "generated_fields",
    "generated_by_model",
    "generation_timestamp",
    "source_columns",
    "validation_status",
    "validation_message",
    "judge_grounding_score",
    "judge_quality_score",
    "refinement_iteration",
)

_PROVENANCE_TAIL_COLUMNS: Tuple[str, ...] = (
    "generated_fields",
    "generated_by_model",
    "generation_timestamp",
    "source_columns",
    "validation_status",
    "validation_message",
    "judge_grounding_score",
    "judge_quality_score",
    "refinement_iteration",
)


def get_augmented_csv_columns(run: Optional[Dict[str, Any]] = None) -> List[str]:
    domain = (run or {}).get("domain")
    if not domain or not isinstance(domain, dict):
        if run and run.get("records"):
            ordered: List[str] = ["augmented_id", "seed_record_id"]
            seen = set(ordered)
            for k in run["records"][0].keys():
                if k == "judge_rationale" or k in seen or k in _PROVENANCE_TAIL_COLUMNS:
                    continue
                seen.add(k)
                ordered.append(k)
            for tail in _PROVENANCE_TAIL_COLUMNS:
                if tail not in seen:
                    seen.add(tail)
                    ordered.append(tail)
            return ordered
        return list(AUGMENTED_CSV_COLUMNS)

    ordered = ["augmented_id", "seed_record_id"]
    seen = set(ordered)

    def _push(col: str) -> None:
        if col and col not in seen:
            seen.add(col)
            ordered.append(col)

    for col in domain.get("seedColumns", []):
        if col != "record_id":
            _push(str(col))

    for dim in domain.get("variationDimensions", []):
        if isinstance(dim, dict) and dim.get("name"):
            _push(str(dim["name"]))

    _push("generation_variant")

    for spec in domain.get("generatedColumns", []):
        if isinstance(spec, dict) and spec.get("name"):
            _push(str(spec["name"]))

    for tail in _PROVENANCE_TAIL_COLUMNS:
        _push(tail)

    return ordered


def subscribe_run_updates(run_id: str, callback: Callable[[Dict[str, Any]], None]) -> None:
    with _SUBSCRIBERS_LOCK:
        _RUN_SUBSCRIBERS.setdefault(run_id, []).append(callback)


def unsubscribe_run_updates(run_id: str, callback: Callable[[Dict[str, Any]], None]) -> None:
    with _SUBSCRIBERS_LOCK:
        listeners = _RUN_SUBSCRIBERS.get(run_id, [])
        if callback in listeners:
            listeners.remove(callback)


def emit_run_event(run_id: str, run_state: Dict[str, Any]) -> None:
    with _SUBSCRIBERS_LOCK:
        listeners = list(_RUN_SUBSCRIBERS.get(run_id, []))
    for cb in listeners:
        try:
            cb(run_state)
        except Exception:
            pass


def ensure_runtime_dirs(root_dir: Path | str | None = None) -> Dict[str, Path]:
    base = Path(root_dir) if root_dir is not None else Path.cwd()
    runtime_dir = base / "runtime"
    logs_dir = runtime_dir / "logs"
    outputs_dir = runtime_dir / "outputs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    feedback_file = runtime_dir / "feedback.jsonl"
    runs_file = runtime_dir / "runs.jsonl"
    if not feedback_file.exists():
        feedback_file.write_text("", encoding="utf-8")
    if not runs_file.exists():
        runs_file.write_text("", encoding="utf-8")

    return {
        "runtime_dir": runtime_dir,
        "logs_dir": logs_dir,
        "outputs_dir": outputs_dir,
        "feedback_file": feedback_file,
        "runs_file": runs_file,
    }


def set_latest_run(run: Dict[str, Any]) -> None:
    global LATEST_RUN_ID
    run["updatedAt"] = datetime.now(timezone.utc).isoformat()
    RUNS[run["runId"]] = run
    LATEST_RUN_ID = run["runId"]
    emit_run_event(run["runId"], run)


def get_latest_run_id() -> Optional[str]:
    return LATEST_RUN_ID


def update_last_artifacts(artifacts: Dict[str, Any]) -> None:
    LAST_ARTIFACTS.update(artifacts)


def build_run_dot_graph(run: Dict[str, Any]) -> str:
    p = run["subAgents"]["profiler"]
    g = run["subAgents"]["generation_runner"]
    q = run["subAgents"]["qa_evaluator"]
    total_delegations = (
        int(p.get("callsExecuted", 0))
        + int(g.get("callsExecuted", 0))
        + int(q.get("callsExecuted", 0))
    )

    def _status_color(status: str) -> str:
        if status == "running":
            return "#2563eb"
        if status == "completed":
            return "#16a34a"
        if status == "failed":
            return "#dc2626"
        return "#64748b"

    orch_calls = run.get("budget", {}).get("orchestrationCalls", 0)
    verdict = run.get("verdict") or "pending"
    rec_count = len(run.get("records", []))
    prof_llm = int(p.get("llmCallsExecuted", 0))
    prof_llm_tag = f" | gemini calls: {prof_llm}" if prof_llm > 0 else ""

    lines = [
        "digraph AgenticClinicalAugmentation {",
        "  rankdir=LR;",
        '  node [shape=box, style="rounded,filled", fontname="Plus Jakarta Sans", fontsize=11];',
        '  edge [fontname="IBM Plex Mono", fontsize=9, color="#475569"];',
        f'  supervisor [label="Supervisor Agent\\ndelegations: {total_delegations} | gemini calls: {orch_calls}\\nstatus: {run["status"]}", fillcolor="#f8fafc", color="#0f172a"];',
        f'  profiler [label="Seed Profiler\\ntask calls: {p.get("callsExecuted", 0)}{prof_llm_tag} ({p.get("durationMs", 0)}ms)", fillcolor="#f1f5f9", color="{_status_color(p["status"])}"];',
        f'  generation_runner [label="Record Generator\\ntask calls: {g.get("callsExecuted", 0)} | gemini calls: {g.get("llmCallsExecuted", 0)} ({g.get("durationMs", 0)}ms)", fillcolor="#f1f5f9", color="{_status_color(g["status"])}"];',
        f'  qa_evaluator [label="QA & Grounding Reviewer\\ntask calls: {q.get("callsExecuted", 0)} | gemini calls: {q.get("llmCallsExecuted", 0)} ({q.get("durationMs", 0)}ms)", fillcolor="#f1f5f9", color="{_status_color(q["status"])}"];',
        f'  human_review [label="Human Review Gate\\nrecords: {rec_count}\\nverdict: {verdict}", fillcolor="#f8fafc", color="#334155"];',
        f'  supervisor -> profiler [label="task ({p.get("callsExecuted", 0)})"];',
        '  profiler -> supervisor [label="workload + schema"];',
        f'  supervisor -> generation_runner [label="task ({g.get("callsExecuted", 0)})"];',
        '  generation_runner -> qa_evaluator [label="synthetic records"];',
        f'  supervisor -> qa_evaluator [label="task ({q.get("callsExecuted", 0)})"];',
        '  qa_evaluator -> supervisor [label="validation + grounding"];',
    ]

    ref_iters = int(run.get("refinementIterationsCompleted", 0))
    if ref_iters > 0:
        lines.append(
            f'  qa_evaluator -> generation_runner [label="refine x{ref_iters} (max 2)", color="#d97706"];'
        )

    lines.append('  supervisor -> human_review [label="save_run_report"];')
    lines.append("}")
    return "\n".join(lines) + "\n"


def records_to_csv_string(
    records: List[Dict[str, Any]],
    columns: Optional[Sequence[str]] = None,
) -> str:
    cols = list(columns) if columns else list(AUGMENTED_CSV_COLUMNS)
    if not records:
        return ",".join(cols) + "\n"
    df = pd.DataFrame(records)
    for col in cols:
        if col not in df.columns:
            df[col] = ""
    df = df[cols]
    return df.to_csv(index=False)


def persist_run_artifacts(run: Dict[str, Any], root_dir: Path | str | None = None) -> None:
    paths = ensure_runtime_dirs(root_dir)
    run["dotGraph"] = build_run_dot_graph(run)

    records = run.get("records", [])
    csv_cols = get_augmented_csv_columns(run)
    if records:
        gen_csv = paths["outputs_dir"] / f"{run['runId']}_generated.csv"
        gen_csv.write_text(records_to_csv_string(records, csv_cols), encoding="utf-8")
        run["generatedCsvPath"] = str(gen_csv)

    if run.get("status") == "accepted" and records:
        app_csv = paths["outputs_dir"] / f"{run['runId']}_approved.csv"
        app_csv.write_text(records_to_csv_string(records, csv_cols), encoding="utf-8")
        run["approvedCsvPath"] = str(app_csv)

    log_json = paths["logs_dir"] / f"{run['runId']}.json"
    log_dot = paths["logs_dir"] / f"{run['runId']}.dot"
    log_json.write_text(json.dumps(run, indent=2), encoding="utf-8")
    log_dot.write_text(run["dotGraph"], encoding="utf-8")

    quality = run.get("qualityReport") or {}
    domain_dict = run.get("domain") or {}
    summary_line = json.dumps(
        {
            "runId": run["runId"],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": run["status"],
            "verdict": run.get("verdict"),
            "domainName": domain_dict.get("name"),
            "model": run["config"]["model"],
            "seedRowCount": run["seedRowCount"],
            "generatedCount": len(records),
            "refinementIterations": run.get("refinementIterationsCompleted", 0),
            "rulePassRate": (quality.get("validation") or {}).get("rulePassRate"),
            "meanGroundingScore": (quality.get("judge") or {}).get("meanGroundingScore"),
            "totalCalls": (run.get("budget") or {}).get("totalCalls", 0),
        }
    )
    with paths["runs_file"].open("a", encoding="utf-8") as fh:
        fh.write(summary_line + "\n")

    if records:
        update_last_artifacts(
            {
                "runId": run["runId"],
                "records": records,
                "qualityReport": run.get("qualityReport"),
                "generatedCsvPath": run.get("generatedCsvPath"),
                "approvedCsvPath": run.get("approvedCsvPath"),
            }
        )


def append_user_feedback(
    entry: Dict[str, Any],
    root_dir: Path | str | None = None,
) -> Dict[str, Any]:
    paths = ensure_runtime_dirs(root_dir)
    with paths["feedback_file"].open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry


def read_user_feedback_entries(root_dir: Path | str | None = None) -> List[Dict[str, Any]]:
    paths = ensure_runtime_dirs(root_dir)
    raw = paths["feedback_file"].read_text(encoding="utf-8").strip()
    if not raw:
        return []
    entries: List[Dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries


def hydrate_runs_from_disk(root_dir: Path | str | None = None) -> None:
    global LATEST_RUN_ID
    paths = ensure_runtime_dirs(root_dir)
    for file in sorted(paths["logs_dir"].glob("*.json")):
        try:
            parsed = json.loads(file.read_text(encoding="utf-8"))
            model_str = str((parsed.get("config") or {}).get("model") or "")
            if (
                parsed.get("runId")
                and parsed.get("progress")
                and model_str
                and not model_str.startswith("mock-")
                and "nvidia" not in model_str.lower()
            ):
                for key in ("profiler", "generation_runner", "qa_evaluator"):
                    card = (parsed.get("subAgents") or {}).get(key)
                    if card is not None:
                        card.setdefault("callsExecuted", 1 if card.get("status") == "completed" else 0)
                        card.setdefault("durationMs", 0)
                        card.setdefault("llmCallsExecuted", 0)
                parsed["dotGraph"] = parsed.get("dotGraph") or build_run_dot_graph(parsed)
                RUNS[parsed["runId"]] = parsed
                LATEST_RUN_ID = parsed["runId"]
                if parsed.get("records"):
                    update_last_artifacts(
                        {
                            "runId": parsed["runId"],
                            "records": parsed["records"],
                            "qualityReport": parsed.get("qualityReport"),
                            "generatedCsvPath": parsed.get("generatedCsvPath"),
                            "approvedCsvPath": parsed.get("approvedCsvPath"),
                        }
                    )
        except Exception:
            continue
