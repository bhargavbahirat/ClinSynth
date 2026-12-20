from __future__ import annotations

import random
import string
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from .domains import DomainConfig, get_domain, is_clinical_ae_schema
from .evaluation import augmentation_report
from .llm_client import (
    DEFAULT_BUDGET,
    DEFAULT_GEMINI_MODEL,
    HARD_CAP,
    MAX_REFINEMENT_ITERATIONS,
    BudgetRefusalError,
    BudgetTracker,
    LLMClient,
)
from .runtime_store import (
    LAST_ARTIFACTS,
    RUNS,
    build_run_dot_graph,
    persist_run_artifacts,
    read_user_feedback_entries,
    set_latest_run,
)
from .seed_generator import (
    detect_seed_id_column,
    extract_seed_headers,
    resolve_seed_record_id,
)
from .validation import summarize, validate_dataframe

AgentName = Literal["supervisor", "profiler", "generation_runner", "qa_evaluator"]


class WorkflowGraphState(TypedDict, total=False):
    run_id: str
    latest_rework_feedback: str
    targeted_ids: List[str]
    iteration: int
    should_refine: bool
    trigger_reasons: List[str]
    rule_pass_before: float
    mean_grounding_before: Optional[float]


def _headers_match_domain(seed_headers: Sequence[str], domain: DomainConfig) -> bool:
    if len(seed_headers) != len(domain.seed_columns):
        return False
    h_set = set(seed_headers)
    return all(col in h_set for col in domain.seed_columns)


def create_initial_run_state(
    run_id: str,
    config: Dict[str, Any],
    seed_row_count: int,
) -> Dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    multiplier = int(config.get("multiplier", 2))
    target_count = seed_row_count * multiplier

    state: Dict[str, Any] = {
        "runId": run_id,
        "createdAt": now,
        "updatedAt": now,
        "status": "queued",
        "config": config,
        "seedRowCount": seed_row_count,
        "targetRecordCount": target_count,
        "refinementIterationsCompleted": 0,
        "maxRefinementIterations": MAX_REFINEMENT_ITERATIONS,
        "progress": {
            "stage": "profiling",
            "headline": "Preparing synthetic data augmentation run",
            "detail": f"Initializing {target_count} target records with {config.get('model')}",
            "completedUnits": 0,
            "totalUnits": target_count,
            "percent": 2,
        },
        "subAgents": {
            "profiler": {
                "agentId": "profiler",
                "title": "Seed Profiler",
                "role": "Profiles CSV schema & infers augmentation fields",
                "status": "idle",
                "callsExecuted": 0,
                "llmCallsExecuted": 0,
                "durationMs": 0,
                "summaryText": "Waiting to start",
            },
            "generation_runner": {
                "agentId": "generation_runner",
                "title": "Record Generator",
                "role": "Synthesizes domain-matched augmented records",
                "status": "idle",
                "callsExecuted": 0,
                "llmCallsExecuted": 0,
                "durationMs": 0,
                "summaryText": "Waiting to start",
            },
            "qa_evaluator": {
                "agentId": "qa_evaluator",
                "title": "QA & Grounding Reviewer",
                "role": "Validates schema, diversity & seed grounding",
                "status": "idle",
                "callsExecuted": 0,
                "llmCallsExecuted": 0,
                "durationMs": 0,
                "summaryText": "Waiting to start",
            },
        },
        "budget": {
            "defaultBudget": DEFAULT_BUDGET,
            "hardCap": HARD_CAP,
            "allowBudgetOverride": bool(config.get("allowBudgetOverride", False)),
            "estimatedTotalCalls": target_count * 2,
            "generationCalls": 0,
            "retryCalls": 0,
            "orchestrationCalls": 0,
            "judgingCalls": 0,
            "totalCalls": 0,
        },
        "records": [],
        "failedGenerationCount": 0,
        "generationErrors": [],
        "qualityReport": None,
        "flaggedRows": [],
        "refinementHistory": [],
        "dotGraph": "",
    }
    state["dotGraph"] = build_run_dot_graph(state)
    return state


def create_deep_agent(
    run_state: Dict[str, Any],
    domain: Optional[DomainConfig],
    seed_rows: pd.DataFrame | List[Dict[str, Any]],
    llm_client: LLMClient,
    budget_tracker: BudgetTracker,
    root_dir: Path | str | None = None,
) -> Dict[str, Any]:
    """
    Constructs a LangGraph multi-agent orchestration system with one Supervisor
    and three specialist sub-agents (`profiler`, `generation_runner`, `qa_evaluator`).
    Supports arbitrary uploaded CSV schemas via dynamic Gemini schema profiling.
    """
    base_dir = Path(root_dir) if root_dir is not None else Path.cwd()
    seed_list = (
        seed_rows.to_dict(orient="records")
        if isinstance(seed_rows, pd.DataFrame)
        else list(seed_rows)
    )

    active_domain: DomainConfig = domain or get_domain("clinical_ae_augmentation")
    run_state["domain"] = active_domain.to_frontend_dict()

    seed_headers = extract_seed_headers(seed_list)
    id_col = detect_seed_id_column(seed_headers, seed_list)

    seed_rows_by_id: Dict[str, Dict[str, Any]] = {}
    for idx, s in enumerate(seed_list):
        resolved_id = resolve_seed_record_id(s, idx, id_col)
        seed_rows_by_id[resolved_id] = s
        if s.get("record_id"):
            seed_rows_by_id[str(s["record_id"])] = s

    latest_validation: Optional[Dict[str, Any]] = None
    latest_judge: Optional[Dict[str, Any]] = None
    latest_quality: Optional[Dict[str, Any]] = None
    refine_calls_executed = 0

    def emit_update() -> None:
        run_state["domain"] = active_domain.to_frontend_dict()
        run_state["budget"] = budget_tracker.snapshot()
        run_state["subAgents"]["generation_runner"]["llmCallsExecuted"] = (
            budget_tracker.generation_calls + budget_tracker.retry_calls
        )
        run_state["subAgents"]["qa_evaluator"]["llmCallsExecuted"] = budget_tracker.judging_calls
        run_state["dotGraph"] = build_run_dot_graph(run_state)
        set_latest_run(run_state)

    def set_progress(
        stage: str,
        headline: str,
        detail: str,
        completed_units: int,
        total_units: int,
        percent: float,
    ) -> None:
        run_state["progress"] = {
            "stage": stage,
            "headline": headline,
            "detail": detail,
            "completedUnits": completed_units,
            "totalUnits": total_units,
            "percent": max(0, min(100, round(percent))),
        }
        emit_update()

    # --- Specialist Sub-Agent 1: Profiler ---
    def profile_seed_tool(args: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal active_domain
        multiplier = int(args.get("multiplier", 1))
        if not seed_list or not seed_headers:
            raise ValueError("Seed dataset has 0 rows or no columns.")
        if multiplier < 1:
            raise ValueError(f'Invalid multiplier "{multiplier}": must be an integer >= 1.')

        llm_client.ensure_ready()

        est_gen = len(seed_list) * multiplier
        est_judge = est_gen
        est_max_ref = max(1, round(est_gen * 0.25))
        mandatory = est_gen + est_judge

        budget_tracker.estimated_total_calls = mandatory
        budget_tracker.check_planned_calls(mandatory)

        if not _headers_match_domain(seed_headers, active_domain):
            if is_clinical_ae_schema(seed_headers):
                active_domain = get_domain("clinical_ae_augmentation")
            else:
                preview_cols = ", ".join(seed_headers[:4]) + (
                    ", ..." if len(seed_headers) > 4 else ""
                )
                set_progress(
                    "profiling",
                    "Profiling custom CSV schema with Gemini",
                    f"Analyzing {len(seed_headers)} uploaded columns ({preview_cols})",
                    0,
                    len(seed_list),
                    7,
                )
                orch_before = budget_tracker.orchestration_calls + budget_tracker.retry_calls
                active_domain = llm_client.infer_domain_config(seed_headers, seed_list[:5])
                orch_delta = (
                    budget_tracker.orchestration_calls + budget_tracker.retry_calls - orch_before
                )
                run_state["subAgents"]["profiler"]["llmCallsExecuted"] += max(0, orch_delta)
            run_state["domain"] = active_domain.to_frontend_dict()

        var_space = 1
        for dim in active_domain.variation_dimensions:
            var_space *= len(dim.values)

        summary = {
            "rowCount": len(seed_list),
            "columns": list(active_domain.seed_columns),
            "generatedColumns": [c.name for c in active_domain.generated_columns],
            "inferredDomainName": active_domain.name,
            "variationSpaceSize": var_space,
            "estimatedGenerationCalls": est_gen,
            "estimatedJudgeCalls": est_judge,
            "estimatedMaxRefinementCalls": est_max_ref,
            "estimatedTotalCalls": mandatory,
            "withinDefaultBudget": mandatory <= DEFAULT_BUDGET,
            "withinHardCap": mandatory <= HARD_CAP,
        }
        run_state["profileSummary"] = summary
        return summary

    # --- Specialist Sub-Agent 2: Generation Runner ---
    def run_augmentation_tool(args: Dict[str, Any]) -> Dict[str, Any]:
        num_records = int(args["numRecords"])
        shuffle_seed = bool(args.get("shuffleSeed", False))
        human_feedback = args.get("humanFeedback")

        set_progress(
            "generating",
            f"Generating synthetic records ({active_domain.title})",
            f"0 of {num_records} records completed",
            0,
            num_records,
            10,
        )

        def _on_prog(done: int, total: int) -> None:
            run_state["subAgents"]["generation_runner"]["summaryText"] = (
                f"Generated {done} of {total} records"
            )
            set_progress(
                "generating",
                f"Generating synthetic records ({active_domain.title})",
                f"{done} of {total} records completed",
                done,
                total,
                10 + (done / max(1, total)) * 45,
            )

        _, batch = llm_client.generate_augmented(
            active_domain,
            seed_list,
            num_records,
            shuffle_seed=shuffle_seed,
            human_feedback=human_feedback,
            on_progress=_on_prog,
        )

        run_state["records"] = batch["records"]
        run_state["failedGenerationCount"] += batch["failedCount"]
        run_state["generationErrors"].extend(batch["errors"])

        if not batch["records"]:
            first_err = batch["errors"][0] if batch["errors"] else "Check GEMINI_API_KEY."
            raise RuntimeError(
                f"Gemini generation failed ({batch['failedCount']} failed). {first_err}"
            )

        return {
            "generatedCount": len(batch["records"]),
            "failedCount": batch["failedCount"],
            "errors": batch["errors"],
        }

    def refine_flagged_rows_tool(args: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal refine_calls_executed
        if refine_calls_executed >= MAX_REFINEMENT_ITERATIONS:
            raise RuntimeError(
                f"Refinement limit enforced: maximum {MAX_REFINEMENT_ITERATIONS} "
                "refinement iterations already executed."
            )

        refine_calls_executed += 1
        curr_iter = refine_calls_executed
        flagged_rows: List[Dict[str, Any]] = list(args.get("flaggedRows", []))
        human_feedback: Optional[str] = args.get("humanFeedback")

        set_progress(
            "refining",
            f"Refining flagged records (Pass {curr_iter} of {MAX_REFINEMENT_ITERATIONS})",
            f"Updating {len(flagged_rows)} flagged record(s) with QA feedback",
            0,
            len(flagged_rows),
            82,
        )

        def _on_prog(done: int, total: int) -> None:
            run_state["subAgents"]["generation_runner"]["summaryText"] = (
                f"Refining {done} of {total} flagged records"
            )
            set_progress(
                "refining",
                f"Refining flagged records (Pass {curr_iter} of {MAX_REFINEMENT_ITERATIONS})",
                f"{done} of {total} flagged record(s) updated",
                done,
                total,
                82 + (done / max(1, total)) * 8,
            )

        res = llm_client.regenerate_flagged_rows(
            active_domain,
            run_state["records"],
            seed_rows_by_id,
            flagged_rows,
            iteration=curr_iter,
            human_feedback=human_feedback,
            on_progress=_on_prog,
        )

        run_state["records"] = res["records"]
        run_state["refinementIterationsCompleted"] = curr_iter
        run_state["failedGenerationCount"] += res["failedCount"]
        run_state["generationErrors"].extend(res["errors"])

        return {
            "regeneratedCount": res["regeneratedCount"],
            "failedCount": res["failedCount"],
            "iteration": curr_iter,
        }

    # --- Specialist Sub-Agent 3: QA Evaluator ---
    def get_validation_report_tool(_args: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal latest_validation
        row_results = validate_dataframe(active_domain, run_state["records"])
        for idx, r_val in enumerate(row_results):
            if idx < len(run_state["records"]):
                run_state["records"][idx]["validation_status"] = r_val["status"]
                run_state["records"][idx]["validation_message"] = r_val["message"]
        latest_validation = summarize(row_results, active_domain)
        return latest_validation

    def run_llm_judge_tool(args: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal latest_judge
        only_ids = args.get("onlyIds") or []
        subset = (
            [r for r in run_state["records"] if r["augmented_id"] in only_ids]
            if only_ids
            else run_state["records"]
        )
        is_partial = bool(only_ids)

        set_progress(
            "refining" if is_partial else "evaluating",
            "Re-evaluating refined records"
            if is_partial
            else "Evaluating seed grounding & quality",
            f"0 of {len(subset)} records reviewed",
            0,
            len(subset),
            90 if is_partial else 58,
        )

        def _on_prog(done: int, total: int) -> None:
            run_state["subAgents"]["qa_evaluator"]["summaryText"] = (
                f"Reviewed {done} of {total} records"
            )
            base_pct = 90 if is_partial else 58
            span = 6 if is_partial else 22
            set_progress(
                "refining" if is_partial else "evaluating",
                "Re-evaluating refined records"
                if is_partial
                else "Evaluating seed grounding & quality",
                f"{done} of {total} records reviewed",
                done,
                total,
                base_pct + (done / max(1, total)) * span,
            )

        sub_summary = llm_client.judge_dataframe(
            active_domain,
            subset,
            [c.name for c in active_domain.generated_columns],
            on_progress=_on_prog,
        )

        merged_scores = {
            **((latest_judge or {}).get("scoresByRecordId") or {}),
            **sub_summary["scoresByRecordId"],
        }
        all_eval = list(merged_scores.values())
        eval_count = len(all_eval)
        mean_ground = (
            round(sum(x["grounding_score"] for x in all_eval) / eval_count, 2)
            if eval_count > 0
            else None
        )
        mean_qual = (
            round(sum(x["quality_score"] for x in all_eval) / eval_count, 2)
            if eval_count > 0
            else None
        )
        low_ground = sum(1 for x in all_eval if x["grounding_score"] < 4)

        latest_judge = {
            "evaluatedCount": eval_count,
            "failedJudgeCalls": ((latest_judge or {}).get("failedJudgeCalls") or 0)
            + sub_summary["failedJudgeCalls"],
            "meanGroundingScore": mean_ground,
            "meanQualityScore": mean_qual,
            "lowGroundingCount": low_ground,
            "scoresByRecordId": merged_scores,
        }
        return latest_judge

    def augmentation_quality_report_tool(_args: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal latest_quality
        latest_quality = augmentation_report(
            active_domain,
            seed_list,
            run_state["records"],
            latest_judge,
        )
        run_state["qualityReport"] = latest_quality
        return latest_quality

    def flag_low_quality_rows_tool(args: Dict[str, Any]) -> List[Dict[str, Any]]:
        if latest_validation is None:
            get_validation_report_tool({})

        human_feedback = args.get("humanFeedback")
        target_set = set(args.get("targetedIds") or [])
        flagged: List[Dict[str, Any]] = []

        for idx, rec in enumerate(run_state["records"]):
            row_val = (latest_validation or {}).get("rowResults", [])[idx]
            judge_entry = ((latest_judge or {}).get("scoresByRecordId") or {}).get(
                rec["augmented_id"]
            )
            g_score = (
                judge_entry["grounding_score"]
                if judge_entry is not None
                else rec.get("judge_grounding_score")
            )

            reasons: List[str] = []
            val_status = row_val["status"] if row_val else rec.get("validation_status", "pass")
            if val_status == "fail":
                msg = row_val["message"] if row_val else rec.get("validation_message", "")
                reasons.append(f"Validation failure: {msg}")
            if g_score is not None and g_score < 4:
                reasons.append(f"Low grounding score ({g_score}/5)")
            if rec["augmented_id"] in target_set:
                reasons.append("Selected for human rework")

            if reasons:
                critique_parts = [
                    judge_entry["critique"]
                    if judge_entry
                    else (rec.get("judge_rationale") or ""),
                    f"Reviewer note: {human_feedback}" if human_feedback else "",
                ]
                flagged.append(
                    {
                        "augmented_id": rec["augmented_id"],
                        "seed_record_id": rec["seed_record_id"],
                        "reasons": reasons,
                        "critique": " ".join(p for p in critique_parts if p).strip(),
                        "validation_status": val_status,
                        "grounding_score": g_score,
                    }
                )

        run_state["flaggedRows"] = flagged
        return flagged

    subagents: Dict[str, Dict[str, Any]] = {
        "profiler": {
            "name": "profiler",
            "title": "Seed Profiler",
            "tools": {"profile_seed": profile_seed_tool},
        },
        "generation_runner": {
            "name": "generation_runner",
            "title": "Record Generator",
            "tools": {
                "run_augmentation": run_augmentation_tool,
                "refine_flagged_rows": refine_flagged_rows_tool,
            },
        },
        "qa_evaluator": {
            "name": "qa_evaluator",
            "title": "QA & Grounding Reviewer",
            "tools": {
                "get_validation_report": get_validation_report_tool,
                "augmentation_quality_report": augmentation_quality_report_tool,
                "run_llm_judge": run_llm_judge_tool,
                "flag_low_quality_rows": flag_low_quality_rows_tool,
            },
        },
    }

    # --- Supervisor Tools ---
    def write_todos_tool(args: Dict[str, Any]) -> str:
        return str(args.get("stageNote", ""))

    def read_user_feedback_tool(_args: Dict[str, Any]) -> List[Dict[str, Any]]:
        return read_user_feedback_entries(base_dir)

    def task_delegation_tool(args: Dict[str, Any]) -> Any:
        sub = str(args["subagent"])
        t_name = str(args["toolName"])
        t_args = dict(args.get("toolArgs") or {})
        if sub not in subagents:
            raise KeyError(f'Unknown sub-agent "{sub}"')
        return invoke_tool(sub, t_name, t_args)  # type: ignore[arg-type]

    def save_run_report_tool(args: Dict[str, Any]) -> Dict[str, Any]:
        verdict = str(args["verdict"])
        rationale = str(args["rationale"])
        run_state["verdict"] = verdict
        run_state["verdictRationale"] = rationale
        run_state["status"] = "awaiting_human_review"
        run_state["completedAt"] = datetime.now(timezone.utc).isoformat()
        rec_len = len(run_state["records"])
        set_progress(
            "completed",
            "Generation complete — ready for review",
            f"{rec_len} synthetic records validated and ready",
            rec_len,
            rec_len,
            100,
        )
        persist_run_artifacts(run_state, base_dir)
        emit_update()
        return {"saved": True, "runId": run_state["runId"], "verdict": verdict}

    supervisor_tools: Dict[str, Callable[[Dict[str, Any]], Any]] = {
        "write_todos": write_todos_tool,
        "read_user_feedback": read_user_feedback_tool,
        "task": task_delegation_tool,
        "save_run_report": save_run_report_tool,
    }

    def invoke_tool(
        caller: AgentName,
        tool_name: str,
        args: Optional[Dict[str, Any]] = None,
    ) -> Any:
        registry = (
            supervisor_tools
            if caller == "supervisor"
            else (subagents.get(caller) or {}).get("tools")
        )
        if not registry or tool_name not in registry:
            raise PermissionError(
                f'Agent "{caller}" is not authorized to invoke tool "{tool_name}".'
            )

        start_ms = time.perf_counter()
        if caller != "supervisor":
            run_state["subAgents"][caller]["status"] = "running"
            emit_update()

        try:
            output = registry[tool_name](args or {})
            elapsed_ms = int((time.perf_counter() - start_ms) * 1000)
            if caller != "supervisor":
                run_state["subAgents"][caller]["callsExecuted"] += 1
                run_state["subAgents"][caller]["durationMs"] += elapsed_ms
                run_state["subAgents"][caller]["status"] = "completed"
                emit_update()
            return output
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - start_ms) * 1000)
            if caller != "supervisor":
                run_state["subAgents"][caller]["durationMs"] += elapsed_ms
                run_state["subAgents"][caller]["status"] = "failed"
                run_state["subAgents"][caller]["summaryText"] = str(exc)
                emit_update()
            raise

    # --- LangGraph StateGraph Nodes ---
    def node_profile(_g_state: WorkflowGraphState) -> WorkflowGraphState:
        nonlocal active_domain
        feedback_entries = invoke_tool("supervisor", "read_user_feedback", {})
        rework_from = run_state["config"].get("reworkFromRunId")
        latest_fb = (run_state["config"].get("humanFeedback") or "").strip()
        targeted_ids: List[str] = []

        for entry in reversed(feedback_entries):
            if entry.get("decision") == "rework" and (
                not rework_from or entry.get("runId") == rework_from
            ):
                if not latest_fb:
                    latest_fb = str(entry.get("comment") or "").strip()
                if entry.get("targetRecordIds"):
                    targeted_ids = list(entry["targetRecordIds"])
                break

        prior_run = RUNS.get(rework_from) if rework_from else None
        if prior_run and isinstance(prior_run.get("domain"), dict):
            prior_domain = DomainConfig.from_frontend_dict(prior_run["domain"])
            if _headers_match_domain(seed_headers, prior_domain):
                active_domain = prior_domain
                run_state["domain"] = active_domain.to_frontend_dict()

        invoke_tool(
            "supervisor",
            "write_todos",
            {"stageNote": "Profiling seed CSV schema and verifying workload"},
        )
        profile = invoke_tool(
            "supervisor",
            "task",
            {
                "subagent": "profiler",
                "toolName": "profile_seed",
                "toolArgs": {"multiplier": run_state["config"]["multiplier"]},
            },
        )
        run_state["subAgents"]["profiler"]["summaryText"] = (
            f"{profile['rowCount']} seed rows · {len(profile['columns'])} cols → "
            f"+{len(active_domain.generated_columns)} synthetic fields"
        )
        return {
            "latest_rework_feedback": latest_fb,
            "targeted_ids": targeted_ids,
            "iteration": 0,
        }

    def node_generate(g_state: WorkflowGraphState) -> WorkflowGraphState:
        rework_from = run_state["config"].get("reworkFromRunId")
        prior_run = RUNS.get(rework_from) if rework_from else None
        prior_domain = (
            DomainConfig.from_frontend_dict(prior_run["domain"])
            if prior_run and isinstance(prior_run.get("domain"), dict)
            else None
        )
        domain_matches = bool(
            prior_domain and _headers_match_domain(seed_headers, prior_domain)
        )
        reusable = (
            prior_run.get("records")
            if prior_run and prior_run.get("records") and domain_matches
            else (
                LAST_ARTIFACTS.get("records")
                if rework_from and LAST_ARTIFACTS.get("records") and domain_matches
                else None
            )
        )

        if reusable:
            run_state["records"] = [dict(r) for r in reusable]
            run_state["subAgents"]["generation_runner"]["status"] = "completed"
            run_state["subAgents"]["generation_runner"]["summaryText"] = (
                f"Loaded {len(run_state['records'])} existing records for rework"
            )
        else:
            gen_res = invoke_tool(
                "supervisor",
                "task",
                {
                    "subagent": "generation_runner",
                    "toolName": "run_augmentation",
                    "toolArgs": {
                        "numRecords": len(seed_list) * int(run_state["config"]["multiplier"]),
                        "shuffleSeed": bool(run_state["config"].get("shuffleSeed", False)),
                        "humanFeedback": g_state.get("latest_rework_feedback") or None,
                    },
                },
            )
            run_state["subAgents"]["generation_runner"]["summaryText"] = (
                f"{gen_res['generatedCount']} synthetic records generated"
            )
        return {}

    def node_evaluate(g_state: WorkflowGraphState) -> WorkflowGraphState:
        curr_iter = int(g_state.get("iteration", 0))
        only_ids = (
            [f["augmented_id"] for f in run_state.get("flaggedRows", [])]
            if curr_iter > 0
            else None
        )

        val_summary = invoke_tool(
            "supervisor",
            "task",
            {"subagent": "qa_evaluator", "toolName": "get_validation_report", "toolArgs": {}},
        )
        judge_summary = invoke_tool(
            "supervisor",
            "task",
            {
                "subagent": "qa_evaluator",
                "toolName": "run_llm_judge",
                "toolArgs": {"onlyIds": only_ids} if only_ids else {},
            },
        )
        quality_report = invoke_tool(
            "supervisor",
            "task",
            {
                "subagent": "qa_evaluator",
                "toolName": "augmentation_quality_report",
                "toolArgs": {},
            },
        )
        flagged = invoke_tool(
            "supervisor",
            "task",
            {
                "subagent": "qa_evaluator",
                "toolName": "flag_low_quality_rows",
                "toolArgs": {
                    "humanFeedback": g_state.get("latest_rework_feedback") or None,
                    "targetedIds": g_state.get("targeted_ids", []) if curr_iter == 0 else [],
                },
            },
        )

        has_human_rework = bool(
            run_state["config"].get("reworkFromRunId")
            or (run_state["config"].get("humanFeedback") or "").strip()
        )

        if curr_iter == 0 and has_human_rework and not flagged and run_state["records"]:
            candidates = sorted(
                run_state["records"],
                key=lambda r: (r.get("judge_grounding_score") or 5)
                + (r.get("judge_quality_score") or 5),
            )[: min(3, len(run_state["records"]))]
            flagged = [
                {
                    "augmented_id": rec["augmented_id"],
                    "seed_record_id": rec["seed_record_id"],
                    "reasons": ["Selected for rework refinement"],
                    "critique": g_state.get("latest_rework_feedback", ""),
                    "validation_status": rec["validation_status"],
                    "grounding_score": rec.get("judge_grounding_score"),
                }
                for rec in candidates
            ]
            run_state["flaggedRows"] = flagged

        run_state["subAgents"]["qa_evaluator"]["summaryText"] = (
            f"{round(val_summary['rulePassRate'] * 100)}% pass · "
            f"{judge_summary.get('meanGroundingScore') or '—'}/5 grounding"
        )

        if curr_iter > 0 and run_state["refinementHistory"]:
            last_hist = run_state["refinementHistory"][-1]
            last_hist["rulePassRateAfter"] = quality_report["validation"]["rulePassRate"]
            last_hist["meanGroundingAfter"] = (quality_report.get("judge") or {}).get(
                "meanGroundingScore"
            )

        rule_pass = quality_report["validation"]["rulePassRate"]
        mean_ground = (quality_report.get("judge") or {}).get("meanGroundingScore")
        triggers: List[str] = []
        if rule_pass < 1.0:
            triggers.append("Validation check below 100%")
        if mean_ground is not None and mean_ground < 4.2:
            triggers.append(f"Average grounding ({mean_ground}) below 4.2")
        if curr_iter == 0 and has_human_rework:
            triggers.append("Applying reviewer rework guidance")

        needed_calls = len(flagged) * 2
        within_budget = (budget_tracker.total_calls + needed_calls) <= budget_tracker.active_limit
        should_refine = (
            curr_iter < MAX_REFINEMENT_ITERATIONS
            and bool(triggers)
            and bool(flagged)
            and within_budget
        )

        return {
            "should_refine": should_refine,
            "trigger_reasons": triggers,
            "rule_pass_before": rule_pass,
            "mean_grounding_before": mean_ground,
        }

    def node_refine(g_state: WorkflowGraphState) -> WorkflowGraphState:
        next_iter = int(g_state.get("iteration", 0)) + 1
        flagged = list(run_state.get("flaggedRows", []))
        flagged_ids = [f["augmented_id"] for f in flagged]

        ref_res = invoke_tool(
            "supervisor",
            "task",
            {
                "subagent": "generation_runner",
                "toolName": "refine_flagged_rows",
                "toolArgs": {
                    "flaggedRows": flagged,
                    "humanFeedback": g_state.get("latest_rework_feedback") or None,
                },
            },
        )
        run_state["refinementHistory"].append(
            {
                "iteration": next_iter,
                "flaggedCount": len(flagged_ids),
                "regeneratedCount": ref_res["regeneratedCount"],
                "failedRegenerations": ref_res["failedCount"],
                "rulePassRateBefore": g_state.get("rule_pass_before", 0.0),
                "rulePassRateAfter": g_state.get("rule_pass_before", 0.0),
                "meanGroundingBefore": g_state.get("mean_grounding_before"),
                "meanGroundingAfter": g_state.get("mean_grounding_before"),
                "flaggedIds": flagged_ids,
                "triggerReasons": g_state.get("trigger_reasons", []),
            }
        )
        run_state["subAgents"]["generation_runner"]["summaryText"] = (
            f"{len(run_state['records'])} records ({ref_res['regeneratedCount']} refined)"
        )
        emit_update()
        return {"iteration": next_iter}

    def node_verdict(_g_state: WorkflowGraphState) -> WorkflowGraphState:
        quality = run_state["qualityReport"] or latest_quality or {}
        flagged_count = len(run_state.get("flaggedRows", []))
        iters_used = int(run_state.get("refinementIterationsCompleted", 0))

        rule_pass = (quality.get("validation") or {}).get("rulePassRate", 0.0)
        mean_ground = (quality.get("judge") or {}).get("meanGroundingScore")
        div = (quality.get("diversity") or {}).get("meanPairwiseJaccardDistance", 0.0)
        gen_count = quality.get("generatedRowCount", len(run_state["records"]))

        meets = (
            rule_pass >= 1.0
            and (mean_ground is None or mean_ground >= 4.2)
            and flagged_count == 0
        )
        verdict = "Ready for Approval" if meets else "Review Recommended"
        exact_dups = (quality.get("duplicates") or {}).get("exactDuplicateCount", 0)
        if meets:
            fallback_rationale = "\n".join(
                [
                    f'- Synthesized {gen_count} domain-aligned records for "{active_domain.title}" ({len(active_domain.seed_columns)} seed columns expanded with {len(active_domain.generated_columns)} synthetic fields).',
                    f"- Achieved {round(rule_pass * 100)}% deterministic validation pass rate with {round(div * 100)}% narrative diversity and {exact_dups} exact duplicates.",
                    f"- Recorded {f'{mean_ground:.2f} / 5.00 average Gemini Judge seed grounding' if mean_ground is not None else 'verified seed lineage grounding'} without raw seed copy-pasting.",
                    f"- Completed {iters_used} refinement loop(s) with 0 remaining flagged records — dataset is ready for human approval.",
                ]
            )
        else:
            fallback_rationale = "\n".join(
                [
                    f'- Generated {gen_count} synthetic records for "{active_domain.title}" across {len(active_domain.generated_columns)} synthesized columns.',
                    f"- Recorded {round(rule_pass * 100)}% validation pass rate and {round(div * 100)}% narrative diversity.",
                    f"- Measured {f'{mean_ground:.2f} / 5.00 average Gemini Judge seed grounding' if mean_ground is not None else 'partial seed grounding coverage'}.",
                    f"- {flagged_count} record(s) remain flagged after {iters_used} refinement pass(es) and should be inspected prior to approval.",
                ]
            )

        rationale = fallback_rationale
        try:
            live_summary = llm_client.generate_text_summary(
                f'You are the Supervisor Agent reviewing "{active_domain.title}". '
                "Summarize the completed synthetic dataset batch in EXACTLY 3 or 4 concise plain-English bullet points "
                '(each line MUST start with "- "). Cover: (1) records synthesized and schema alignment, '
                "(2) validation pass rate and diversity, (3) Gemini Judge seed grounding score, and "
                "(4) refinement passes or review readiness. Do NOT write a paragraph and avoid internal code jargon.",
                {
                    "domainTitle": active_domain.title,
                    "seedColumnCount": len(active_domain.seed_columns),
                    "generatedColumnCount": len(active_domain.generated_columns),
                    "verdict": verdict,
                    "recordsGenerated": gen_count,
                    "validationPassRatePct": round(rule_pass * 100, 1),
                    "meanGroundingOutOf5": mean_ground,
                    "narrativeDiversityScore": div,
                    "exactDuplicates": exact_dups,
                    "refinementPassesUsed": iters_used,
                    "flaggedRecordsRemaining": flagged_count,
                },
            )
            if live_summary and len(live_summary) > 20:
                rationale = live_summary
        except Exception:
            pass

        invoke_tool("supervisor", "save_run_report", {"verdict": verdict, "rationale": rationale})
        return {}

    def route_after_evaluation(g_state: WorkflowGraphState) -> str:
        return "refine" if g_state.get("should_refine") else "verdict"

    builder = StateGraph(WorkflowGraphState)
    builder.add_node("profile", node_profile)
    builder.add_node("generate", node_generate)
    builder.add_node("evaluate", node_evaluate)
    builder.add_node("refine", node_refine)
    builder.add_node("verdict", node_verdict)

    builder.add_edge(START, "profile")
    builder.add_edge("profile", "generate")
    builder.add_edge("generate", "evaluate")
    builder.add_conditional_edges(
        "evaluate",
        route_after_evaluation,
        {"refine": "refine", "verdict": "verdict"},
    )
    builder.add_edge("refine", "evaluate")
    builder.add_edge("verdict", END)

    compiled_graph = builder.compile()

    def run_workflow() -> Dict[str, Any]:
        run_state["status"] = "running"
        set_progress(
            "profiling",
            "Checking seed dataset & Gemini readiness",
            f"Inspecting {len(seed_list)} seed rows",
            0,
            len(seed_list),
            5,
        )
        try:
            for _step_update in compiled_graph.stream(
                {"run_id": run_state["runId"]},
                stream_mode="updates",
            ):
                emit_update()
            return run_state
        except BudgetRefusalError as exc:
            run_state["status"] = "refused_budget"
            run_state["recoverableBudgetError"] = exc.recoverable
            run_state["errorMessage"] = str(exc)
            run_state["verdict"] = "Workload Limit Exceeded"
            run_state["verdictRationale"] = str(exc)
        except Exception as exc:
            run_state["status"] = "failed"
            run_state["errorMessage"] = str(exc)
            run_state["verdict"] = "Run Stopped"
            run_state["verdictRationale"] = str(exc)

        run_state["completedAt"] = datetime.now(timezone.utc).isoformat()
        set_progress(
            "failed",
            run_state.get("verdict") or "Run Failed",
            run_state.get("errorMessage") or "An unexpected error occurred.",
            0,
            run_state["targetRecordCount"],
            100,
        )
        persist_run_artifacts(run_state, base_dir)
        emit_update()
        return run_state

    return {
        "supervisor": {
            "name": "supervisor",
            "tools": supervisor_tools,
            "subagents": subagents,
        },
        "graph": compiled_graph,
        "invoke_tool": invoke_tool,
        "run_workflow": run_workflow,
    }


def execute_augmentation_run(
    config: Dict[str, Any],
    seed_rows: pd.DataFrame | List[Dict[str, Any]],
    custom_client: Optional[LLMClient] = None,
    root_dir: Path | str | None = None,
) -> Dict[str, Any]:
    default_domain = get_domain("clinical_ae_augmentation")
    seed_list = (
        seed_rows.to_dict(orient="records")
        if isinstance(seed_rows, pd.DataFrame)
        else list(seed_rows)
    )
    limit = int(config.get("seedRowLimit", len(seed_list)))
    sliced_seeds = seed_list[:limit] if 0 < limit < len(seed_list) else seed_list

    suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=4))
    run_id = f"run-{int(time.time() * 1000)}-{suffix}"
    budget_tracker = BudgetTracker(bool(config.get("allowBudgetOverride", False)))
    run_state = create_initial_run_state(run_id, config, len(sliced_seeds))
    set_latest_run(run_state)

    client = custom_client or LLMClient(
        model=str(config.get("model") or DEFAULT_GEMINI_MODEL),
        budget_tracker=budget_tracker,
    )

    system = create_deep_agent(
        run_state=run_state,
        domain=default_domain,
        seed_rows=sliced_seeds,
        llm_client=client,
        budget_tracker=budget_tracker,
        root_dir=root_dir,
    )
    return system["run_workflow"]()


def start_augmentation_run_background(
    config: Dict[str, Any],
    seed_rows: pd.DataFrame | List[Dict[str, Any]],
    custom_client: Optional[LLMClient] = None,
    root_dir: Path | str | None = None,
) -> Dict[str, Any]:
    """
    Pre-registers `run_state` in `RUNS` and `LATEST_RUN_ID` synchronously and launches
    the LangGraph multi-agent workflow in a daemon background thread for live streaming.
    """
    default_domain = get_domain("clinical_ae_augmentation")
    seed_list = (
        seed_rows.to_dict(orient="records")
        if isinstance(seed_rows, pd.DataFrame)
        else list(seed_rows)
    )
    limit = int(config.get("seedRowLimit", len(seed_list)))
    sliced_seeds = seed_list[:limit] if 0 < limit < len(seed_list) else seed_list

    suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=4))
    run_id = f"run-{int(time.time() * 1000)}-{suffix}"
    budget_tracker = BudgetTracker(bool(config.get("allowBudgetOverride", False)))
    run_state = create_initial_run_state(run_id, config, len(sliced_seeds))
    set_latest_run(run_state)

    client = custom_client or LLMClient(
        model=str(config.get("model") or DEFAULT_GEMINI_MODEL),
        budget_tracker=budget_tracker,
    )
    system = create_deep_agent(
        run_state=run_state,
        domain=default_domain,
        seed_rows=sliced_seeds,
        llm_client=client,
        budget_tracker=budget_tracker,
        root_dir=root_dir,
    )

    worker = threading.Thread(target=system["run_workflow"], daemon=True)
    worker.start()
    return run_state
