from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd
import pytest

from agentic_clinical.agents import (
    create_deep_agent,
    create_initial_run_state,
    execute_augmentation_run,
)
from agentic_clinical.domains import (
    all_domains,
    build_fallback_dynamic_domain,
    get_domain,
    is_clinical_ae_schema,
    sanitize_inferred_domain,
)
from agentic_clinical.evaluation import (
    augmentation_report,
    distribution_comparison,
    diversity_score,
    duplicate_stats,
)
from agentic_clinical.llm_client import (
    AVAILABLE_GEMINI_MODELS,
    DEFAULT_BUDGET,
    DEFAULT_GEMINI_MODEL,
    GEMINI_API_KEY_ENV,
    HARD_CAP,
    MAX_REFINEMENT_ITERATIONS,
    BudgetRefusalError,
    BudgetTracker,
    LLMClient,
    parse_structured_clinical_output,
    parse_structured_judge_output,
)
from agentic_clinical.seed_generator import (
    SEED_COLUMNS,
    ensure_original_seed_dataset,
    generate_fictional_seed_dataframe,
    validate_seed_csv_content,
)
from agentic_clinical.validation import summarize, validate_dataframe, validate_value


def test_1_pure_gemini_config_and_mandatory_exclusions() -> None:
    domains = all_domains()
    assert len(domains) == 1
    assert domains[0].name == "clinical_ae_augmentation"

    domain = get_domain("clinical_ae_augmentation")
    with pytest.raises(Exception):
        domain.name = "mutated"  # type: ignore[misc]

    model_ids = {m["id"] for m in AVAILABLE_GEMINI_MODELS}
    assert DEFAULT_GEMINI_MODEL == "gemini-2.5-flash"
    assert "gemini-2.5-flash" in model_ids
    assert "gemini-helium" in model_ids
    assert MAX_REFINEMENT_ITERATIONS == 2

    repo_root = Path(__file__).resolve().parent.parent
    py_files = [
        repo_root / "fastapi_server.py",
        repo_root / "streamlit_app.py",
        *sorted((repo_root / "agentic_clinical").glob("*.py")),
    ]

    forbidden_tokens = [
        "Mock" + "LLMClient",
        "NVIDIA_" + "API_KEY",
        "nemo" + "tron",
        "Open" + "Shell",
        "85" + "02",
        "85" + "03",
        "Chat" + "OpenAI",
    ]

    for py_file in py_files:
        text = py_file.read_text(encoding="utf-8")
        for token in forbidden_tokens:
            assert not re.search(
                re.escape(token), text, flags=re.IGNORECASE
            ), f"Forbidden token {token!r} found in {py_file.name}"


def test_2_fictional_30_row_seed_and_schema_validation(tmp_path: Path) -> None:
    df1 = generate_fictional_seed_dataframe(30, 42)
    df2 = generate_fictional_seed_dataframe(30, 42)
    assert len(df1) == 30
    assert list(df1.columns) == list(SEED_COLUMNS)
    pd.testing.assert_frame_equal(df1, df2)

    ensured = ensure_original_seed_dataset(tmp_path)
    assert len(ensured["records"]) == 30
    assert (tmp_path / "data" / "original" / "clinical_ae_seed_30.csv").exists()

    valid_csv = df1.to_csv(index=False)
    ok, errs, cleaned = validate_seed_csv_content(valid_csv)
    assert ok is True
    assert errs == []
    assert len(cleaned) == 30

    ok_empty, errs_empty, _ = validate_seed_csv_content("")
    assert ok_empty is False
    assert len(errs_empty) > 0

    ok_header_only, _, _ = validate_seed_csv_content(",".join(SEED_COLUMNS) + "\n")
    assert ok_header_only is False


def test_3_langgraph_multi_agent_supervisor_and_tool_authorization(tmp_path: Path) -> None:
    domain = get_domain("clinical_ae_augmentation")
    seeds = generate_fictional_seed_dataframe(3, 42)
    budget = BudgetTracker(allow_budget_override=False)
    state = create_initial_run_state(
        "run-pytest-check",
        {
            "model": DEFAULT_GEMINI_MODEL,
            "multiplier": 1,
            "seedRowLimit": 3,
            "shuffleSeed": False,
            "allowBudgetOverride": False,
        },
        seed_row_count=3,
    )

    system = create_deep_agent(
        run_state=state,
        domain=domain,
        seed_rows=seeds,
        llm_client=LLMClient(model=DEFAULT_GEMINI_MODEL, budget_tracker=budget),
        budget_tracker=budget,
        root_dir=tmp_path,
    )

    assert sorted(system["supervisor"]["tools"].keys()) == [
        "read_user_feedback",
        "save_run_report",
        "task",
        "write_todos",
    ]
    subagents = system["supervisor"]["subagents"]
    assert list(subagents["profiler"]["tools"].keys()) == ["profile_seed"]
    assert sorted(subagents["generation_runner"]["tools"].keys()) == [
        "refine_flagged_rows",
        "run_augmentation",
    ]
    assert sorted(subagents["qa_evaluator"]["tools"].keys()) == [
        "augmentation_quality_report",
        "flag_low_quality_rows",
        "get_validation_report",
        "run_llm_judge",
    ]

    with pytest.raises(PermissionError, match="not authorized"):
        system["invoke_tool"]("profiler", "run_augmentation", {})


def test_4_validation_rules_and_quality_evaluation_metrics() -> None:
    domain = get_domain("clinical_ae_augmentation")
    sev_spec = next(c for c in domain.generated_columns if c.name == "ae_severity")
    nar_spec = next(c for c in domain.generated_columns if c.name == "ae_narrative")

    assert validate_value(sev_spec, "")["status"] == "fail"
    assert validate_value(sev_spec, "unknown")["status"] == "fail"
    assert validate_value(sev_spec, "moderate")["status"] == "pass"
    assert (
        validate_value(nar_spec, "Short nausea note.", {"adverse_event_term": "nausea"})["status"]
        == "fail"
    )

    valid_narrative = (
        "Fictional participant in Arm A experienced mild nausea shortly after first dose; "
        "symptoms subsided spontaneously without study-drug modification and the participant "
        "recovered completely."
    )
    rows = [
        {
            "augmented_id": "aug-00000",
            "seed_record_id": "FICT-SEED-0001",
            "trial_arm": "Arm A",
            "age_band": "35-49",
            "sex": "Female",
            "primary_comorbidity": "None",
            "adverse_event_term": "nausea",
            "ae_severity": "mild",
            "ae_narrative": valid_narrative,
            "ae_outcome": "recovered",
            "ae_action_taken": "none",
            "generation_variant": "v1",
        },
        {
            "augmented_id": "aug-00001",
            "seed_record_id": "FICT-SEED-0001",
            "trial_arm": "Arm A",
            "age_band": "35-49",
            "sex": "Female",
            "primary_comorbidity": "None",
            "adverse_event_term": "nausea",
            "ae_severity": "mild",
            "ae_narrative": valid_narrative,
            "ae_outcome": "recovered",
            "ae_action_taken": "none",
            "generation_variant": "v1",
        },
    ]

    row_vals = validate_dataframe(domain, rows)
    assert row_vals[0]["status"] == "pass"
    assert row_vals[1]["status"] == "warn"  # duplicate narrative warning

    summary = summarize(row_vals, domain)
    assert summary["rulePassRate"] == 1.0
    assert duplicate_stats(rows)["exactDuplicateCount"] == 1
    assert diversity_score(rows)["meanPairwiseJaccardDistance"] == 0.0
    assert distribution_comparison(domain, [rows[0]], rows)["maxDriftPct"] == 0.0
    assert augmentation_report(domain, [rows[0]], rows)["effectiveMultiplier"] == 2.0


def test_5_budget_guardrails_pydantic_parsing_and_missing_credentials() -> None:
    b_std = BudgetTracker(allow_budget_override=False)
    b_std.check_planned_calls(390)

    with pytest.raises(BudgetRefusalError) as exc_rec:
        BudgetTracker(allow_budget_override=False).check_planned_calls(450)
    assert exc_rec.value.recoverable is True
    assert exc_rec.value.limit == DEFAULT_BUDGET

    b_ovr = BudgetTracker(allow_budget_override=True)
    b_ovr.check_planned_calls(550)

    with pytest.raises(BudgetRefusalError) as exc_hard:
        BudgetTracker(allow_budget_override=True).check_planned_calls(605)
    assert exc_hard.value.recoverable is False
    assert exc_hard.value.limit == HARD_CAP

    missing_client = LLMClient(api_key_override="")
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is not configured"):
        missing_client.ensure_ready()

    fenced_json = (
        '```json\n{"ae_severity":"mild","ae_narrative":"'
        + ("a" * 150)
        + '","ae_outcome":"recovered","ae_action_taken":"none"}\n```'
    )
    parsed = parse_structured_clinical_output(fenced_json)
    assert parsed.ae_severity == "mild"

    with pytest.raises(ValueError, match="Malformed JSON"):
        parse_structured_clinical_output("{broken")

    with pytest.raises(Exception):
        parse_structured_judge_output('{"grounding_score": 4.5, "quality_score": 5, "critique": "x"}')


def test_6_live_gemini_multi_agent_execution_and_dot_trace(tmp_path: Path) -> None:
    api_key = os.environ.get(GEMINI_API_KEY_ENV, "").strip()
    if not api_key or api_key == "MY_GEMINI_API_KEY":
        pytest.skip("GEMINI_API_KEY not set in environment")

    live_model = os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
    seeds = generate_fictional_seed_dataframe(2, 42)
    run = execute_augmentation_run(
        config={
            "model": live_model,
            "multiplier": 1,
            "seedRowLimit": 2,
            "shuffleSeed": False,
            "allowBudgetOverride": False,
        },
        seed_rows=seeds,
        root_dir=tmp_path,
    )

    assert run["status"] == "awaiting_human_review"
    assert len(run["records"]) == 2
    assert run["qualityReport"]["validation"]["rulePassRate"] > 0
    assert run["qualityReport"]["judge"]["meanGroundingScore"] is not None
    assert run["subAgents"]["profiler"]["callsExecuted"] >= 1
    assert run["subAgents"]["generation_runner"]["callsExecuted"] >= 1
    assert run["subAgents"]["qa_evaluator"]["callsExecuted"] >= 4
    assert "digraph AgenticClinicalAugmentation" in run["dotGraph"]
    assert (tmp_path / "runtime" / "logs" / f"{run['runId']}.dot").exists()
    verdict_bullets = [
        line.strip()
        for line in (run.get("verdictRationale") or "").splitlines()
        if re.match(r"^[-*•]\s+", line.strip())
    ]
    assert len(verdict_bullets) >= 2


def test_7_schema_agnostic_csv_validation_dynamic_domain_and_anti_copy_paste() -> None:
    custom_csv = "\n".join(
        [
            "order_id,customer_tier,product_category,monthly_spend_usd,support_ticket_summary",
            'ORD-901,Enterprise,Cloud Storage,4200,"Intermittent webhook retry spike during nightly backup sync across multi-region buckets after policy update."',
            'ORD-902,Growth,Analytics Suite,890,"Dashboard export latency exceeded threshold when filtering ninety-day cohort retention metrics."',
        ]
    )

    ok, errs, cleaned = validate_seed_csv_content(custom_csv)
    assert ok is True
    assert errs == []
    assert len(cleaned) == 2
    headers = list(cleaned.columns)
    assert is_clinical_ae_schema(headers) is False

    ok_dup, _, _ = validate_seed_csv_content("col_a,col_a\n1,2\n")
    assert ok_dup is False

    dyn_domain = sanitize_inferred_domain(
        {
            "name": "SaaS Order Ticket Augmentation",
            "title": "SaaS Order Ticket Augmentation",
            "description": "Augments enterprise support order tickets.",
            "variationDimensions": [
                {
                    "name": "order_id",
                    "description": "Escalation urgency posture",
                    "values": ["routine triage", "priority escalation", "executive incident"],
                }
            ],
            "generatedColumns": [
                {
                    "name": "customer_tier",
                    "dtype": "categorical",
                    "description": "Assigned resolution priority",
                    "allowedValues": ["Low", "Medium", "High"],
                },
                {
                    "name": "resolution_outcome",
                    "dtype": "categorical",
                    "description": "Ticket resolution disposition",
                    "allowedValues": ["resolved", "mitigated", "escalated"],
                },
                {
                    "name": "support_ticket_summary",
                    "dtype": "text",
                    "description": "Synthesized engineering investigation narrative",
                },
            ],
        },
        headers,
    )

    assert list(dyn_domain.seed_columns) == headers
    assert len(dyn_domain.variation_dimensions) == 3
    assert len(dyn_domain.generated_columns) == 3
    for col in dyn_domain.generated_columns:
        assert col.name not in headers

    fallback = build_fallback_dynamic_domain(headers)
    assert len(fallback.variation_dimensions) == 3
    assert any(c.dtype == "text" for c in fallback.generated_columns)

    text_spec = next(c for c in dyn_domain.generated_columns if c.dtype == "text")
    long_seed = (
        "Intermittent webhook retry spike during nightly backup sync across multi-region buckets "
        "after policy update requiring immediate engineering review."
    )
    copy_check = validate_value(text_spec, long_seed, {"support_ticket_summary": long_seed})
    assert copy_check["status"] == "fail"


def test_8_live_gemini_custom_non_clinical_csv_multi_agent_run(tmp_path: Path) -> None:
    api_key = os.environ.get(GEMINI_API_KEY_ENV, "").strip()
    if not api_key or api_key == "MY_GEMINI_API_KEY":
        pytest.skip("GEMINI_API_KEY not set in environment")

    live_model = os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
    custom_csv = "\n".join(
        [
            "ticket_code,account_plan,module_area,arr_usd,reported_symptom",
            'TCK-7701,Enterprise,Billing API,48000,"Invoice webhook payload intermittently dropped tax line items for multi-currency subscriptions"',
            'TCK-7702,Business,SSO Gateway,14500,"SAML assertion clock-skew validation rejected login attempts from federated EU identity provider"',
        ]
    )
    ok, errs, cleaned_df = validate_seed_csv_content(custom_csv)
    assert ok is True, f"Unexpected validation errors: {errs}"

    run = execute_augmentation_run(
        config={
            "model": live_model,
            "multiplier": 1,
            "seedRowLimit": 2,
            "shuffleSeed": False,
            "allowBudgetOverride": False,
        },
        seed_rows=cleaned_df,
        root_dir=tmp_path,
    )

    assert run["status"] == "awaiting_human_review"
    assert len(run["records"]) == 2
    assert run.get("domain") is not None
    assert run["domain"]["name"] != "clinical_ae_augmentation"
    assert run["subAgents"]["profiler"]["llmCallsExecuted"] >= 1
    custom_bullets = [
        line.strip()
        for line in (run.get("verdictRationale") or "").splitlines()
        if re.match(r"^[-*•]\s+", line.strip())
    ]
    assert len(custom_bullets) >= 2

    gen_cols = [c["name"] for c in run["domain"]["generatedColumns"]]
    for rec in run["records"]:
        assert rec["seed_record_id"] in {"TCK-7701", "TCK-7702"}
        for seed_col in cleaned_df.columns:
            assert str(rec.get(seed_col, "")).strip() != ""
        for gen_col in gen_cols:
            val = str(rec.get(gen_col, "")).strip()
            assert val != ""
            assert val.lower() != str(rec.get("reported_symptom", "")).strip().lower()
        assert isinstance(rec.get("judge_grounding_score"), int)
        assert 1 <= rec["judge_grounding_score"] <= 5

    exported = pd.read_csv(run["generatedCsvPath"])
    assert len(exported) == 2
    for col in [*cleaned_df.columns, *gen_cols]:
        assert col in exported.columns

