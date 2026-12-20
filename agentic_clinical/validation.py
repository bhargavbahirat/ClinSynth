from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from .domains import ColumnSpec, DomainConfig

PLACEHOLDER_PATTERNS = (
    re.compile(r"\blorem\s+ipsum\b", re.IGNORECASE),
    re.compile(r"\btbd\b", re.IGNORECASE),
    re.compile(r"\btodo\b", re.IGNORECASE),
    re.compile(r"\[insert\b", re.IGNORECASE),
    re.compile(r"\bplaceholder\b", re.IGNORECASE),
    re.compile(r"^n/?a$", re.IGNORECASE),
    re.compile(r"\bsample\s+narrative\b", re.IGNORECASE),
    re.compile(r"\bdummy\s+text\b", re.IGNORECASE),
    re.compile(r"\bfill\s+in\s+here\b", re.IGNORECASE),
    re.compile(r"\bxxx+\b", re.IGNORECASE),
    re.compile(r"<[^>]*adverse_event[^>]*>", re.IGNORECASE),
)

UNSUPPORTED_LAB_PATTERN = re.compile(
    r"\b(\d{2,3}/\d{2,3}\s*mmhg|\balt\s*[:=]?\s*\d+\s*u/l|\bast\s*[:=]?\s*\d+\s*u/l|"
    r"\bcreatinine\s*[:=]?\s*\d+\.\d+\s*mg/dl|\bqtc\s*[:=]?\s*\d{3}\s*ms)\b",
    re.IGNORECASE,
)


def _merge_status(a: str, b: str) -> str:
    if a == "fail" or b == "fail":
        return "fail"
    if a == "warn" or b == "warn":
        return "warn"
    return "pass"


def resolve_primary_text_column(domain: DomainConfig) -> str:
    for col in domain.generated_columns:
        if col.dtype == "text":
            return col.name
    return domain.generated_columns[-1].name if domain.generated_columns else "ae_narrative"


def validate_value(
    spec: ColumnSpec,
    raw_value: Any,
    row_context: Optional[Dict[str, Any]] = None,
    seed_columns: Optional[Sequence[str]] = None,
    check_clinical_labs: bool = True,
) -> Dict[str, Any]:
    ctx = row_context or {}
    messages: List[str] = []
    status = "pass"

    if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)):
        return {
            "column": spec.name,
            "status": "fail",
            "messages": [f"{spec.name} is missing or null"],
        }

    value = str(raw_value).strip()
    if not value:
        return {
            "column": spec.name,
            "status": "fail",
            "messages": [f"{spec.name} is empty"],
        }

    for pattern in PLACEHOLDER_PATTERNS:
        if pattern.search(value):
            status = _merge_status(status, "fail")
            messages.append(f"{spec.name} contains placeholder or generic template text")
            break

    if spec.dtype == "categorical" and spec.allowed_values:
        if value not in spec.allowed_values:
            status = _merge_status(status, "fail")
            allowed_str = ", ".join(spec.allowed_values)
            messages.append(
                f'{spec.name} value "{value}" is outside allowed categories ({allowed_str})'
            )

    if spec.dtype == "text":
        if spec.min_length is not None and len(value) < spec.min_length:
            status = _merge_status(status, "fail")
            messages.append(
                f"{spec.name} length ({len(value)} chars) is shorter than minimum {spec.min_length} chars"
            )
        if spec.max_length is not None and len(value) > spec.max_length:
            status = _merge_status(status, "fail")
            messages.append(
                f"{spec.name} length ({len(value)} chars) exceeds maximum {spec.max_length} chars"
            )

        if spec.must_mention_column:
            req_term = str(ctx.get(spec.must_mention_column, "")).strip()
            if req_term and req_term.lower() not in value.lower():
                status = _merge_status(status, "fail")
                messages.append(
                    f'{spec.name} does not explicitly mention {spec.must_mention_column} "{req_term}"'
                )

        # Anti-copy-paste guard: synthesized text must never be a verbatim copy of a raw seed cell
        cols_to_check = list(seed_columns) if seed_columns else list(ctx.keys())
        if cols_to_check:
            norm_val = re.sub(r"\s+", " ", value).strip().lower()
            for scol in cols_to_check:
                if scol == spec.name:
                    continue
                seed_cell = re.sub(r"\s+", " ", str(ctx.get(scol, "") or "")).strip().lower()
                if len(seed_cell) >= 20 and norm_val == seed_cell:
                    status = _merge_status(status, "fail")
                    messages.append(
                        f'{spec.name} is an exact copy-paste of seed column "{scol}" instead of new synthesis'
                    )
                    break

        if check_clinical_labs and UNSUPPORTED_LAB_PATTERN.search(value):
            status = _merge_status(status, "warn")
            messages.append(
                f"{spec.name} includes specific quantitative lab/vital figures not present in seed"
            )

    return {"column": spec.name, "status": status, "messages": messages}


def validate_dataframe(
    domain: DomainConfig,
    records_df: pd.DataFrame | List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows = (
        records_df.to_dict(orient="records")
        if isinstance(records_df, pd.DataFrame)
        else list(records_df)
    )
    primary_text_col = resolve_primary_text_column(domain)
    gen_col_names = {c.name for c in domain.generated_columns}
    is_clinical = domain.name == "clinical_ae_augmentation" or (
        "ae_severity" in gen_col_names and "ae_action_taken" in gen_col_names
    )

    seen_narratives: Dict[str, int] = {}
    seen_augmented_ids = set()
    results: List[Dict[str, Any]] = []

    for idx, row in enumerate(rows):
        field_results: Dict[str, Dict[str, Any]] = {}
        row_status = "pass"
        row_messages: List[str] = []

        rec_id = str(row.get("augmented_id") or row.get("record_id") or f"row-{idx}")
        seed_id = str(row.get("seed_record_id") or row.get("record_id") or "")

        aug_id = str(row.get("augmented_id") or "").strip()
        if aug_id:
            if aug_id in seen_augmented_ids:
                row_status = _merge_status(row_status, "fail")
                row_messages.append(f'Duplicate identifier "{aug_id}" detected')
            seen_augmented_ids.add(aug_id)

        for spec in domain.generated_columns:
            f_res = validate_value(
                spec,
                row.get(spec.name),
                row,
                seed_columns=domain.seed_columns,
                check_clinical_labs=is_clinical,
            )
            field_results[spec.name] = f_res
            row_status = _merge_status(row_status, f_res["status"])
            row_messages.extend(f_res["messages"])

        if is_clinical:
            sev = str(row.get("ae_severity") or "").strip()
            action = str(row.get("ae_action_taken") or "").strip()
            if sev == "severe" and action == "none":
                row_status = _merge_status(row_status, "warn")
                msg = 'Coherence warning: severe adverse event paired with action "none"'
                row_messages.append(msg)
                if "ae_action_taken" in field_results:
                    field_results["ae_action_taken"]["status"] = _merge_status(
                        field_results["ae_action_taken"]["status"], "warn"
                    )
                    field_results["ae_action_taken"]["messages"].append(msg)
            elif sev == "mild" and action == "drug withdrawn":
                row_status = _merge_status(row_status, "warn")
                msg = 'Coherence warning: mild adverse event paired with "drug withdrawn"'
                row_messages.append(msg)
                if "ae_action_taken" in field_results:
                    field_results["ae_action_taken"]["status"] = _merge_status(
                        field_results["ae_action_taken"]["status"], "warn"
                    )
                    field_results["ae_action_taken"]["messages"].append(msg)

        narrative_norm = re.sub(
            r"\s+", " ", str(row.get(primary_text_col) or "").strip().lower()
        )
        if narrative_norm:
            if narrative_norm in seen_narratives:
                prior_idx = seen_narratives[narrative_norm]
                row_status = _merge_status(row_status, "warn")
                dup_msg = f"Exact duplicate {primary_text_col} of row {prior_idx + 1}"
                row_messages.append(dup_msg)
                if primary_text_col in field_results:
                    field_results[primary_text_col]["status"] = _merge_status(
                        field_results[primary_text_col]["status"], "warn"
                    )
                    field_results[primary_text_col]["messages"].append(dup_msg)
            else:
                seen_narratives[narrative_norm] = idx

        results.append(
            {
                "rowIndex": idx,
                "recordId": rec_id,
                "seedRecordId": seed_id,
                "status": row_status,
                "message": "; ".join(row_messages) if row_messages else "All validation checks passed",
                "fieldResults": field_results,
            }
        )

    return results


def summarize(
    row_results: List[Dict[str, Any]],
    domain: Optional[DomainConfig] = None,
) -> Dict[str, Any]:
    total = len(row_results)
    pass_count = 0
    warn_count = 0
    fail_count = 0
    failure_reasons: Dict[str, int] = {}
    warning_reasons: Dict[str, int] = {}
    field_breakdown: Dict[str, Dict[str, int]] = {}

    if domain is not None:
        for col in domain.generated_columns:
            field_breakdown[col.name] = {"pass": 0, "warn": 0, "fail": 0}

    for row in row_results:
        st = row["status"]
        if st == "pass":
            pass_count += 1
        elif st == "warn":
            warn_count += 1
        else:
            fail_count += 1

        for col_name, f_res in row["fieldResults"].items():
            if col_name not in field_breakdown:
                field_breakdown[col_name] = {"pass": 0, "warn": 0, "fail": 0}
            field_breakdown[col_name][f_res["status"]] += 1
            for msg in f_res["messages"]:
                if f_res["status"] == "fail":
                    failure_reasons[msg] = failure_reasons.get(msg, 0) + 1
                elif f_res["status"] == "warn":
                    warning_reasons[msg] = warning_reasons.get(msg, 0) + 1

    rule_pass_rate = 0.0 if total == 0 else round((total - fail_count) / total, 4)
    strict_pass_rate = 0.0 if total == 0 else round(pass_count / total, 4)

    return {
        "totalRows": total,
        "passCount": pass_count,
        "warnCount": warn_count,
        "failCount": fail_count,
        "rulePassRate": rule_pass_rate,
        "strictPassRate": strict_pass_rate,
        "failureReasons": failure_reasons,
        "warningReasons": warning_reasons,
        "fieldBreakdown": field_breakdown,
        "rowResults": row_results,
    }
