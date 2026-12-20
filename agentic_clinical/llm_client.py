from __future__ import annotations

import concurrent.futures
import itertools
import json
import os
import random
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

import pandas as pd
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, field_validator

from .domains import (
    CLINICAL_AE_AUGMENTATION,
    DomainConfig,
    is_clinical_ae_schema,
    sanitize_inferred_domain,
)
from .seed_generator import (
    detect_seed_id_column,
    extract_seed_headers,
    resolve_seed_record_id,
)
from .validation import validate_dataframe

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_API_KEY_ENV = "GEMINI_API_KEY"

AVAILABLE_GEMINI_MODELS: Tuple[Dict[str, str], ...] = (
    {
        "id": "gemini-2.5-flash",
        "label": "Gemini 2.5 Flash (gemini-2.5-flash)",
        "description": "Recommended balance of domain grounding, structured JSON reliability, and speed.",
    },
    {
        "id": "gemini-2.5-flash-lite",
        "label": "Gemini 2.5 Flash Lite (gemini-2.5-flash-lite)",
        "description": "High-throughput, low-latency generation for larger record batches.",
    },
    {
        "id": "gemini-helium",
        "label": "Gemini 4 Flash (gemini-helium)",
        "description": "Gemini 4 Flash alias for Google AI Studio & Vertex preview environments.",
    },
    {
        "id": "gemini-3.5-flash-lite",
        "label": "Gemini 3.5 Flash Lite (gemini-3.5-flash-lite)",
        "description": "Fast Gemini 3.5 Flash Lite model option.",
    },
)

DEFAULT_BUDGET = 400
HARD_CAP = 600
MAX_REFINEMENT_ITERATIONS = 2


class GeneratedClinicalFields(BaseModel):
    ae_severity: Literal["mild", "moderate", "severe"] = Field(
        description="Must be one of: mild, moderate, severe"
    )
    ae_narrative: str = Field(
        min_length=1,
        description=(
            "Fictional clinical adverse-event narrative between 160 and 750 characters "
            "that explicitly mentions adverse_event_term without unsupported lab numbers."
        ),
    )
    ae_outcome: Literal["recovered", "recovering", "ongoing"] = Field(
        description="Must be one of: recovered, recovering, ongoing"
    )
    ae_action_taken: Literal[
        "none",
        "dose reduced",
        "drug interrupted",
        "drug withdrawn",
        "concomitant medication given",
    ] = Field(
        description=(
            "Must be one of: none, dose reduced, drug interrupted, drug withdrawn, "
            "concomitant medication given"
        )
    )

    @field_validator("ae_severity", "ae_outcome", "ae_action_taken", mode="before")
    @classmethod
    def _normalize_lower(cls, v: Any) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("Categorical field must be a non-empty string")
        return v.strip().lower()

    @field_validator("ae_narrative", mode="before")
    @classmethod
    def _normalize_text(cls, v: Any) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("ae_narrative must be a non-empty string")
        return v.strip()


class JudgeScoreOutput(BaseModel):
    grounding_score: int = Field(ge=1, le=5)
    quality_score: int = Field(ge=1, le=5)
    critique: str = Field(min_length=1)

    @field_validator("grounding_score", "quality_score", mode="before")
    @classmethod
    def _strict_int(cls, v: Any) -> int:
        if isinstance(v, bool):
            raise ValueError("Score must be an integer 1..5, not bool")
        if isinstance(v, float) and not v.is_integer():
            raise ValueError("Score must be an integer 1..5")
        iv = int(v)
        if iv < 1 or iv > 5:
            raise ValueError("Score must be between 1 and 5")
        return iv


class BudgetRefusalError(RuntimeError):
    def __init__(self, message: str, recoverable: bool, requested_calls: int, limit: int) -> None:
        super().__init__(message)
        self.recoverable = recoverable
        self.requested_calls = requested_calls
        self.limit = limit


class BudgetTracker:
    def __init__(
        self,
        allow_budget_override: bool = False,
        default_budget: int = DEFAULT_BUDGET,
        hard_cap: int = HARD_CAP,
    ) -> None:
        self.allow_budget_override = allow_budget_override
        self.default_budget = default_budget
        self.hard_cap = hard_cap
        self.estimated_total_calls = 0
        self.generation_calls = 0
        self.retry_calls = 0
        self.orchestration_calls = 0
        self.judging_calls = 0
        self._lock = threading.Lock()

    @property
    def active_limit(self) -> int:
        return self.hard_cap if self.allow_budget_override else self.default_budget

    @property
    def total_calls(self) -> int:
        return (
            self.generation_calls
            + self.retry_calls
            + self.orchestration_calls
            + self.judging_calls
        )

    def check_planned_calls(self, additional_estimated_calls: int) -> None:
        with self._lock:
            projected = self.total_calls + additional_estimated_calls
            self.estimated_total_calls = max(self.estimated_total_calls, projected)

            if projected > self.hard_cap:
                raise BudgetRefusalError(
                    f"Requested workload ({projected} estimated Gemini calls) exceeds the maximum "
                    f"limit of {self.hard_cap} calls. Reduce the multiplier or number of seed rows.",
                    recoverable=False,
                    requested_calls=projected,
                    limit=self.hard_cap,
                )

            if projected > self.default_budget and not self.allow_budget_override:
                raise BudgetRefusalError(
                    f"Requested workload ({projected} estimated Gemini calls) exceeds the standard "
                    f"{self.default_budget}-call budget. Enable the extended budget option "
                    f"(up to {self.hard_cap}) or reduce the multiplier.",
                    recoverable=True,
                    requested_calls=projected,
                    limit=self.default_budget,
                )

    def consume(
        self,
        category: Literal["generation", "retry", "orchestration", "judging"],
        count: int = 1,
    ) -> None:
        with self._lock:
            next_total = self.total_calls + count
            if next_total > self.hard_cap:
                raise BudgetRefusalError(
                    f"Hard call limit reached ({next_total}/{self.hard_cap} calls).",
                    recoverable=False,
                    requested_calls=next_total,
                    limit=self.hard_cap,
                )
            if next_total > self.default_budget and not self.allow_budget_override:
                raise BudgetRefusalError(
                    f"Standard budget limit reached ({next_total}/{self.default_budget} calls).",
                    recoverable=True,
                    requested_calls=next_total,
                    limit=self.default_budget,
                )

            if category == "generation":
                self.generation_calls += count
            elif category == "retry":
                self.retry_calls += count
            elif category == "orchestration":
                self.orchestration_calls += count
            elif category == "judging":
                self.judging_calls += count

    def snapshot(self) -> Dict[str, Any]:
        return {
            "defaultBudget": self.default_budget,
            "hardCap": self.hard_cap,
            "allowBudgetOverride": self.allow_budget_override,
            "estimatedTotalCalls": self.estimated_total_calls,
            "generationCalls": self.generation_calls,
            "retryCalls": self.retry_calls,
            "orchestrationCalls": self.orchestration_calls,
            "judgingCalls": self.judging_calls,
            "totalCalls": self.total_calls,
        }


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    if not raw_text or not raw_text.strip():
        raise ValueError("Empty response received from Gemini")

    candidate = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", candidate, flags=re.IGNORECASE)
    if fence:
        candidate = fence.group(1).strip()
    else:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            candidate = candidate[start : end + 1]

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in structured output: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("Structured output must be a JSON object")
    return parsed


def build_dynamic_json_schema(domain: DomainConfig) -> Dict[str, Any]:
    properties: Dict[str, Dict[str, Any]] = {}
    required: List[str] = []

    for spec in domain.generated_columns:
        required.append(spec.name)
        if spec.dtype == "categorical" and spec.allowed_values:
            properties[spec.name] = {
                "type": "string",
                "enum": list(spec.allowed_values),
                "description": (
                    f"{spec.description}. Must be one of: {', '.join(spec.allowed_values)}"
                ),
            }
        else:
            min_len = spec.min_length if spec.min_length is not None else 120
            max_len = spec.max_length if spec.max_length is not None else 850
            properties[spec.name] = {
                "type": "string",
                "description": (
                    f"{spec.description} "
                    f"(Target length: {max(min_len + 30, 150)} to {min(max_len - 100, 750)} characters)."
                ),
            }

    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }


DOMAIN_INFERENCE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {
            "type": "string",
            "description": "Concise snake_case domain identifier, e.g. ecommerce_order_augmentation",
        },
        "title": {
            "type": "string",
            "description": "Clear human-readable domain title (4-8 words) describing the dataset augmentation",
        },
        "description": {
            "type": "string",
            "description": "1-sentence summary of what synthetic fields and scenarios are synthesized from the seed CSV",
        },
        "variationDimensions": {
            "type": "array",
            "description": "Exactly 3 domain-appropriate variation dimensions to diversify augmented variants",
            "items": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "snake_case dimension name that does NOT match any seed column name",
                    },
                    "description": {
                        "type": "string",
                        "description": "What scenario axis this dimension controls",
                    },
                    "values": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "3 distinct scenario values for this variation dimension",
                    },
                },
                "required": ["name", "description", "values"],
            },
        },
        "generatedColumns": {
            "type": "array",
            "description": (
                "Exactly 4 NEW synthetic columns to generate (3 categorical columns + 1 rich text narrative column) "
                "whose names do NOT collide with seed columns"
            ),
            "items": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "snake_case column name that does NOT exist in the uploaded seed CSV",
                    },
                    "dtype": {
                        "type": "string",
                        "enum": ["categorical", "text"],
                        "description": "Use categorical for 3 classification fields and text for 1 detailed narrative field",
                    },
                    "description": {
                        "type": "string",
                        "description": "Clear domain meaning and grounding constraint for this synthetic field",
                    },
                    "allowedValues": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "For categorical columns only: 3 to 5 concise lowercase category labels",
                    },
                },
                "required": ["name", "dtype", "description"],
            },
        },
    },
    "required": ["name", "title", "description", "variationDimensions", "generatedColumns"],
}


def parse_structured_generated_output(raw_text: str, domain: DomainConfig) -> Dict[str, str]:
    obj = _extract_json_object(raw_text)
    result: Dict[str, str] = {}

    for spec in domain.generated_columns:
        key = spec.name
        if key not in obj or obj[key] is None:
            raise ValueError(f'Missing required field "{key}" in structured output')
        if not isinstance(obj[key], str):
            raise ValueError(f'Field "{key}" must be a string, received {type(obj[key]).__name__}')
        trimmed = obj[key].strip()
        if not trimmed:
            raise ValueError(f'Field "{key}" cannot be empty')

        if spec.dtype == "categorical":
            lowered = trimmed.lower()
            if spec.allowed_values:
                canonical = next(
                    (a for a in spec.allowed_values if a.lower() == lowered),
                    lowered,
                )
                result[key] = canonical
            else:
                result[key] = lowered
        else:
            result[key] = trimmed

    return result


def parse_structured_clinical_output(raw_text: str) -> GeneratedClinicalFields:
    parsed = parse_structured_generated_output(raw_text, CLINICAL_AE_AUGMENTATION)
    return GeneratedClinicalFields.model_validate(parsed)


def parse_structured_judge_output(raw_text: str) -> JudgeScoreOutput:
    data = _extract_json_object(raw_text)
    return JudgeScoreOutput.model_validate(data)


def _sample_variations(
    domain: DomainConfig,
    num_records: int,
    rng: random.Random,
) -> List[Dict[str, str]]:
    dim_names = [d.name for d in domain.variation_dimensions]
    value_lists = [d.values for d in domain.variation_dimensions]
    combos = [dict(zip(dim_names, prod)) for prod in itertools.product(*value_lists)]
    rng.shuffle(combos)
    return [combos[i % len(combos)] for i in range(num_records)]


def _build_dynamic_record_prompt(
    domain: DomainConfig,
    seed: Dict[str, Any],
    seed_record_id: str,
    variations: Dict[str, str],
    critique: Optional[str] = None,
    human_feedback: Optional[str] = None,
    variant_index: int = 0,
) -> str:
    is_clinical = domain.name == "clinical_ae_augmentation"
    lines: List[str] = [
        f'Synthesize a realistic, domain-authentic augmented record for "{domain.title}" grounded strictly in this seed row:',
        f"- seed_record_id: {seed_record_id}",
    ]

    for col in domain.seed_columns:
        if col == "record_id" and seed_record_id == str(seed.get(col, "")):
            continue
        lines.append(f"- {col}: {seed.get(col, '')}")

    lines.extend(["", f"Required Variation Profile (Variant #{variant_index + 1}):"])
    for dim in domain.variation_dimensions:
        val = variations.get(dim.name) or dim.values[0]
        lines.append(f"- {dim.name}: {val}")

    lines.extend(["", "Strict Field Constraints:"])
    for idx, spec in enumerate(domain.generated_columns, start=1):
        if spec.dtype == "categorical" and spec.allowed_values:
            allowed_str = ", ".join(f'"{v}"' for v in spec.allowed_values)
            extra = ""
            if is_clinical and spec.name == "ae_action_taken":
                extra = (
                    ' (coherent with ae_severity: severe events require study-drug action rather than "none"; '
                    'mild events should not cause "drug withdrawn")'
                )
            lines.append(
                f"{idx}. {spec.name} ({spec.description}) MUST be one of: {allowed_str}{extra}."
            )
        else:
            min_len = spec.min_length if spec.min_length is not None else 100
            max_len = spec.max_length if spec.max_length is not None else 1000
            target_min = max(min_len + 50, 160)
            target_max = min(max_len - 250, 700)
            mention_clause = ""
            if spec.must_mention_column and seed.get(spec.must_mention_column):
                mention_clause = (
                    f', MUST explicitly include the exact phrase "{seed[spec.must_mention_column]}"'
                )
            lab_clause = (
                ", and MUST NOT invent unsupported quantitative laboratory values or blood pressure numbers"
                if is_clinical
                else ""
            )
            lines.append(
                f"{idx}. {spec.name} ({spec.description}) MUST be {target_min} to {target_max} characters long"
                f"{mention_clause}, reflect the variation profile naturally, synthesize rich new domain insight "
                f"rather than copy-pasting raw seed cells{lab_clause}."
            )

    if critique:
        lines.extend(["", f"QA Refinement Critique to fix from prior attempt: {critique}"])
    if human_feedback:
        lines.extend(["", f"Human Reviewer Guidance: {human_feedback}"])

    field_names = ", ".join(c.name for c in domain.generated_columns)
    lines.extend(["", f"Return ONLY a valid JSON object containing: {field_names}."])
    return "\n".join(lines)


class LLMClient:
    """Pure Google Gemini LLMClient powered by the official `google-genai` Python SDK."""

    def __init__(
        self,
        model: Optional[str] = None,
        api_key_override: Optional[str] = None,
        timeout_sec: float = 30.0,
        max_retries: int = 2,
        base_backoff_sec: float = 0.5,
        concurrency: int = 6,
        budget_tracker: Optional[BudgetTracker] = None,
    ) -> None:
        env_model = os.environ.get("GEMINI_MODEL", "").strip()
        self.model_name = (model or "").strip() or env_model or DEFAULT_GEMINI_MODEL
        self._api_key_override = api_key_override
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.base_backoff_sec = base_backoff_sec
        self.concurrency = concurrency
        self.budget = budget_tracker
        self._client: Optional[genai.Client] = None
        self._client_lock = threading.Lock()

    def _resolve_api_key(self) -> str:
        if self._api_key_override is not None:
            return self._api_key_override
        return os.environ.get(GEMINI_API_KEY_ENV, "")

    def ensure_ready(self) -> None:
        if not self.model_name or not self.model_name.strip():
            raise ValueError("Gemini model identifier cannot be empty.")
        key = self._resolve_api_key().strip()
        if not key or key == "MY_GEMINI_API_KEY":
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in your .env file."
            )

    def _get_client(self) -> genai.Client:
        with self._client_lock:
            if self._client is None:
                self.ensure_ready()
                self._client = genai.Client(api_key=self._resolve_api_key().strip())
            return self._client

    def _invoke_structured_raw(
        self,
        system_instruction: str,
        prompt: str,
        schema_or_cls: Union[type[BaseModel], Dict[str, Any]],
    ) -> str:
        client = self._get_client()
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=schema_or_cls,
            temperature=0.4,
        )

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                client.models.generate_content,
                model=self.model_name,
                contents=prompt,
                config=config,
            )
            try:
                response = future.result(timeout=self.timeout_sec)
            except concurrent.futures.TimeoutError as exc:
                raise TimeoutError(
                    f"Gemini request timed out after {self.timeout_sec}s ({self.model_name})"
                ) from exc

        text = getattr(response, "text", None) or ""
        if not text.strip():
            raise RuntimeError("Gemini returned an empty response")
        return text

    def _call_with_retries(
        self,
        category: Literal["generation", "judging", "orchestration"],
        fn: Callable[[], Any],
    ) -> Tuple[Any, int]:
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                if self.budget is not None:
                    self.budget.consume(category if attempt == 0 else "retry", 1)
                val = fn()
                return val, attempt
            except BudgetRefusalError:
                raise
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(self.base_backoff_sec * (2**attempt))
        assert last_err is not None
        raise last_err

    def infer_domain_config(
        self,
        seed_headers: Sequence[str],
        sample_rows: Sequence[Dict[str, Any]],
    ) -> DomainConfig:
        """
        Dynamically profiles an arbitrary user-uploaded CSV schema and uses Gemini
        to synthesize domain-tailored variation dimensions and augmentation columns.
        """
        if is_clinical_ae_schema(seed_headers):
            return CLINICAL_AE_AUGMENTATION

        self.ensure_ready()
        if self.budget is not None and self.budget.total_calls + 1 > self.budget.active_limit:
            return sanitize_inferred_domain(None, seed_headers)

        sys_inst = (
            "You are a principal synthetic data architect. Analyze the uploaded CSV columns and sample rows, "
            "infer the business or scientific domain, and design 3 realistic scenario variation dimensions plus "
            "4 NEW complementary synthetic columns (3 categorical columns with 3-5 lowercase allowedValues + "
            "1 rich text narrative column) for data augmentation. Never reuse any existing seed column name."
        )
        prompt = "\n".join(
            [
                f"Uploaded Seed CSV Columns ({len(seed_headers)}): {', '.join(seed_headers)}",
                "",
                "Sample Rows (up to 5):",
                json.dumps(list(sample_rows[:5]), indent=2),
                "",
                "Design a domain-tailored synthetic data augmentation schema that enriches each row with "
                "3 categorical attributes and 1 detailed narrative/synthesis text attribute grounded in the seed values.",
            ]
        )

        try:

            def _attempt() -> Dict[str, Any]:
                raw = self._invoke_structured_raw(sys_inst, prompt, DOMAIN_INFERENCE_SCHEMA)
                return _extract_json_object(raw)

            parsed, _ = self._call_with_retries("orchestration", _attempt)
            return sanitize_inferred_domain(parsed, seed_headers)
        except BudgetRefusalError:
            raise
        except Exception:
            return sanitize_inferred_domain(None, seed_headers)

    def generate_text_summary(self, system_instruction: str, payload: Dict[str, Any]) -> Optional[str]:
        self.ensure_ready()
        if self.budget is not None:
            if self.budget.total_calls + 1 > self.budget.active_limit:
                return None
            self.budget.consume("orchestration", 1)
        client = self._get_client()
        resp = client.models.generate_content(
            model=self.model_name,
            contents=json.dumps(payload),
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.2,
            ),
        )
        return (getattr(resp, "text", None) or "").strip() or None

    def generate_augmented(
        self,
        domain: DomainConfig,
        seed_df: pd.DataFrame | List[Dict[str, Any]],
        num_records: int,
        shuffle_seed: bool = False,
        human_feedback: Optional[str] = None,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        seed_rows = (
            seed_df.to_dict(orient="records")
            if isinstance(seed_df, pd.DataFrame)
            else list(seed_df)
        )
        if not seed_rows:
            raise ValueError("Seed dataset is empty; cannot generate synthetic records.")
        if not isinstance(num_records, int) or num_records < 1:
            raise ValueError(f"Invalid target record count ({num_records}); must be >= 1.")

        self.ensure_ready()
        if self.budget is not None:
            self.budget.check_planned_calls(num_records)

        seed_headers = (
            list(domain.seed_columns) if domain.seed_columns else extract_seed_headers(seed_rows)
        )
        id_col = detect_seed_id_column(seed_headers, seed_rows)
        indexed_seeds = [
            {
                "row": row,
                "seed_record_id": resolve_seed_record_id(row, idx, id_col),
            }
            for idx, row in enumerate(seed_rows)
        ]

        rng = random.Random(42)
        ordered_seeds = list(indexed_seeds)
        if shuffle_seed:
            rng.shuffle(ordered_seeds)

        variations_list = _sample_variations(domain, num_records, rng)
        dynamic_schema = build_dynamic_json_schema(domain)

        tasks = [
            {
                "index": idx,
                "augmented_id": f"aug-{idx:05d}",
                "seed": ordered_seeds[idx % len(ordered_seeds)]["row"],
                "seed_record_id": ordered_seeds[idx % len(ordered_seeds)]["seed_record_id"],
                "variations": variations_list[idx],
            }
            for idx in range(num_records)
        ]

        sys_inst = (
            f'You are a domain-specialist synthetic data generator for "{domain.title}". '
            "Output strictly valid JSON matching the requested schema. "
            "Synthesize coherent, realistic augmented attributes grounded in the seed record "
            "without copy-pasting raw seed cells."
        )

        generated_by_idx: Dict[int, Dict[str, Any]] = {}
        errors: List[str] = []
        failed_count = 0
        calls_used = 0
        retries_used = 0
        completed = 0
        lock = threading.Lock()

        def _process_task(task: Dict[str, Any]) -> None:
            nonlocal failed_count, calls_used, retries_used, completed
            try:
                prompt = _build_dynamic_record_prompt(
                    domain,
                    task["seed"],
                    task["seed_record_id"],
                    task["variations"],
                    critique=None,
                    human_feedback=human_feedback,
                    variant_index=task["index"],
                )

                def _attempt() -> Dict[str, str]:
                    raw = self._invoke_structured_raw(sys_inst, prompt, dynamic_schema)
                    return parse_structured_generated_output(raw, domain)

                fields, retries = self._call_with_retries("generation", _attempt)
                variant_str = " | ".join(
                    task["variations"].get(d.name, "")
                    for d in domain.variation_dimensions
                    if task["variations"].get(d.name, "")
                )
                ts = datetime.now(timezone.utc).isoformat()

                record = {
                    **task["seed"],
                    **task["variations"],
                    **fields,
                    "augmented_id": task["augmented_id"],
                    "seed_record_id": task["seed_record_id"],
                    "generation_variant": variant_str,
                    "generated_fields": ",".join(c.name for c in domain.generated_columns),
                    "generated_by_model": self.model_name,
                    "generation_timestamp": ts,
                    "source_columns": ",".join(domain.seed_columns),
                    "validation_status": "pass",
                    "validation_message": "",
                    "judge_grounding_score": None,
                    "judge_quality_score": None,
                    "judge_rationale": None,
                    "refinement_iteration": 0,
                }
                with lock:
                    calls_used += 1 + retries
                    retries_used += retries
                    generated_by_idx[task["index"]] = record
            except BudgetRefusalError:
                raise
            except Exception as exc:
                # Never fabricate replacement data when live inference fails
                with lock:
                    failed_count += 1
                    errors.append(
                        f"Record {task['augmented_id']} (seed {task['seed_record_id']}) failed: {exc}"
                    )
            finally:
                with lock:
                    completed += 1
                    curr = completed
                if on_progress is not None:
                    on_progress(curr, len(tasks))

        workers = min(self.concurrency, len(tasks))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_process_task, t) for t in tasks]
            for fut in concurrent.futures.as_completed(futures):
                fut.result()

        ordered_records = [generated_by_idx[k] for k in sorted(generated_by_idx.keys())]
        validations = validate_dataframe(domain, ordered_records)
        for rec, val in zip(ordered_records, validations):
            rec["validation_status"] = val["status"]
            rec["validation_message"] = val["message"]

        df_out = pd.DataFrame(ordered_records)
        metrics = {
            "records": ordered_records,
            "failedCount": failed_count,
            "errors": errors,
            "callsUsed": calls_used,
            "retriesUsed": retries_used,
        }
        return df_out, metrics

    def regenerate_flagged_rows(
        self,
        domain: DomainConfig,
        existing_records: List[Dict[str, Any]],
        seed_rows_by_id: Dict[str, Dict[str, Any]],
        flagged_rows: List[Dict[str, Any]],
        iteration: int = 1,
        human_feedback: Optional[str] = None,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        if not flagged_rows:
            return {
                "records": [dict(r) for r in existing_records],
                "regeneratedCount": 0,
                "failedCount": 0,
                "errors": [],
            }

        self.ensure_ready()
        if self.budget is not None:
            self.budget.check_planned_calls(len(flagged_rows))

        flagged_by_id = {f["augmented_id"]: f for f in flagged_rows}
        updated_records = [dict(r) for r in existing_records]
        indices_to_refine = [
            idx for idx, rec in enumerate(updated_records) if rec["augmented_id"] in flagged_by_id
        ]

        dynamic_schema = build_dynamic_json_schema(domain)
        sys_inst = (
            f'You are a senior synthetic data QA specialist refining flagged records for "{domain.title}". '
            "Resolve every QA critique point while strictly grounding all fields in the seed record and schema constraints."
        )

        regenerated_count = 0
        failed_count = 0
        errors: List[str] = []
        completed = 0
        lock = threading.Lock()

        def _refine_index(row_idx: int) -> None:
            nonlocal regenerated_count, failed_count, completed
            original = updated_records[row_idx]
            flag_info = flagged_by_id[original["augmented_id"]]
            reconstructed_seed = {
                col: str(original.get(col, "")) for col in domain.seed_columns
            }
            seed = seed_rows_by_id.get(original["seed_record_id"]) or reconstructed_seed
            variation_vals = {
                dim.name: str(original.get(dim.name) or dim.values[0])
                for dim in domain.variation_dimensions
            }

            try:
                critique_str = f"{'; '.join(flag_info['reasons'])}. {flag_info.get('critique', '')}"
                prompt = _build_dynamic_record_prompt(
                    domain,
                    seed,
                    original["seed_record_id"],
                    variation_vals,
                    critique=critique_str,
                    human_feedback=human_feedback,
                    variant_index=row_idx + iteration * 100,
                )

                def _attempt() -> Dict[str, str]:
                    raw = self._invoke_structured_raw(sys_inst, prompt, dynamic_schema)
                    return parse_structured_generated_output(raw, domain)

                fields, _ = self._call_with_retries("generation", _attempt)
                new_rec = {
                    **original,
                    **fields,
                    "augmented_id": original["augmented_id"],
                    "seed_record_id": original["seed_record_id"],
                    "generated_by_model": self.model_name,
                    "generation_timestamp": datetime.now(timezone.utc).isoformat(),
                    "refinement_iteration": iteration,
                    "judge_grounding_score": None,
                    "judge_quality_score": None,
                    "judge_rationale": None,
                }
                with lock:
                    updated_records[row_idx] = new_rec
                    regenerated_count += 1
            except BudgetRefusalError:
                raise
            except Exception as exc:
                with lock:
                    failed_count += 1
                    errors.append(f"Refinement failed for {original['augmented_id']}: {exc}")
            finally:
                with lock:
                    completed += 1
                    curr = completed
                if on_progress is not None:
                    on_progress(curr, len(indices_to_refine))

        workers = min(self.concurrency, max(1, len(indices_to_refine)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_refine_index, i) for i in indices_to_refine]
            for fut in concurrent.futures.as_completed(futures):
                fut.result()

        validations = validate_dataframe(domain, updated_records)
        for rec, val in zip(updated_records, validations):
            rec["validation_status"] = val["status"]
            rec["validation_message"] = val["message"]

        return {
            "records": updated_records,
            "regeneratedCount": regenerated_count,
            "failedCount": failed_count,
            "errors": errors,
        }

    def judge_dataframe(
        self,
        domain: DomainConfig,
        records_df: pd.DataFrame | List[Dict[str, Any]],
        value_columns: Optional[Sequence[str]] = None,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        records = (
            records_df.to_dict(orient="records")
            if isinstance(records_df, pd.DataFrame)
            else list(records_df)
        )
        if not records:
            return {
                "evaluatedCount": 0,
                "failedJudgeCalls": 0,
                "meanGroundingScore": None,
                "meanQualityScore": None,
                "lowGroundingCount": 0,
                "scoresByRecordId": {},
            }

        self.ensure_ready()
        if self.budget is not None:
            self.budget.check_planned_calls(len(records))

        cols = list(value_columns) if value_columns else [c.name for c in domain.generated_columns]
        sys_inst = (
            f'You are an independent synthetic data QA judge for "{domain.title}". '
            "Score grounding (1-5 integer) and coherence/quality (1-5 integer) strictly "
            "against the seed record attributes. Never output non-integer scores."
        )

        must_mention_spec = next(
            (c for c in domain.generated_columns if c.must_mention_column),
            None,
        )

        scores_by_id: Dict[str, Dict[str, Any]] = {}
        failed_judge = 0
        completed = 0
        lock = threading.Lock()

        def _judge_one(rec: Dict[str, Any]) -> None:
            nonlocal failed_judge, completed
            seed_snippet = "\n".join(
                f"- {col}: {rec.get(col, '')}" for col in domain.seed_columns
            )
            gen_snippet = "\n".join(f"- {col}: {rec.get(col, '')}" for col in cols)
            mention_hint = ""
            if must_mention_spec and must_mention_spec.must_mention_column:
                m_val = rec.get(must_mention_spec.must_mention_column)
                if m_val:
                    mention_hint = f'explicitly incorporates "{m_val}" and '

            prompt = "\n".join(
                [
                    f"Evaluate this synthetic augmented record against its source seed record ({domain.title}):",
                    f"Seed Context (seed_record_id: {rec.get('seed_record_id', '')}):",
                    seed_snippet,
                    f"- variation_target: {rec.get('generation_variant', '')}",
                    "",
                    "Generated Synthetic Fields:",
                    gen_snippet,
                    "",
                    "Rubric:",
                    f"- grounding_score (integer 1-5): 5 = {mention_hint}accurately reflects all seed attributes without contradiction or raw cell copy-pasting; <=3 = contradicts seed values or ignores key seed context.",
                    f"- quality_score (integer 1-5): 5 = all generated fields ({', '.join(cols)}) are mutually coherent, realistic, and high quality.",
                    "Return JSON with grounding_score, quality_score, and critique.",
                ]
            )
            try:

                def _attempt() -> JudgeScoreOutput:
                    raw = self._invoke_structured_raw(sys_inst, prompt, JudgeScoreOutput)
                    return parse_structured_judge_output(raw)

                judged, _ = self._call_with_retries("judging", _attempt)
                entry = {
                    "augmented_id": rec["augmented_id"],
                    "grounding_score": judged.grounding_score,
                    "quality_score": judged.quality_score,
                    "critique": judged.critique,
                }
                with lock:
                    scores_by_id[rec["augmented_id"]] = entry
                    rec["judge_grounding_score"] = judged.grounding_score
                    rec["judge_quality_score"] = judged.quality_score
                    rec["judge_rationale"] = judged.critique
            except BudgetRefusalError:
                raise
            except Exception:
                with lock:
                    failed_judge += 1
                    rec["judge_grounding_score"] = None
                    rec["judge_quality_score"] = None
            finally:
                with lock:
                    completed += 1
                    curr = completed
                if on_progress is not None:
                    on_progress(curr, len(records))

        workers = min(self.concurrency, len(records))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_judge_one, r) for r in records]
            for fut in concurrent.futures.as_completed(futures):
                fut.result()

        evaluated = list(scores_by_id.values())
        eval_count = len(evaluated)
        mean_ground = (
            round(sum(x["grounding_score"] for x in evaluated) / eval_count, 2)
            if eval_count > 0
            else None
        )
        mean_qual = (
            round(sum(x["quality_score"] for x in evaluated) / eval_count, 2)
            if eval_count > 0
            else None
        )
        low_ground = sum(1 for x in evaluated if x["grounding_score"] < 4)

        return {
            "evaluatedCount": eval_count,
            "failedJudgeCalls": failed_judge,
            "meanGroundingScore": mean_ground,
            "meanQualityScore": mean_qual,
            "lowGroundingCount": low_ground,
            "scoresByRecordId": scores_by_id,
        }
