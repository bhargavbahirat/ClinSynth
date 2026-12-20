from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

RESERVED_PROVENANCE_COLUMNS: Set[str] = {
    "augmented_id",
    "seed_record_id",
    "generation_variant",
    "generated_fields",
    "generated_by_model",
    "generation_timestamp",
    "source_columns",
    "validation_status",
    "validation_message",
    "judge_grounding_score",
    "judge_quality_score",
    "judge_rationale",
    "refinement_iteration",
}


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    dtype: str  # "categorical" | "text"
    description: str
    allowed_values: Optional[Tuple[str, ...]] = None
    min_length: Optional[int] = None
    max_length: Optional[int] = None
    must_mention_column: Optional[str] = None

    def to_frontend_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "name": self.name,
            "dtype": self.dtype,
            "description": self.description,
        }
        if self.allowed_values is not None:
            payload["allowedValues"] = list(self.allowed_values)
        if self.min_length is not None:
            payload["minLength"] = self.min_length
        if self.max_length is not None:
            payload["maxLength"] = self.max_length
        if self.must_mention_column is not None:
            payload["mustMentionColumn"] = self.must_mention_column
        return payload


@dataclass(frozen=True)
class VariationDimension:
    name: str
    description: str
    values: Tuple[str, ...]

    def to_frontend_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "values": list(self.values),
        }


@dataclass(frozen=True)
class DomainConfig:
    name: str
    title: str
    description: str
    seed_columns: Tuple[str, ...]
    variation_dimensions: Tuple[VariationDimension, ...]
    generated_columns: Tuple[ColumnSpec, ...]

    def to_frontend_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "seedColumns": list(self.seed_columns),
            "variationDimensions": [d.to_frontend_dict() for d in self.variation_dimensions],
            "generatedColumns": [c.to_frontend_dict() for c in self.generated_columns],
        }

    @classmethod
    def from_frontend_dict(cls, data: Dict[str, Any]) -> "DomainConfig":
        dims = tuple(
            VariationDimension(
                name=str(d["name"]),
                description=str(d.get("description", "")),
                values=tuple(str(v) for v in d.get("values", [])),
            )
            for d in data.get("variationDimensions", [])
        )
        cols = tuple(
            ColumnSpec(
                name=str(c["name"]),
                dtype=str(c["dtype"]),
                description=str(c.get("description", "")),
                allowed_values=tuple(str(v) for v in c["allowedValues"])
                if c.get("allowedValues") is not None
                else None,
                min_length=int(c["minLength"]) if c.get("minLength") is not None else None,
                max_length=int(c["maxLength"]) if c.get("maxLength") is not None else None,
                must_mention_column=str(c["mustMentionColumn"])
                if c.get("mustMentionColumn") is not None
                else None,
            )
            for c in data.get("generatedColumns", [])
        )
        return cls(
            name=str(data["name"]),
            title=str(data["title"]),
            description=str(data.get("description", "")),
            seed_columns=tuple(str(s) for s in data.get("seedColumns", [])),
            variation_dimensions=dims,
            generated_columns=cols,
        )


_DOMAIN_REGISTRY: Dict[str, DomainConfig] = {}


def register(domain: DomainConfig) -> DomainConfig:
    _DOMAIN_REGISTRY[domain.name] = domain
    return domain


def get_domain(name: str) -> DomainConfig:
    if name not in _DOMAIN_REGISTRY:
        available = ", ".join(sorted(_DOMAIN_REGISTRY.keys()))
        raise KeyError(f'Unknown domain "{name}". Registered domains: {available}')
    return _DOMAIN_REGISTRY[name]


def all_domains() -> Tuple[DomainConfig, ...]:
    return tuple(_DOMAIN_REGISTRY.values())


CLINICAL_AE_AUGMENTATION = register(
    DomainConfig(
        name="clinical_ae_augmentation",
        title="UC4 Synthetic Clinical Adverse-Event Augmentation",
        description=(
            "Augments fictional clinical trial seed records into structured adverse-event "
            "narratives, severity classifications, outcomes, and study-drug actions across "
            "controlled variation dimensions."
        ),
        seed_columns=(
            "record_id",
            "trial_arm",
            "age_band",
            "sex",
            "primary_comorbidity",
            "adverse_event_term",
        ),
        variation_dimensions=(
            VariationDimension(
                name="severity_profile",
                description="Clinical intensity and required intervention posture",
                values=(
                    "mild and self-limiting",
                    "moderate, managed with intervention",
                    "severe, requiring study-drug action",
                ),
            ),
            VariationDimension(
                name="event_onset",
                description="Temporal onset window within the study protocol schedule",
                values=(
                    "shortly after first dose",
                    "mid-cycle around Week 4",
                    "late in the treatment period",
                ),
            ),
            VariationDimension(
                name="reporting_style",
                description="Documentation voice and clinical detail density",
                values=(
                    "concise clinical",
                    "detailed narrative",
                    "site coordinator note",
                ),
            ),
        ),
        generated_columns=(
            ColumnSpec(
                name="ae_severity",
                dtype="categorical",
                description="Standardized adverse event severity grade",
                allowed_values=("mild", "moderate", "severe"),
            ),
            ColumnSpec(
                name="ae_narrative",
                dtype="text",
                description=(
                    "Fictional clinical adverse-event case narrative (120-1,000 characters) "
                    "grounded in seed demographics, trial arm, comorbidity, and explicitly "
                    "naming adverse_event_term without unsupported lab measurements."
                ),
                min_length=120,
                max_length=1000,
                must_mention_column="adverse_event_term",
            ),
            ColumnSpec(
                name="ae_outcome",
                dtype="categorical",
                description="Resolution status of the adverse event",
                allowed_values=("recovered", "recovering", "ongoing"),
            ),
            ColumnSpec(
                name="ae_action_taken",
                dtype="categorical",
                description="Action taken with study intervention or concomitant therapy",
                allowed_values=(
                    "none",
                    "dose reduced",
                    "drug interrupted",
                    "drug withdrawn",
                    "concomitant medication given",
                ),
            ),
        ),
    )
)


def is_clinical_ae_schema(headers: Sequence[str]) -> bool:
    if len(headers) != len(CLINICAL_AE_AUGMENTATION.seed_columns):
        return False
    header_set = {str(h).strip() for h in headers}
    return all(col in header_set for col in CLINICAL_AE_AUGMENTATION.seed_columns)


def to_snake_identifier(raw: Any, fallback: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(raw or "").strip().lower()).strip("_")
    if not cleaned or cleaned[0].isdigit():
        return fallback
    return cleaned[:48]


def _ensure_non_colliding_name(
    candidate: str,
    taken_lower: Set[str],
    prefix: str = "syn_",
) -> str:
    name = candidate
    if name.lower() in taken_lower:
        name = f"{prefix}{name}"
    suffix = 2
    while name.lower() in taken_lower:
        name = f"{prefix}{candidate}_{suffix}"
        suffix += 1
    taken_lower.add(name.lower())
    return name


def build_fallback_dynamic_domain(seed_headers: Sequence[str]) -> DomainConfig:
    taken: Set[str] = {
        *RESERVED_PROVENANCE_COLUMNS,
        *(str(h).strip().lower() for h in seed_headers),
    }

    dim1 = _ensure_non_colliding_name("scenario_intensity", taken, "dim_")
    dim2 = _ensure_non_colliding_name("temporal_context", taken, "dim_")
    dim3 = _ensure_non_colliding_name("narrative_perspective", taken, "dim_")

    gen_cat1 = _ensure_non_colliding_name("risk_or_priority_tier", taken, "syn_")
    gen_cat2 = _ensure_non_colliding_name("outcome_classification", taken, "syn_")
    gen_cat3 = _ensure_non_colliding_name("recommended_next_action", taken, "syn_")
    gen_text = _ensure_non_colliding_name("synthetic_scenario_narrative", taken, "syn_")

    preview_cols = ", ".join(seed_headers[:4])
    more = ", ..." if len(seed_headers) > 4 else ""

    return DomainConfig(
        name="custom_dataset_augmentation",
        title="Custom Dataset Synthetic Augmentation",
        description=(
            f"Schema-adaptive synthetic data augmentation grounded in uploaded seed columns "
            f"({preview_cols}{more})."
        ),
        seed_columns=tuple(str(h).strip() for h in seed_headers),
        variation_dimensions=(
            VariationDimension(
                name=dim1,
                description="Operational complexity or scenario intensity level",
                values=("routine baseline", "elevated complexity", "high-priority edge case"),
            ),
            VariationDimension(
                name=dim2,
                description="Lifecycle stage or temporal context window",
                values=("initial intake stage", "mid-cycle active stage", "follow-up resolution stage"),
            ),
            VariationDimension(
                name=dim3,
                description="Analytical synthesis style and detail focus",
                values=(
                    "concise operational summary",
                    "detailed analytical narrative",
                    "specialist review note",
                ),
            ),
        ),
        generated_columns=(
            ColumnSpec(
                name=gen_cat1,
                dtype="categorical",
                description="Synthesized priority or impact classification grounded in the seed record",
                allowed_values=("low", "medium", "high", "critical"),
            ),
            ColumnSpec(
                name=gen_cat2,
                dtype="categorical",
                description="Synthesized status or outcome state coherent with the scenario",
                allowed_values=("resolved", "in progress", "escalated", "monitoring"),
            ),
            ColumnSpec(
                name=gen_cat3,
                dtype="categorical",
                description="Recommended domain action aligned with priority and outcome",
                allowed_values=(
                    "no action required",
                    "standard follow-up",
                    "targeted intervention",
                    "immediate escalation",
                ),
            ),
            ColumnSpec(
                name=gen_text,
                dtype="text",
                description=(
                    "Rich domain-authentic synthetic narrative (100-1,000 characters) grounded "
                    "strictly in the seed attributes and variation profile without copying raw seed cells."
                ),
                min_length=100,
                max_length=1000,
            ),
        ),
    )


def sanitize_inferred_domain(
    raw_candidate: Optional[Dict[str, Any]],
    seed_headers: Sequence[str],
) -> DomainConfig:
    fallback = build_fallback_dynamic_domain(seed_headers)
    if not raw_candidate or not isinstance(raw_candidate, dict):
        return fallback

    taken: Set[str] = {
        *RESERVED_PROVENANCE_COLUMNS,
        *(str(h).strip().lower() for h in seed_headers),
    }

    domain_name = to_snake_identifier(
        raw_candidate.get("name", "custom_dataset_augmentation"),
        "custom_dataset_augmentation",
    )
    raw_title = str(raw_candidate.get("title") or "").strip()
    title = raw_title[:100] if len(raw_title) >= 4 else fallback.title

    raw_desc = str(raw_candidate.get("description") or "").strip()
    description = raw_desc[:320] if len(raw_desc) >= 10 else fallback.description

    raw_dims = raw_candidate.get("variationDimensions")
    if not isinstance(raw_dims, list):
        raw_dims = []

    variation_dimensions: List[VariationDimension] = []
    for idx, d in enumerate(raw_dims[:4]):
        if not isinstance(d, dict):
            continue
        base_name = to_snake_identifier(d.get("name", ""), f"variation_dim_{idx + 1}")
        safe_name = _ensure_non_colliding_name(base_name, taken, "dim_")
        raw_vals = d.get("values") if isinstance(d.get("values"), list) else []
        clean_vals: List[str] = []
        for v in raw_vals:
            vs = str(v or "").strip()
            if 0 < len(vs) <= 70 and vs not in clean_vals:
                clean_vals.append(vs)
        clean_vals = clean_vals[:5]
        if len(clean_vals) >= 2:
            dim_desc = str(d.get("description") or "").strip()[:160] or f"Variation dimension for {safe_name}"
            variation_dimensions.append(
                VariationDimension(
                    name=safe_name,
                    description=dim_desc,
                    values=tuple(clean_vals),
                )
            )

    while len(variation_dimensions) < 3:
        fb_dim = fallback.variation_dimensions[len(variation_dimensions)]
        safe_name = _ensure_non_colliding_name(fb_dim.name, taken, "dim_")
        variation_dimensions.append(
            VariationDimension(
                name=safe_name,
                description=fb_dim.description,
                values=fb_dim.values,
            )
        )

    raw_cols = raw_candidate.get("generatedColumns")
    if not isinstance(raw_cols, list):
        raw_cols = []

    categorical_specs: List[ColumnSpec] = []
    text_spec: Optional[ColumnSpec] = None

    for idx, c in enumerate(raw_cols[:6]):
        if not isinstance(c, dict):
            continue
        dtype = str(c.get("dtype") or "").strip().lower()
        base_name = to_snake_identifier(c.get("name", ""), f"synthetic_field_{idx + 1}")

        if dtype == "categorical" and len(categorical_specs) < 3:
            raw_allowed = c.get("allowedValues") if isinstance(c.get("allowedValues"), list) else []
            clean_allowed: List[str] = []
            for v in raw_allowed:
                vs = str(v or "").strip().lower()
                if 0 < len(vs) <= 45 and vs not in clean_allowed:
                    clean_allowed.append(vs)
            clean_allowed = clean_allowed[:6]
            if len(clean_allowed) >= 2:
                safe_name = _ensure_non_colliding_name(base_name, taken, "syn_")
                c_desc = (
                    str(c.get("description") or "").strip()[:200]
                    or f"Synthesized categorical attribute {safe_name}"
                )
                categorical_specs.append(
                    ColumnSpec(
                        name=safe_name,
                        dtype="categorical",
                        description=c_desc,
                        allowed_values=tuple(clean_allowed),
                    )
                )
        elif dtype == "text" and text_spec is None:
            safe_name = _ensure_non_colliding_name(base_name, taken, "syn_")
            t_desc = (
                str(c.get("description") or "").strip()[:240]
                or "Detailed synthetic narrative grounded strictly in the seed record attributes and variation profile."
            )
            text_spec = ColumnSpec(
                name=safe_name,
                dtype="text",
                description=t_desc,
                min_length=100,
                max_length=1000,
            )

    fb_cats = [c for c in fallback.generated_columns if c.dtype == "categorical"]
    while len(categorical_specs) < 2:
        fb = fb_cats[len(categorical_specs)]
        safe_name = _ensure_non_colliding_name(fb.name, taken, "syn_")
        categorical_specs.append(
            ColumnSpec(
                name=safe_name,
                dtype="categorical",
                description=fb.description,
                allowed_values=fb.allowed_values or ("low", "medium", "high"),
            )
        )

    if text_spec is None:
        fb_text = next(c for c in fallback.generated_columns if c.dtype == "text")
        safe_name = _ensure_non_colliding_name(fb_text.name, taken, "syn_")
        text_spec = ColumnSpec(
            name=safe_name,
            dtype="text",
            description=fb_text.description,
            min_length=fb_text.min_length,
            max_length=fb_text.max_length,
        )

    return DomainConfig(
        name=domain_name,
        title=title,
        description=description,
        seed_columns=tuple(str(h).strip() for h in seed_headers),
        variation_dimensions=tuple(variation_dimensions),
        generated_columns=tuple([*categorical_specs, text_spec]),
    )
