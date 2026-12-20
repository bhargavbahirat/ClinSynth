from __future__ import annotations

import csv
import io
import random
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

SEED_COLUMNS: Tuple[str, ...] = (
    "record_id",
    "trial_arm",
    "age_band",
    "sex",
    "primary_comorbidity",
    "adverse_event_term",
)

TRIAL_ARMS = (
    "Arm A - Oral Kinase Modulator 40mg",
    "Arm B - Oral Kinase Modulator 80mg",
    "Arm C - Standard Care Comparator",
    "Arm D - Placebo Control",
)

AGE_BANDS = ("18-34", "35-49", "50-64", "65-79")
SEXES = ("Female", "Male")

PRIMARY_COMORBIDITIES = (
    "Stage 2 essential hypertension",
    "Type 2 diabetes mellitus (diet-controlled)",
    "Mild chronic kidney disease (Stage 2)",
    "Osteoarthritis of knee",
    "Seasonal allergic rhinitis",
    "Controlled gastroesophageal reflux disease",
    "Hyperlipidemia on stable statin therapy",
    "None documented at baseline",
)

ADVERSE_EVENT_TERMS = (
    "headache",
    "nausea",
    "fatigue",
    "peripheral edema",
    "maculopapular rash",
    "dizziness",
    "arthralgia",
    "diarrhea",
    "transient transaminase elevation",
    "insomnia",
    "decreased appetite",
    "dry mouth",
)

_ID_CANDIDATE_PATTERN = re.compile(r"(?:^|_|-)(?:id|uuid|code|key|sku|num|number)$", re.IGNORECASE)


def generate_fictional_seed_dataframe(count: int = 30, random_seed: int = 42) -> pd.DataFrame:
    rng = random.Random(random_seed)
    rows: List[Dict[str, str]] = []
    for idx in range(count):
        rows.append(
            {
                "record_id": f"FICT-SEED-{idx + 1:04d}",
                "trial_arm": rng.choice(TRIAL_ARMS),
                "age_band": rng.choice(AGE_BANDS),
                "sex": rng.choice(SEXES),
                "primary_comorbidity": rng.choice(PRIMARY_COMORBIDITIES),
                "adverse_event_term": rng.choice(ADVERSE_EVENT_TERMS),
            }
        )
    return pd.DataFrame(rows, columns=list(SEED_COLUMNS))


def extract_seed_headers(seed_rows: pd.DataFrame | Sequence[Dict[str, Any]]) -> List[str]:
    if isinstance(seed_rows, pd.DataFrame):
        return [str(c).strip() for c in seed_rows.columns if str(c).strip()]
    seen = set()
    ordered: List[str] = []
    for row in seed_rows:
        for k in row.keys():
            ks = str(k).strip()
            if ks and ks not in seen:
                seen.add(ks)
                ordered.append(ks)
    return ordered


def detect_seed_id_column(
    headers: Sequence[str],
    seed_rows: pd.DataFrame | Sequence[Dict[str, Any]],
) -> Optional[str]:
    rows = (
        seed_rows.to_dict(orient="records")
        if isinstance(seed_rows, pd.DataFrame)
        else list(seed_rows)
    )
    if not headers or not rows:
        return None

    if "record_id" in headers:
        return "record_id"

    for col in headers:
        if _ID_CANDIDATE_PATTERN.search(col):
            vals = [str(r.get(col, "")).strip() for r in rows]
            if all(vals) and len(set(vals)) == len(rows):
                return col

    first_col = headers[0]
    first_vals = [str(r.get(first_col, "")).strip() for r in rows]
    if all(first_vals) and len(set(first_vals)) == len(rows) and all(len(v) <= 64 for v in first_vals):
        return first_col

    return None


def resolve_seed_record_id(
    row: Dict[str, Any],
    row_index: int,
    id_column: Optional[str] = None,
) -> str:
    if id_column:
        val = str(row.get(id_column, "")).strip()
        if val:
            return val
    rec_id = str(row.get("record_id", "")).strip()
    if rec_id:
        return rec_id
    return f"SEED-ROW-{row_index + 1:04d}"


def ensure_original_seed_dataset(root_dir: Path | str | None = None) -> Dict[str, Any]:
    base = Path(root_dir) if root_dir is not None else Path.cwd()
    original_dir = base / "data" / "original"
    active_dir = base / "data" / "active"
    original_dir.mkdir(parents=True, exist_ok=True)
    active_dir.mkdir(parents=True, exist_ok=True)

    original_path = original_dir / "clinical_ae_seed_30.csv"
    active_path = active_dir / "current_seed.csv"

    if not original_path.exists():
        df_orig = generate_fictional_seed_dataframe(30, 42)
        df_orig.to_csv(original_path, index=False)
    else:
        df_orig = pd.read_csv(original_path, dtype=str, keep_default_na=False)

    if not active_path.exists():
        shutil.copyfile(original_path, active_path)
        df_active = df_orig.copy()
    else:
        df_active = pd.read_csv(active_path, dtype=str, keep_default_na=False)

    is_original = original_path.read_text(encoding="utf-8").strip() == active_path.read_text(
        encoding="utf-8"
    ).strip()

    return {
        "original_path": original_path,
        "active_path": active_path,
        "is_original": is_original,
        "columns": [str(c).strip() for c in df_active.columns],
        "dataframe": df_active,
        "records": df_active.to_dict(orient="records"),
    }


def validate_seed_csv_content(csv_content: str) -> Tuple[bool, List[str], pd.DataFrame]:
    """
    Schema-agnostic CSV validator: accepts ANY valid CSV dataset with at least 1 named,
    non-duplicate header column and at least 1 non-empty data row.
    """
    if not csv_content or not csv_content.strip():
        return False, ["Uploaded CSV contains no header row."], pd.DataFrame()

    stripped = csv_content.lstrip("\ufeff")
    try:
        reader = csv.reader(io.StringIO(stripped))
        raw_rows = list(reader)
    except Exception as exc:
        return False, [f"Failed to parse CSV: {exc}"], pd.DataFrame()

    if not raw_rows:
        return False, ["Uploaded CSV contains no header row."], pd.DataFrame()

    raw_headers = [str(h).strip() for h in raw_rows[0]]
    if not raw_headers or all(not h for h in raw_headers):
        return False, ["Uploaded CSV header row has no valid column names."], pd.DataFrame()

    errors: List[str] = []
    seen_lower = set()
    dup_headers: List[str] = []
    for idx, h in enumerate(raw_headers):
        if not h:
            errors.append(f"Column {idx + 1} in header row has an empty name.")
        else:
            hl = h.lower()
            if hl in seen_lower and h not in dup_headers:
                dup_headers.append(h)
            seen_lower.add(hl)

    if dup_headers:
        errors.append(f"Duplicate column headers detected in CSV: {', '.join(dup_headers)}")

    if errors:
        return False, errors[:12], pd.DataFrame()

    try:
        df = pd.read_csv(io.StringIO(stripped), dtype=str, keep_default_na=False)
    except Exception as exc:
        return False, [f"Failed to parse CSV: {exc}"], pd.DataFrame()

    return validate_seed_dataframe(df)


def validate_seed_dataframe(df: pd.DataFrame) -> Tuple[bool, List[str], pd.DataFrame]:
    errors: List[str] = []
    headers = [str(col).strip() for col in df.columns]

    if not headers:
        return False, ["Uploaded CSV contains no columns."], pd.DataFrame()

    seen_lower = set()
    for idx, col in enumerate(headers):
        if not col or col.lower().startswith("unnamed:"):
            errors.append(f"Column {idx + 1} has an empty or unnamed header.")
        elif col.lower() in seen_lower:
            errors.append(f'Duplicate column header "{col}" detected.')
        else:
            seen_lower.add(col.lower())

    if errors:
        return False, errors[:12], pd.DataFrame()

    cleaned = df.copy()
    cleaned.columns = headers
    for col in headers:
        cleaned[col] = cleaned[col].fillna("").astype(str).str.strip()

    # Drop completely blank trailing/empty rows
    non_empty_mask = cleaned.apply(lambda r: any(bool(str(v).strip()) for v in r), axis=1)
    cleaned = cleaned[non_empty_mask].reset_index(drop=True)

    if len(cleaned) == 0:
        return (
            False,
            ["Seed dataset contains 0 non-empty data rows. At least 1 seed row is required."],
            pd.DataFrame(),
        )

    # Only check duplicate record_id when record_id is explicitly provided with values
    if "record_id" in cleaned.columns:
        seen_ids = set()
        dup_ids = set()
        for rec_id in cleaned["record_id"]:
            rid = str(rec_id).strip()
            if rid:
                if rid in seen_ids:
                    dup_ids.add(rid)
                seen_ids.add(rid)
        if dup_ids:
            errors.append(
                f"Duplicate record_id values detected in seed CSV: {', '.join(sorted(dup_ids))}"
            )

    if errors:
        return False, errors[:12], pd.DataFrame()

    return True, [], cleaned
