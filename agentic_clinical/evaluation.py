from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Set

import pandas as pd

from .domains import DomainConfig
from .seed_generator import detect_seed_id_column
from .validation import resolve_primary_text_column, summarize, validate_dataframe

NEAR_DUPLICATE_THRESHOLD = 0.75
NEAR_DUPLICATE_SAMPLE_CAP = 300
DIVERSITY_SAMPLE_CAP = 120


def extract_trigrams(text: str) -> Set[str]:
    norm = re.sub(r"\s+", " ", str(text or "").lower()).strip()
    if not norm:
        return set()
    if len(norm) < 3:
        return {norm}
    return {norm[i : i + 3] for i in range(len(norm) - 2)}


def trigram_jaccard_similarity(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a.intersection(b))
    union = len(a) + len(b) - inter
    return 0.0 if union == 0 else inter / union


def _deterministic_subsample(rows: List[Dict[str, Any]], cap: int) -> List[Dict[str, Any]]:
    if len(rows) <= cap:
        return rows
    step = len(rows) / cap
    return [rows[min(len(rows) - 1, math.floor(i * step))] for i in range(cap)]


def duplicate_stats(
    records_df: pd.DataFrame | List[Dict[str, Any]],
    text_column: str = "ae_narrative",
    near_duplicate_threshold: float = NEAR_DUPLICATE_THRESHOLD,
    sample_cap: int = NEAR_DUPLICATE_SAMPLE_CAP,
) -> Dict[str, Any]:
    rows = (
        records_df.to_dict(orient="records")
        if isinstance(records_df, pd.DataFrame)
        else list(records_df)
    )
    seen_norm: Dict[str, str] = {}
    exact_duplicates = 0
    duplicate_ids: Set[str] = set()

    for idx, row in enumerate(rows):
        rec_id = str(row.get("augmented_id") or row.get("record_id") or f"row-{idx}")
        norm = re.sub(r"\s+", " ", str(row.get(text_column) or "").lower()).strip()
        if norm:
            if norm in seen_norm:
                exact_duplicates += 1
                duplicate_ids.add(rec_id)
            else:
                seen_norm[norm] = rec_id

    sampled = _deterministic_subsample(rows, sample_cap)
    trigram_sets = [extract_trigrams(str(r.get(text_column) or "")) for r in sampled]
    sampled_ids = [
        str(r.get("augmented_id") or r.get("record_id") or f"row-{i}")
        for i, r in enumerate(sampled)
    ]

    near_dup_pairs = 0
    max_sim = 0.0
    near_dup_rows: Set[str] = set()

    for i in range(len(trigram_sets)):
        for j in range(i + 1, len(trigram_sets)):
            sim = trigram_jaccard_similarity(trigram_sets[i], trigram_sets[j])
            if sim > max_sim:
                max_sim = sim
            if sim >= near_duplicate_threshold:
                near_dup_pairs += 1
                near_dup_rows.add(sampled_ids[i])
                near_dup_rows.add(sampled_ids[j])
                duplicate_ids.add(sampled_ids[j])

    return {
        "totalRows": len(rows),
        "sampledRows": len(sampled),
        "exactDuplicateCount": exact_duplicates,
        "nearDuplicatePairs": near_dup_pairs,
        "nearDuplicateRowCount": len(near_dup_rows),
        "nearDuplicateThreshold": near_duplicate_threshold,
        "maxSimilarity": round(max_sim, 4),
        "DuplicateRowIds": sorted(duplicate_ids),
    }


def diversity_score(
    records_df: pd.DataFrame | List[Dict[str, Any]],
    text_column: str = "ae_narrative",
    sample_cap: int = DIVERSITY_SAMPLE_CAP,
) -> Dict[str, Any]:
    rows = (
        records_df.to_dict(orient="records")
        if isinstance(records_df, pd.DataFrame)
        else list(records_df)
    )
    sampled = _deterministic_subsample(rows, sample_cap)
    trigram_sets = [extract_trigrams(str(r.get(text_column) or "")) for r in sampled]
    all_trigrams: Set[str] = set()
    for s in trigram_sets:
        all_trigrams.update(s)

    if len(trigram_sets) < 2:
        return {
            "sampledRows": len(sampled),
            "meanPairwiseJaccardDistance": 0.0,
            "minPairwiseDistance": 0.0,
            "maxPairwiseDistance": 0.0,
            "uniqueTrigramCount": len(all_trigrams),
        }

    total_dist = 0.0
    pairs = 0
    min_dist = 1.0
    max_dist = 0.0

    for i in range(len(trigram_sets)):
        for j in range(i + 1, len(trigram_sets)):
            dist = 1.0 - trigram_jaccard_similarity(trigram_sets[i], trigram_sets[j])
            total_dist += dist
            pairs += 1
            min_dist = min(min_dist, dist)
            max_dist = max(max_dist, dist)

    return {
        "sampledRows": len(sampled),
        "meanPairwiseJaccardDistance": round(total_dist / pairs, 4),
        "minPairwiseDistance": round(min_dist, 4),
        "maxPairwiseDistance": round(max_dist, 4),
        "uniqueTrigramCount": len(all_trigrams),
    }


def _normalized_distribution(rows: List[Dict[str, Any]], column: str) -> Dict[str, float]:
    if not rows:
        return {}
    counts: Dict[str, int] = {}
    for row in rows:
        val = str(row.get(column) or "").strip() or "(empty)"
        counts[val] = counts.get(val, 0) + 1
    return {k: round((v / len(rows)) * 100.0, 2) for k, v in counts.items()}


def distribution_comparison(
    domain: DomainConfig,
    seed_df: pd.DataFrame | List[Dict[str, Any]],
    output_df: pd.DataFrame | List[Dict[str, Any]],
) -> Dict[str, Any]:
    seed_rows = (
        seed_df.to_dict(orient="records")
        if isinstance(seed_df, pd.DataFrame)
        else list(seed_df)
    )
    out_rows = (
        output_df.to_dict(orient="records")
        if isinstance(output_df, pd.DataFrame)
        else list(output_df)
    )

    detected_id = detect_seed_id_column(domain.seed_columns, seed_rows)
    compare_cols = [
        c for c in domain.seed_columns if c != "record_id" and c != detected_id
    ]
    seed_dists: Dict[str, Dict[str, float]] = {}
    out_dists: Dict[str, Dict[str, float]] = {}
    max_drift = 0.0

    for col in compare_cols:
        s_dist = _normalized_distribution(seed_rows, col)
        o_dist = _normalized_distribution(out_rows, col)
        seed_dists[col] = s_dist
        out_dists[col] = o_dist
        for k in set(s_dist.keys()).union(o_dist.keys()):
            drift = abs(s_dist.get(k, 0.0) - o_dist.get(k, 0.0))
            if drift > max_drift:
                max_drift = drift

    gen_dists: Dict[str, Dict[str, float]] = {}
    for spec in domain.generated_columns:
        if spec.dtype == "categorical":
            gen_dists[spec.name] = _normalized_distribution(out_rows, spec.name)

    return {
        "seedDistributions": seed_dists,
        "outputDistributions": out_dists,
        "generatedDistributions": gen_dists,
        "maxDriftPct": round(max_drift, 2),
    }


def compute_variation_coverage(
    domain: DomainConfig,
    output_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    dim_coverage: Dict[str, Dict[str, int]] = {}
    total_possible = 1

    for dim in domain.variation_dimensions:
        total_possible *= max(1, len(dim.values))
        counts = {v: 0 for v in dim.values}
        for row in output_rows:
            observed = str(row.get(dim.name) or "").strip()
            if observed:
                counts[observed] = counts.get(observed, 0) + 1
        dim_coverage[dim.name] = counts

    unique_variants = {
        str(r.get("generation_variant") or "").strip()
        for r in output_rows
        if str(r.get("generation_variant") or "").strip()
    }

    return {
        "dimensionCoverage": dim_coverage,
        "uniqueVariantsObserved": len(unique_variants),
        "totalPossibleVariants": total_possible,
        "variantCoverageRatio": round(len(unique_variants) / total_possible, 4)
        if total_possible > 0
        else 0.0,
    }


def augmentation_report(
    domain: DomainConfig,
    seed_df: pd.DataFrame | List[Dict[str, Any]],
    output_df: pd.DataFrame | List[Dict[str, Any]],
    judge_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    seed_rows = (
        seed_df.to_dict(orient="records")
        if isinstance(seed_df, pd.DataFrame)
        else list(seed_df)
    )
    out_rows = (
        output_df.to_dict(orient="records")
        if isinstance(output_df, pd.DataFrame)
        else list(output_df)
    )

    primary_text_col = resolve_primary_text_column(domain)
    row_vals = validate_dataframe(domain, out_rows)
    val_summary = summarize(row_vals, domain)
    dups = duplicate_stats(out_rows, primary_text_col)
    div = diversity_score(out_rows, primary_text_col)
    dists = distribution_comparison(domain, seed_rows, out_rows)
    var_cov = compute_variation_coverage(domain, out_rows)
    eff_mult = round(len(out_rows) / len(seed_rows), 2) if seed_rows else 0.0

    return {
        "seedRowCount": len(seed_rows),
        "generatedRowCount": len(out_rows),
        "effectiveMultiplier": eff_mult,
        "validation": val_summary,
        "duplicates": dups,
        "diversity": div,
        "distributions": dists,
        "variationCoverage": var_cov,
        "judge": judge_summary,
    }
