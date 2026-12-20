import {
  AugmentationQualityReport,
  DistributionComparison,
  DiversityResult,
  DomainConfig,
  DuplicateStats,
  JudgeSummary,
  VariationCoverage,
} from '../shared/types.ts';
import { summarize, validate_dataframe } from './validation.ts';

export const NEAR_DUPLICATE_THRESHOLD = 0.75;
export const NEAR_DUPLICATE_SAMPLE_CAP = 300;
export const DIVERSITY_SAMPLE_CAP = 120;

export function resolvePrimaryTextColumn(domain: DomainConfig): string {
  return (
    domain.generatedColumns.find((c) => c.dtype === 'text')?.name ??
    domain.generatedColumns[0]?.name ??
    'ae_narrative'
  );
}

export function extractTrigrams(text: string): Set<string> {
  const normalized = text.toLowerCase().replace(/\s+/g, ' ').trim();
  const trigrams = new Set<string>();
  if (normalized.length === 0) return trigrams;
  if (normalized.length < 3) {
    trigrams.add(normalized);
    return trigrams;
  }
  for (let i = 0; i <= normalized.length - 3; i++) {
    trigrams.add(normalized.slice(i, i + 3));
  }
  return trigrams;
}

export function trigramJaccardSimilarity(a: Set<string>, b: Set<string>): number {
  if (a.size === 0 && b.size === 0) return 1;
  if (a.size === 0 || b.size === 0) return 0;

  let intersection = 0;
  const smaller = a.size <= b.size ? a : b;
  const larger = a.size <= b.size ? b : a;

  for (const gram of smaller) {
    if (larger.has(gram)) intersection++;
  }
  const union = a.size + b.size - intersection;
  return union === 0 ? 0 : intersection / union;
}

function deterministicSubsample<T>(items: T[], cap: number): T[] {
  if (items.length <= cap) return items;
  const result: T[] = [];
  const step = items.length / cap;
  for (let i = 0; i < cap; i++) {
    result.push(items[Math.min(items.length - 1, Math.floor(i * step))]);
  }
  return result;
}

export function duplicate_stats(
  rows: Record<string, unknown>[],
  textColumn = 'ae_narrative',
  nearDuplicateThreshold = NEAR_DUPLICATE_THRESHOLD,
  sampleCap = NEAR_DUPLICATE_SAMPLE_CAP
): DuplicateStats {
  const totalRows = rows.length;
  const seenNormalized = new Map<string, string>();
  let exactDuplicateCount = 0;
  const duplicateIds = new Set<string>();

  rows.forEach((row, idx) => {
    const id = String(row.augmented_id ?? row.record_id ?? `row-${idx}`);
    const norm = String(row[textColumn] ?? '')
      .toLowerCase()
      .replace(/\s+/g, ' ')
      .trim();
    if (norm.length > 0) {
      if (seenNormalized.has(norm)) {
        exactDuplicateCount++;
        duplicateIds.add(id);
      } else {
        seenNormalized.set(norm, id);
      }
    }
  });

  const sampled = deterministicSubsample(rows, sampleCap);
  const trigramSets = sampled.map((r) => extractTrigrams(String(r[textColumn] ?? '')));
  const sampledIds = sampled.map((r, i) => String(r.augmented_id ?? r.record_id ?? `row-${i}`));

  let nearDuplicatePairs = 0;
  let maxSimilarity = 0;
  const nearDupRowSet = new Set<string>();

  for (let i = 0; i < trigramSets.length; i++) {
    for (let j = i + 1; j < trigramSets.length; j++) {
      const sim = trigramJaccardSimilarity(trigramSets[i], trigramSets[j]);
      if (sim > maxSimilarity) maxSimilarity = sim;
      if (sim >= nearDuplicateThreshold) {
        nearDuplicatePairs++;
        nearDupRowSet.add(sampledIds[i]);
        nearDupRowSet.add(sampledIds[j]);
        duplicateIds.add(sampledIds[j]);
      }
    }
  }

  return {
    totalRows,
    sampledRows: sampled.length,
    exactDuplicateCount,
    nearDuplicatePairs,
    nearDuplicateRowCount: nearDupRowSet.size,
    nearDuplicateThreshold,
    maxSimilarity: Number(maxSimilarity.toFixed(4)),
    DuplicateRowIds: Array.from(duplicateIds),
  };
}

export function diversity_score(
  rows: Record<string, unknown>[],
  textColumn = 'ae_narrative',
  sampleCap = DIVERSITY_SAMPLE_CAP
): DiversityResult {
  const sampled = deterministicSubsample(rows, sampleCap);
  const trigramSets = sampled.map((r) => extractTrigrams(String(r[textColumn] ?? '')));
  const allUniqueTrigrams = new Set<string>();
  for (const s of trigramSets) {
    for (const g of s) allUniqueTrigrams.add(g);
  }

  if (trigramSets.length < 2) {
    return {
      sampledRows: sampled.length,
      meanPairwiseJaccardDistance: 0,
      minPairwiseDistance: 0,
      maxPairwiseDistance: 0,
      uniqueTrigramCount: allUniqueTrigrams.size,
    };
  }

  let totalDistance = 0;
  let pairCount = 0;
  let minDistance = 1;
  let maxDistance = 0;

  for (let i = 0; i < trigramSets.length; i++) {
    for (let j = i + 1; j < trigramSets.length; j++) {
      const dist = 1 - trigramJaccardSimilarity(trigramSets[i], trigramSets[j]);
      totalDistance += dist;
      pairCount++;
      if (dist < minDistance) minDistance = dist;
      if (dist > maxDistance) maxDistance = dist;
    }
  }

  return {
    sampledRows: sampled.length,
    meanPairwiseJaccardDistance: Number((totalDistance / pairCount).toFixed(4)),
    minPairwiseDistance: Number(minDistance.toFixed(4)),
    maxPairwiseDistance: Number(maxDistance.toFixed(4)),
    uniqueTrigramCount: allUniqueTrigrams.size,
  };
}

function normalizedDistribution(
  rows: Record<string, unknown>[],
  column: string
): Record<string, number> {
  if (rows.length === 0) return {};
  const counts: Record<string, number> = {};
  for (const row of rows) {
    const val = String(row[column] ?? '').trim() || '(empty)';
    counts[val] = (counts[val] ?? 0) + 1;
  }
  const dist: Record<string, number> = {};
  for (const [k, c] of Object.entries(counts)) {
    dist[k] = Number(((c / rows.length) * 100).toFixed(2));
  }
  return dist;
}

export function distribution_comparison(
  domain: DomainConfig,
  seedRows: Record<string, unknown>[],
  outputRows: Record<string, unknown>[]
): DistributionComparison {
  const compareCols = domain.seedColumns.filter((c) => {
    if (c === 'record_id') return false;
    if (/^(id|uid|row_id|.*_id)$/i.test(c) && seedRows.length > 1) {
      const uniq = new Set(seedRows.map((r) => String(r[c] ?? '').trim()));
      if (uniq.size === seedRows.length) return false;
    }
    return true;
  });

  const seedDistributions: Record<string, Record<string, number>> = {};
  const outputDistributions: Record<string, Record<string, number>> = {};
  let maxDriftPct = 0;

  for (const col of compareCols) {
    const sDist = normalizedDistribution(seedRows, col);
    const oDist = normalizedDistribution(outputRows, col);
    seedDistributions[col] = sDist;
    outputDistributions[col] = oDist;

    const allKeys = new Set([...Object.keys(sDist), ...Object.keys(oDist)]);
    for (const k of allKeys) {
      const drift = Math.abs((sDist[k] ?? 0) - (oDist[k] ?? 0));
      if (drift > maxDriftPct) maxDriftPct = drift;
    }
  }

  const generatedDistributions: Record<string, Record<string, number>> = {};
  for (const spec of domain.generatedColumns) {
    if (spec.dtype === 'categorical') {
      generatedDistributions[spec.name] = normalizedDistribution(outputRows, spec.name);
    }
  }

  return {
    seedDistributions,
    outputDistributions,
    generatedDistributions,
    maxDriftPct: Number(maxDriftPct.toFixed(2)),
  };
}

export function computeVariationCoverage(
  domain: DomainConfig,
  outputRows: Record<string, unknown>[]
): VariationCoverage {
  const dimensionCoverage: Record<string, Record<string, number>> = {};
  let totalPossibleVariants = 1;

  for (const dim of domain.variationDimensions) {
    totalPossibleVariants *= Math.max(1, dim.values.length);
    const counts: Record<string, number> = {};
    for (const v of dim.values) counts[v] = 0;
    for (const row of outputRows) {
      const observed = String(row[dim.name] ?? '').trim();
      if (observed) {
        counts[observed] = (counts[observed] ?? 0) + 1;
      }
    }
    dimensionCoverage[dim.name] = counts;
  }

  const uniqueVariants = new Set<string>();
  for (const row of outputRows) {
    const variant = String(row.generation_variant ?? '').trim();
    if (variant) uniqueVariants.add(variant);
  }

  return {
    dimensionCoverage,
    uniqueVariantsObserved: uniqueVariants.size,
    totalPossibleVariants,
    variantCoverageRatio:
      totalPossibleVariants > 0
        ? Number((uniqueVariants.size / totalPossibleVariants).toFixed(4))
        : 0,
  };
}

export function augmentation_report(
  domain: DomainConfig,
  seedRows: Record<string, unknown>[],
  outputRows: Record<string, unknown>[],
  judgeSummary: JudgeSummary | null = null
): AugmentationQualityReport {
  const textCol = resolvePrimaryTextColumn(domain);
  const rowValidations = validate_dataframe(domain, outputRows);
  const validation = summarize(rowValidations, domain);
  const duplicates = duplicate_stats(outputRows, textCol);
  const diversity = diversity_score(outputRows, textCol);
  const distributions = distribution_comparison(domain, seedRows, outputRows);
  const variationCoverage = computeVariationCoverage(domain, outputRows);
  const effectiveMultiplier =
    seedRows.length > 0 ? Number((outputRows.length / seedRows.length).toFixed(2)) : 0;

  return {
    seedRowCount: seedRows.length,
    generatedRowCount: outputRows.length,
    effectiveMultiplier,
    validation,
    duplicates,
    diversity,
    distributions,
    variationCoverage,
    judge: judgeSummary,
  };
}
