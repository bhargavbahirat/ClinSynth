import fs from 'fs';
import path from 'path';
import { SeedRecord } from '../shared/types.ts';
import { parseCsv, stringifyCsv } from './csv.ts';

export const SEED_COLUMNS = [
  'record_id',
  'trial_arm',
  'age_band',
  'sex',
  'primary_comorbidity',
  'adverse_event_term',
] as const;

/**
 * Mulberry32 deterministic PRNG so seed=42 always generates the exact same 30 fictional clinical rows.
 */
export function createSeededRng(seed: number): () => number {
  let t = seed >>> 0;
  return () => {
    t += 0x6d2b79f5;
    let x = Math.imul(t ^ (t >>> 15), 1 | t);
    x ^= x + Math.imul(x ^ (x >>> 7), 61 | x);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

const TRIAL_ARMS = [
  'Arm A - Oral Kinase Modulator 40mg',
  'Arm B - Oral Kinase Modulator 80mg',
  'Arm C - Standard Care Comparator',
  'Arm D - Placebo Control',
];

const AGE_BANDS = ['18-34', '35-49', '50-64', '65-79'];
const SEXES = ['Female', 'Male'];

const PRIMARY_COMORBIDITIES = [
  'Stage 2 essential hypertension',
  'Type 2 diabetes mellitus (diet-controlled)',
  'Mild chronic kidney disease (Stage 2)',
  'Osteoarthritis of knee',
  'Seasonal allergic rhinitis',
  'Controlled gastroesophageal reflux disease',
  'Hyperlipidemia on stable statin therapy',
  'None documented at baseline',
];

const ADVERSE_EVENT_TERMS = [
  'headache',
  'nausea',
  'fatigue',
  'peripheral edema',
  'maculopapular rash',
  'dizziness',
  'arthralgia',
  'diarrhea',
  'transient transaminase elevation',
  'insomnia',
  'decreased appetite',
  'dry mouth',
];

export function generateFictionalSeedRecords(count = 30, randomSeed = 42): SeedRecord[] {
  const rng = createSeededRng(randomSeed);
  const rows: SeedRecord[] = [];

  for (let i = 0; i < count; i++) {
    const pick = <T>(arr: readonly T[]): T => arr[Math.floor(rng() * arr.length)];
    rows.push({
      record_id: `FICT-SEED-${String(i + 1).padStart(4, '0')}`,
      trial_arm: pick(TRIAL_ARMS),
      age_band: pick(AGE_BANDS),
      sex: pick(SEXES),
      primary_comorbidity: pick(PRIMARY_COMORBIDITIES),
      adverse_event_term: pick(ADVERSE_EVENT_TERMS),
    });
  }

  return rows;
}

export function extractSeedHeaders(rows: readonly SeedRecord[]): string[] {
  if (!rows || rows.length === 0) return [];
  const seen = new Set<string>();
  const cols: string[] = [];
  for (const row of rows) {
    for (const key of Object.keys(row)) {
      const trimmed = key.trim();
      if (trimmed && !seen.has(trimmed)) {
        seen.add(trimmed);
        cols.push(trimmed);
      }
    }
  }
  return cols;
}

export function detectSeedIdColumn(
  headers: readonly string[],
  rows: readonly SeedRecord[]
): string | null {
  if (headers.length === 0 || rows.length === 0) return null;

  const isUniqueNonEmpty = (col: string): boolean => {
    const seen = new Set<string>();
    for (const r of rows) {
      const v = String(r[col] ?? '').trim();
      if (!v || seen.has(v)) return false;
      seen.add(v);
    }
    return true;
  };

  if (headers.includes('record_id') && isUniqueNonEmpty('record_id')) {
    return 'record_id';
  }

  for (const col of headers) {
    if (/^(id|uid|row_id|.*_id|.*id)$/i.test(col) && isUniqueNonEmpty(col)) {
      return col;
    }
  }

  const first = headers[0];
  if (
    rows.length > 1 &&
    isUniqueNonEmpty(first) &&
    rows.every((r) => {
      const v = String(r[first] ?? '').trim();
      return v.length <= 48 && !/\s/.test(v);
    })
  ) {
    return first;
  }

  return null;
}

export function resolveSeedRecordId(
  row: SeedRecord,
  rowIndex: number,
  idColumn: string | null
): string {
  if (idColumn) {
    const val = String(row[idColumn] ?? '').trim();
    if (val.length > 0) return val;
  }
  return `SEED-${String(rowIndex + 1).padStart(4, '0')}`;
}

export function ensureOriginalSeedDataset(rootDir = process.cwd()): {
  originalPath: string;
  activePath: string;
  columns: string[];
  records: SeedRecord[];
} {
  const originalDir = path.join(rootDir, 'data', 'original');
  const activeDir = path.join(rootDir, 'data', 'active');
  fs.mkdirSync(originalDir, { recursive: true });
  fs.mkdirSync(activeDir, { recursive: true });

  const originalPath = path.join(originalDir, 'clinical_ae_seed_30.csv');
  const activePath = path.join(activeDir, 'current_seed.csv');

  let records: SeedRecord[];
  let columns: string[] = [...SEED_COLUMNS];

  if (!fs.existsSync(originalPath)) {
    records = generateFictionalSeedRecords(30, 42);
    fs.writeFileSync(
      originalPath,
      stringifyCsv(records as unknown as Record<string, unknown>[], [...SEED_COLUMNS]),
      'utf8'
    );
  } else {
    const parsed = parseCsv(fs.readFileSync(originalPath, 'utf8'));
    columns = parsed.headers.length > 0 ? parsed.headers : [...SEED_COLUMNS];
    records = parsed.rows;
  }

  if (!fs.existsSync(activePath)) {
    fs.copyFileSync(originalPath, activePath);
  } else {
    const parsedActive = parseCsv(fs.readFileSync(activePath, 'utf8'));
    columns = parsedActive.headers.length > 0 ? parsedActive.headers : extractSeedHeaders(parsedActive.rows);
    records = parsedActive.rows;
  }

  return { originalPath, activePath, columns, records };
}

/**
 * Schema-agnostic CSV validation: accepts any valid CSV with >= 1 named header column
 * and >= 1 non-empty data row, regardless of domain or column names.
 */
export function validateSeedSchema(
  headers: string[],
  rows: Record<string, string>[]
): {
  valid: boolean;
  errors: string[];
  headers: string[];
  rows: SeedRecord[];
} {
  const errors: string[] = [];
  if (!Array.isArray(headers) || headers.length === 0) {
    errors.push('Uploaded CSV contains no header row.');
    return { valid: false, errors, headers: [], rows: [] };
  }

  const normalizedHeaders: string[] = [];
  const seenHeaders = new Set<string>();
  headers.forEach((rawHeader, idx) => {
    const cleaned = String(rawHeader ?? '').trim();
    if (!cleaned || /^unnamed:\s*\d+$/i.test(cleaned)) {
      errors.push(`Column ${idx + 1} has an empty header name. Every CSV column must have a header.`);
      return;
    }
    if (seenHeaders.has(cleaned)) {
      errors.push(`Duplicate column header "${cleaned}" detected in CSV.`);
      return;
    }
    seenHeaders.add(cleaned);
    normalizedHeaders.push(cleaned);
  });

  if (!Array.isArray(rows) || rows.length === 0) {
    errors.push('Uploaded CSV contains 0 data rows. At least 1 seed row is required.');
    return { valid: false, errors: errors.slice(0, 12), headers: normalizedHeaders, rows: [] };
  }

  const nonEmptyRows: SeedRecord[] = [];
  rows.forEach((rawRow) => {
    const normalizedRow: SeedRecord = {};
    let hasAnyValue = false;
    for (const col of normalizedHeaders) {
      const val = String(rawRow[col] ?? '').trim();
      normalizedRow[col] = val;
      if (val.length > 0) {
        hasAnyValue = true;
      }
    }
    if (hasAnyValue) {
      nonEmptyRows.push(normalizedRow);
    }
  });

  if (nonEmptyRows.length === 0) {
    errors.push('All rows in the uploaded CSV are empty. Provide at least 1 populated data row.');
  }

  return {
    valid: errors.length === 0,
    errors: errors.slice(0, 12),
    headers: normalizedHeaders,
    rows: nonEmptyRows,
  };
}
