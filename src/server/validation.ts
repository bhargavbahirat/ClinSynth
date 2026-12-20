import {
  ColumnSpec,
  DomainConfig,
  FieldValidationResult,
  RowValidationResult,
  ValidationStatus,
  ValidationSummary,
} from '../shared/types.ts';

const PLACEHOLDER_PATTERNS: readonly RegExp[] = [
  /\blorem\s+ipsum\b/i,
  /\btbd\b/i,
  /\btodo\b/i,
  /\[insert\b/i,
  /\bplaceholder\b/i,
  /^n\/?a$/i,
  /\bsample\s+narrative\b/i,
  /\bdummy\s+text\b/i,
  /\bfill\s+in\s+here\b/i,
  /\bxxx+\b/i,
  /<[^>]*adverse_event[^>]*>/i,
];

const UNSUPPORTED_LAB_PATTERN =
  /\b(\d{2,3}\/\d{2,3}\s*mmhg|\balt\s*[:=]?\s*\d+\s*u\/l|\bast\s*[:=]?\s*\d+\s*u\/l|\bcreatinine\s*[:=]?\s*\d+\.\d+\s*mg\/dl|\bqtc\s*[:=]?\s*\d{3}\s*ms)\b/i;

function mergeStatus(a: ValidationStatus, b: ValidationStatus): ValidationStatus {
  if (a === 'fail' || b === 'fail') return 'fail';
  if (a === 'warn' || b === 'warn') return 'warn';
  return 'pass';
}

export function validate_value(
  spec: ColumnSpec,
  rawValue: unknown,
  rowContext: Record<string, unknown> = {},
  seedColumns: readonly string[] = []
): FieldValidationResult {
  const messages: string[] = [];
  let status: ValidationStatus = 'pass';

  if (rawValue === null || rawValue === undefined) {
    return {
      column: spec.name,
      status: 'fail',
      messages: [`${spec.name} is missing or null`],
    };
  }

  const value = String(rawValue).trim();
  if (value.length === 0) {
    return {
      column: spec.name,
      status: 'fail',
      messages: [`${spec.name} is empty`],
    };
  }

  for (const pattern of PLACEHOLDER_PATTERNS) {
    if (pattern.test(value)) {
      status = mergeStatus(status, 'fail');
      messages.push(`${spec.name} contains placeholder or generic template text`);
      break;
    }
  }

  if (spec.dtype === 'categorical' && spec.allowedValues) {
    if (!spec.allowedValues.includes(value)) {
      status = mergeStatus(status, 'fail');
      messages.push(
        `${spec.name} value "${value}" is outside allowed categories (${spec.allowedValues.join(', ')})`
      );
    }
  }

  if (spec.dtype === 'text') {
    if (spec.minLength !== undefined && value.length < spec.minLength) {
      status = mergeStatus(status, 'fail');
      messages.push(
        `${spec.name} length (${value.length} chars) is shorter than minimum ${spec.minLength} chars`
      );
    }
    if (spec.maxLength !== undefined && value.length > spec.maxLength) {
      status = mergeStatus(status, 'fail');
      messages.push(
        `${spec.name} length (${value.length} chars) exceeds maximum ${spec.maxLength} chars`
      );
    }

    if (spec.mustMentionColumn) {
      const requiredTerm = String(rowContext[spec.mustMentionColumn] ?? '').trim();
      if (requiredTerm.length > 0) {
        const normalizedText = value.toLowerCase();
        const normalizedTerm = requiredTerm.toLowerCase();
        if (!normalizedText.includes(normalizedTerm)) {
          status = mergeStatus(status, 'fail');
          messages.push(
            `${spec.name} does not explicitly mention ${spec.mustMentionColumn} "${requiredTerm}"`
          );
        }
      }
    }

    // Ensure text synthesis is not a verbatim copy-paste of a raw seed cell
    const candidateSeedCols =
      seedColumns.length > 0 ? seedColumns : Object.keys(rowContext);
    for (const sCol of candidateSeedCols) {
      if (sCol === spec.name) continue;
      const seedVal = String(rowContext[sCol] ?? '').trim();
      if (seedVal.length >= 20 && value.toLowerCase() === seedVal.toLowerCase()) {
        status = mergeStatus(status, 'fail');
        messages.push(
          `${spec.name} copies seed column "${sCol}" verbatim instead of synthesizing new content`
        );
        break;
      }
    }

    if (spec.name === 'ae_narrative' && UNSUPPORTED_LAB_PATTERN.test(value)) {
      status = mergeStatus(status, 'warn');
      messages.push(
        `${spec.name} includes specific quantitative lab/vital figures not present in seed`
      );
    }
  }

  return { column: spec.name, status, messages };
}

export function validate_dataframe(
  domain: DomainConfig,
  rows: Record<string, unknown>[]
): RowValidationResult[] {
  const seenNarratives = new Map<string, number>();
  const seenAugmentedIds = new Set<string>();
  const results: RowValidationResult[] = [];

  const primaryTextCol = domain.generatedColumns.find((c) => c.dtype === 'text')?.name ?? null;
  const hasClinicalSeverityPair =
    domain.generatedColumns.some((c) => c.name === 'ae_severity') &&
    domain.generatedColumns.some((c) => c.name === 'ae_action_taken');

  rows.forEach((row, index) => {
    const fieldResults: Record<string, FieldValidationResult> = {};
    let rowStatus: ValidationStatus = 'pass';
    const rowMessages: string[] = [];

    const recordId = String(row.augmented_id ?? row.record_id ?? `row-${index}`);
    const seedRecordId = String(row.seed_record_id ?? row.record_id ?? '');

    if (row.augmented_id) {
      const augId = String(row.augmented_id).trim();
      if (seenAugmentedIds.has(augId)) {
        rowStatus = mergeStatus(rowStatus, 'fail');
        rowMessages.push(`Duplicate identifier "${augId}" detected`);
      }
      seenAugmentedIds.add(augId);
    }

    for (const spec of domain.generatedColumns) {
      const fieldRes = validate_value(spec, row[spec.name], row, domain.seedColumns);
      fieldResults[spec.name] = fieldRes;
      rowStatus = mergeStatus(rowStatus, fieldRes.status);
      rowMessages.push(...fieldRes.messages);
    }

    // Cross-field clinical coherence checks (when clinical AE fields are active)
    if (hasClinicalSeverityPair) {
      const sev = String(row.ae_severity ?? '').trim();
      const action = String(row.ae_action_taken ?? '').trim();
      if (sev === 'severe' && action === 'none') {
        rowStatus = mergeStatus(rowStatus, 'warn');
        const msg = 'Coherence warning: severe adverse event paired with action "none"';
        rowMessages.push(msg);
        if (fieldResults.ae_action_taken) {
          fieldResults.ae_action_taken.status = mergeStatus(
            fieldResults.ae_action_taken.status,
            'warn'
          );
          fieldResults.ae_action_taken.messages.push(msg);
        }
      } else if (sev === 'mild' && action === 'drug withdrawn') {
        rowStatus = mergeStatus(rowStatus, 'warn');
        const msg = 'Coherence warning: mild adverse event paired with "drug withdrawn"';
        rowMessages.push(msg);
        if (fieldResults.ae_action_taken) {
          fieldResults.ae_action_taken.status = mergeStatus(
            fieldResults.ae_action_taken.status,
            'warn'
          );
          fieldResults.ae_action_taken.messages.push(msg);
        }
      }
    }

    // Duplicate primary narrative warning across any domain
    if (primaryTextCol) {
      const narrativeNorm = String(row[primaryTextCol] ?? '')
        .trim()
        .toLowerCase()
        .replace(/\s+/g, ' ');
      if (narrativeNorm.length > 0) {
        const priorIdx = seenNarratives.get(narrativeNorm);
        if (priorIdx !== undefined) {
          rowStatus = mergeStatus(rowStatus, 'warn');
          const dupMsg = `Exact duplicate ${primaryTextCol} of row ${priorIdx + 1}`;
          rowMessages.push(dupMsg);
          if (fieldResults[primaryTextCol]) {
            fieldResults[primaryTextCol].status = mergeStatus(
              fieldResults[primaryTextCol].status,
              'warn'
            );
            fieldResults[primaryTextCol].messages.push(dupMsg);
          }
        } else {
          seenNarratives.set(narrativeNorm, index);
        }
      }
    }

    results.push({
      rowIndex: index,
      recordId,
      seedRecordId,
      status: rowStatus,
      message: rowMessages.length > 0 ? rowMessages.join('; ') : 'All validation checks passed',
      fieldResults,
    });
  });

  return results;
}

export function summarize(
  rowResults: RowValidationResult[],
  domain?: DomainConfig
): ValidationSummary {
  const totalRows = rowResults.length;
  let passCount = 0;
  let warnCount = 0;
  let failCount = 0;

  const failureReasons: Record<string, number> = {};
  const warningReasons: Record<string, number> = {};
  const fieldBreakdown: Record<string, { pass: number; warn: number; fail: number }> = {};

  if (domain) {
    for (const col of domain.generatedColumns) {
      fieldBreakdown[col.name] = { pass: 0, warn: 0, fail: 0 };
    }
  }

  for (const row of rowResults) {
    if (row.status === 'pass') passCount++;
    else if (row.status === 'warn') warnCount++;
    else failCount++;

    for (const [colName, fRes] of Object.entries(row.fieldResults)) {
      if (!fieldBreakdown[colName]) {
        fieldBreakdown[colName] = { pass: 0, warn: 0, fail: 0 };
      }
      fieldBreakdown[colName][fRes.status]++;
      for (const msg of fRes.messages) {
        if (fRes.status === 'fail') {
          failureReasons[msg] = (failureReasons[msg] ?? 0) + 1;
        } else if (fRes.status === 'warn') {
          warningReasons[msg] = (warningReasons[msg] ?? 0) + 1;
        }
      }
    }
  }

  const rulePassRate =
    totalRows === 0 ? 0 : Number(((totalRows - failCount) / totalRows).toFixed(4));
  const strictPassRate = totalRows === 0 ? 0 : Number((passCount / totalRows).toFixed(4));

  return {
    totalRows,
    passCount,
    warnCount,
    failCount,
    rulePassRate,
    strictPassRate,
    failureReasons,
    warningReasons,
    fieldBreakdown,
    rowResults,
  };
}
