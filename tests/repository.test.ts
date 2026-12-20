import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { create_deep_agent, createInitialRunState, executeAugmentationRun } from '../src/server/agents.ts';
import { parseCsv, stringifyCsv } from '../src/server/csv.ts';
import {
  all_domains,
  buildFallbackDynamicDomain,
  get_domain,
  isClinicalAeSchema,
  sanitizeInferredDomain,
} from '../src/server/domains.ts';
import {
  augmentation_report,
  distribution_comparison,
  diversity_score,
  duplicate_stats,
} from '../src/server/evaluation.ts';
import {
  AVAILABLE_GEMINI_MODELS,
  BudgetRefusalError,
  BudgetTracker,
  DEFAULT_BUDGET,
  DEFAULT_GEMINI_MODEL,
  GEMINI_API_KEY_ENV,
  HARD_CAP,
  LLMClient,
  parseStructuredClinicalOutput,
  parseStructuredJudgeOutput,
} from '../src/server/llmClient.ts';
import {
  ensureOriginalSeedDataset,
  generateFictionalSeedRecords,
  SEED_COLUMNS,
  validateSeedSchema,
} from '../src/server/seedGenerator.ts';
import { summarize, validate_dataframe, validate_value } from '../src/server/validation.ts';

test('1. Pure Gemini configuration & complete removal of MockLLMClient and NVIDIA NIM', () => {
  const domains = all_domains();
  assert.equal(domains.length, 1);
  assert.equal(domains[0].name, 'clinical_ae_augmentation');

  const domain = get_domain('clinical_ae_augmentation');
  assert.ok(Object.isFrozen(domain));
  assert.equal(DEFAULT_GEMINI_MODEL, 'gemini-helium');
  assert.ok(AVAILABLE_GEMINI_MODELS.some((m) => m.id === 'gemini-helium'));
  assert.ok(AVAILABLE_GEMINI_MODELS.some((m) => m.id === 'gemini-3.5-flash-lite'));

  const filesToAudit = [
    '.env.example',
    'server.ts',
    'src/shared/types.ts',
    'src/server/llmClient.ts',
    'src/server/agents.ts',
    'src/App.tsx',
    'src/components/ClinSynthLogo.tsx',
    'src/components/AuthPortal.tsx',
    'src/components/AboutPlatform.tsx',
    'src/components/SeedManager.tsx',
    'src/components/WorkflowGraph.tsx',
  ];
  const forbiddenPatterns = [
    /MockLLMClient/,
    /mock_deterministic/,
    /NVIDIA_API_KEY/,
    /nemotron/i,
    /integrate\.api\.nvidia\.com/i,
    /openai_compatible/,
  ];

  for (const relPath of filesToAudit) {
    const content = fs.readFileSync(path.join(process.cwd(), relPath), 'utf8');
    for (const pattern of forbiddenPatterns) {
      assert.equal(
        pattern.test(content),
        false,
        `Forbidden legacy identifier ${String(pattern)} found in ${relPath}`
      );
    }
  }
});

test('2. Fictional 30-row clinical seed dataset (seed=42) & CSV schema validation', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'seed-check-'));
  try {
    const first = generateFictionalSeedRecords(30, 42);
    const second = generateFictionalSeedRecords(30, 42);
    assert.equal(first.length, 30);
    assert.deepEqual(first, second);

    const ensured = ensureOriginalSeedDataset(tmpDir);
    assert.equal(ensured.records.length, 30);
    assert.deepEqual(ensured.columns, [...SEED_COLUMNS]);
    assert.ok(fs.existsSync(path.join(tmpDir, 'data', 'original', 'clinical_ae_seed_30.csv')));

    const csvStr = stringifyCsv(
      first as unknown as Record<string, unknown>[],
      [...SEED_COLUMNS]
    );
    const parsed = parseCsv(csvStr);
    assert.equal(validateSeedSchema(parsed.headers, parsed.rows).valid, true);
    assert.equal(validateSeedSchema([], []).valid, false);
    assert.equal(validateSeedSchema([...SEED_COLUMNS], []).valid, false);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('3. Multi-agent Supervisor + 3 specialist sub-agents wiring & tool authorization', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'agent-check-'));
  try {
    const domain = get_domain('clinical_ae_augmentation');
    const seeds = generateFictionalSeedRecords(3, 42);
    const budget = new BudgetTracker(false);
    const state = createInitialRunState(
      'run-check',
      {
        model: 'gemini-helium',
        multiplier: 1,
        seedRowLimit: 3,
        shuffleSeed: false,
        allowBudgetOverride: false,
      },
      3
    );

    const sys = create_deep_agent({
      runState: state,
      domain,
      seedRows: seeds,
      llmClient: new LLMClient({ model: 'gemini-helium', budgetTracker: budget }),
      budgetTracker: budget,
      rootDir: tmpDir,
    });

    assert.deepEqual(Object.keys(sys.supervisor.tools).sort(), [
      'read_user_feedback',
      'save_run_report',
      'task',
      'write_todos',
    ]);
    assert.deepEqual(Object.keys(sys.supervisor.subagents.profiler.tools), ['profile_seed']);
    assert.deepEqual(Object.keys(sys.supervisor.subagents.generation_runner.tools).sort(), [
      'refine_flagged_rows',
      'run_augmentation',
    ]);
    assert.deepEqual(Object.keys(sys.supervisor.subagents.qa_evaluator.tools).sort(), [
      'augmentation_quality_report',
      'flag_low_quality_rows',
      'get_validation_report',
      'run_llm_judge',
    ]);

    await assert.rejects(
      () => sys.invokeTool('profiler', 'run_augmentation', {}),
      /not authorized/
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('4. Validation rules (pass/warn/fail) and clinical quality evaluation metrics', () => {
  const domain = get_domain('clinical_ae_augmentation');
  const sevSpec = domain.generatedColumns.find((c) => c.name === 'ae_severity')!;
  const narSpec = domain.generatedColumns.find((c) => c.name === 'ae_narrative')!;

  assert.equal(validate_value(sevSpec, '').status, 'fail');
  assert.equal(validate_value(sevSpec, 'invalid-grade').status, 'fail');
  assert.equal(validate_value(sevSpec, 'moderate').status, 'pass');

  assert.equal(
    validate_value(narSpec, 'Too short nausea note.', { adverse_event_term: 'nausea' }).status,
    'fail'
  );

  const validNarrative =
    'Fictional participant in Arm A experienced mild nausea shortly after first dose; symptom resolved without concomitant medication and the participant recovered completely.';
  const rows = [
    {
      augmented_id: 'aug-00000',
      seed_record_id: 'S1',
      trial_arm: 'Arm A',
      age_band: '35-49',
      sex: 'Female',
      primary_comorbidity: 'None',
      adverse_event_term: 'nausea',
      ae_severity: 'mild',
      ae_narrative: validNarrative,
      ae_outcome: 'recovered',
      ae_action_taken: 'none',
      generation_variant: 'v1',
    },
    {
      augmented_id: 'aug-00001',
      seed_record_id: 'S1',
      trial_arm: 'Arm A',
      age_band: '35-49',
      sex: 'Female',
      primary_comorbidity: 'None',
      adverse_event_term: 'nausea',
      ae_severity: 'mild',
      ae_narrative: validNarrative,
      ae_outcome: 'recovered',
      ae_action_taken: 'none',
      generation_variant: 'v1',
    },
  ];

  const rowVals = validate_dataframe(domain, rows);
  assert.equal(rowVals[0].status, 'pass');
  assert.equal(rowVals[1].status, 'warn');

  const summary = summarize(rowVals, domain);
  assert.equal(summary.rulePassRate, 1);
  assert.equal(duplicate_stats(rows).exactDuplicateCount, 1);
  assert.equal(diversity_score(rows).meanPairwiseJaccardDistance, 0);
  assert.equal(distribution_comparison(domain, [rows[0]], rows).maxDriftPct, 0);
  assert.equal(augmentation_report(domain, [rows[0]], rows).effectiveMultiplier, 2);
});

test('5. Gemini LLMClient credential validation, JSON parsing, and budget guardrails', () => {
  const b1 = new BudgetTracker(false);
  b1.checkPlannedCalls(390);

  assert.throws(
    () => new BudgetTracker(false).checkPlannedCalls(450),
    (err: unknown) =>
      err instanceof BudgetRefusalError &&
      err.recoverable === true &&
      err.limit === DEFAULT_BUDGET
  );

  const bOverride = new BudgetTracker(true);
  bOverride.checkPlannedCalls(550);

  assert.throws(
    () => new BudgetTracker(true).checkPlannedCalls(605),
    (err: unknown) =>
      err instanceof BudgetRefusalError && err.recoverable === false && err.limit === HARD_CAP
  );

  const missingKeyClient = new LLMClient({ apiKeyOverride: '' });
  assert.throws(() => missingKeyClient.ensure_ready(), /GEMINI_API_KEY is not configured/);

  const fenced =
    '```json\n{"ae_severity":"mild","ae_narrative":"' +
    'a'.repeat(135) +
    '","ae_outcome":"recovered","ae_action_taken":"none"}\n```';
  assert.equal(parseStructuredClinicalOutput(fenced).ae_severity, 'mild');
  assert.throws(() => parseStructuredClinicalOutput('{invalid'), /Malformed JSON/);
  assert.throws(
    () => parseStructuredJudgeOutput('{"grounding_score": 4.5, "quality_score": 5}'),
    /must be integer 1\.\.5/
  );
});

test('6. Live Google Gemini API multi-agent synthesis & judging verification (default clinical seed)', async (t) => {
  const apiKey = process.env[GEMINI_API_KEY_ENV]?.trim();
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    t.skip('GEMINI_API_KEY not set in environment');
    return;
  }

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gemini-live-test-'));
  try {
    const seeds = generateFictionalSeedRecords(2, 42);
    const run = await executeAugmentationRun(
      {
        model: 'gemini-helium',
        multiplier: 1,
        seedRowLimit: 2,
        shuffleSeed: false,
        allowBudgetOverride: false,
      },
      seeds,
      undefined,
      tmpDir
    );

    assert.equal(run.status, 'awaiting_human_review');
    assert.equal(run.records.length, 2);
    assert.ok((run.qualityReport?.validation.rulePassRate ?? 0) > 0);
    assert.ok(run.qualityReport?.judge?.meanGroundingScore !== null);
    assert.ok(run.generatedCsvPath && fs.existsSync(run.generatedCsvPath));
    assert.ok(run.subAgents.profiler.callsExecuted >= 1);
    assert.ok(run.subAgents.generation_runner.callsExecuted >= 1);
    assert.ok(run.subAgents.qa_evaluator.callsExecuted >= 4);
    assert.ok(run.subAgents.generation_runner.llmCallsExecuted >= 2);
    assert.ok(run.subAgents.qa_evaluator.llmCallsExecuted >= 2);
    assert.ok(run.dotGraph.includes('digraph AgenticClinicalAugmentation'));
    assert.ok(fs.existsSync(path.join(tmpDir, 'runtime', 'logs', `${run.runId}.dot`)));
    const verdictBullets = (run.verdictRationale ?? '')
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => /^[-*•]\s+/.test(l));
    assert.ok(
      verdictBullets.length >= 2,
      `Expected bulleted Supervisor Verdict rationale, got: ${run.verdictRationale}`
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('7. Schema-agnostic CSV validation, dynamic domain sanitization, and anti-copy-paste guard', () => {
  const customCsv = [
    'order_id,customer_tier,product_category,monthly_spend_usd,support_ticket_summary',
    'ORD-901,Enterprise,Cloud Storage,4200,"Intermittent webhook retry spike during nightly backup sync across multi-region buckets after policy update."',
    'ORD-902,Growth,Analytics Suite,890,"Dashboard export latency exceeded threshold when filtering ninety-day cohort retention metrics."',
  ].join('\n');

  const parsed = parseCsv(customCsv);
  assert.equal(isClinicalAeSchema(parsed.headers), false);
  const check = validateSeedSchema(parsed.headers, parsed.rows);
  assert.equal(check.valid, true);
  assert.equal(check.rows.length, 2);

  // Duplicate column names or empty data rows must fail cleanly
  assert.equal(
    validateSeedSchema(['col_a', 'col_a'], [{ col_a: 'x' }]).valid,
    false
  );
  assert.equal(validateSeedSchema(['col_a'], [{ col_a: '   ' }]).valid, false);

  // Dynamic domain sanitization prevents collisions with seed/system columns
  const dynDomain = sanitizeInferredDomain(
    {
      name: 'SaaS Order Ticket Augmentation',
      title: 'SaaS Order Ticket Augmentation',
      description: 'Augments enterprise support order tickets.',
      variationDimensions: [
        {
          name: 'order_id', // colliding name -> must be renamed safely
          description: 'Escalation urgency posture',
          values: ['routine triage', 'priority escalation', 'executive incident'],
        },
      ],
      generatedColumns: [
        {
          name: 'customer_tier', // colliding name -> must be renamed safely
          dtype: 'categorical',
          description: 'Assigned resolution priority',
          allowedValues: ['Low', 'Medium', 'High'],
        },
        {
          name: 'resolution_outcome',
          dtype: 'categorical',
          description: 'Ticket resolution disposition',
          allowedValues: ['resolved', 'mitigated', 'escalated'],
        },
        {
          name: 'support_ticket_summary', // colliding name -> must be renamed safely
          dtype: 'text',
          description: 'Synthesized engineering investigation narrative',
        },
      ],
    },
    parsed.headers
  );

  assert.deepEqual(dynDomain.seedColumns, parsed.headers);
  assert.equal(dynDomain.variationDimensions.length, 3);
  assert.equal(dynDomain.generatedColumns.length, 3);
  for (const col of dynDomain.generatedColumns) {
    assert.equal(parsed.headers.includes(col.name), false);
  }
  const fallback = buildFallbackDynamicDomain(parsed.headers);
  assert.equal(fallback.variationDimensions.length, 3);
  assert.ok(fallback.generatedColumns.some((c) => c.dtype === 'text'));

  // Anti-copy-paste guard rejects verbatim copy-paste of a long seed cell
  const textSpec = dynDomain.generatedColumns.find((c) => c.dtype === 'text')!;
  const longSeedValue =
    'Intermittent webhook retry spike during nightly backup sync across multi-region buckets after policy update requiring immediate engineering review.';
  const copyPasteCheck = validate_value(textSpec, longSeedValue, {
    support_ticket_summary: longSeedValue,
  });
  assert.equal(copyPasteCheck.status, 'fail');
});

test('8. Live Google Gemini API end-to-end multi-agent run on arbitrary non-clinical CSV schema', async (t) => {
  const apiKey = process.env[GEMINI_API_KEY_ENV]?.trim();
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    t.skip('GEMINI_API_KEY not set in environment');
    return;
  }

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gemini-custom-csv-test-'));
  try {
    const customCsv = [
      'ticket_code,account_plan,module_area,arr_usd,reported_symptom',
      'TCK-7701,Enterprise,Billing API,48000,"Invoice webhook payload intermittently dropped tax line items for multi-currency subscriptions"',
      'TCK-7702,Business,SSO Gateway,14500,"SAML assertion clock-skew validation rejected login attempts from federated EU identity provider"',
    ].join('\n');

    const parsed = parseCsv(customCsv);
    const schemaCheck = validateSeedSchema(parsed.headers, parsed.rows);
    assert.equal(schemaCheck.valid, true);

    const run = await executeAugmentationRun(
      {
        model: 'gemini-helium',
        multiplier: 1,
        seedRowLimit: 2,
        shuffleSeed: false,
        allowBudgetOverride: false,
      },
      schemaCheck.rows,
      undefined,
      tmpDir
    );

    assert.equal(run.status, 'awaiting_human_review');
    assert.equal(run.records.length, 2);
    assert.ok(run.domain, 'Dynamic domain config should be attached to run state');
    assert.notEqual(run.domain.name, 'clinical_ae_augmentation');
    assert.deepEqual(run.domain.seedColumns, parsed.headers);
    assert.ok(
      run.subAgents.profiler.llmCallsExecuted >= 1,
      'Seed Profiler must invoke Gemini to infer custom CSV schema domain'
    );
    const customVerdictBullets = (run.verdictRationale ?? '')
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => /^[-*•]\s+/.test(l));
    assert.ok(
      customVerdictBullets.length >= 2,
      `Expected bulleted Supervisor Verdict rationale on custom CSV run, got: ${run.verdictRationale}`
    );

    const expectedSeedIds = new Set(['TCK-7701', 'TCK-7702']);
    for (const rec of run.records) {
      assert.ok(expectedSeedIds.has(rec.seed_record_id));
      for (const seedCol of parsed.headers) {
        assert.ok(
          String(rec[seedCol] ?? '').trim().length > 0,
          `Preserved seed column ${seedCol} must be non-empty`
        );
      }
      for (const genCol of run.domain.generatedColumns) {
        const genVal = String(rec[genCol.name] ?? '').trim();
        assert.ok(genVal.length > 0, `Inferred generated column ${genCol.name} must be non-empty`);
        // Verify not a verbatim copy-paste of reported_symptom
        assert.notEqual(
          genVal.toLowerCase(),
          String(rec.reported_symptom ?? '').trim().toLowerCase()
        );
      }
      assert.ok(
        typeof rec.judge_grounding_score === 'number' &&
          Number.isInteger(rec.judge_grounding_score) &&
          rec.judge_grounding_score >= 1 &&
          rec.judge_grounding_score <= 5
      );
    }

    assert.ok(run.generatedCsvPath && fs.existsSync(run.generatedCsvPath));
    const exportedCsv = fs.readFileSync(run.generatedCsvPath, 'utf8');
    const exportedParsed = parseCsv(exportedCsv);
    assert.equal(exportedParsed.rows.length, 2);
    for (const seedCol of parsed.headers) {
      assert.ok(
        exportedParsed.headers.includes(seedCol),
        `Exported CSV must include custom seed column ${seedCol}`
      );
    }
    for (const genCol of run.domain.generatedColumns) {
      assert.ok(
        exportedParsed.headers.includes(genCol.name),
        `Exported CSV must include inferred generated column ${genCol.name}`
      );
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
