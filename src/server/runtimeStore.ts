import { EventEmitter } from 'events';
import fs from 'fs';
import path from 'path';
import {
  AugmentationQualityReport,
  AugmentedRecord,
  FeedbackEntry,
  RunState,
} from '../shared/types.ts';
import { stringifyCsv } from './csv.ts';

export interface LastArtifactsState {
  runId?: string;
  records?: AugmentedRecord[];
  qualityReport?: AugmentationQualityReport | null;
  generatedCsvPath?: string;
  approvedCsvPath?: string;
}

export const RUNS: Record<string, RunState> = {};
export let LATEST_RUN_ID: string | null = null;
export let LAST_ARTIFACTS: LastArtifactsState = {};

export const runEvents = new EventEmitter();
runEvents.setMaxListeners(100);

export const AUGMENTED_CSV_COLUMNS = [
  'augmented_id',
  'seed_record_id',
  'trial_arm',
  'age_band',
  'sex',
  'primary_comorbidity',
  'adverse_event_term',
  'severity_profile',
  'event_onset',
  'reporting_style',
  'generation_variant',
  'ae_severity',
  'ae_narrative',
  'ae_outcome',
  'ae_action_taken',
  'generated_fields',
  'generated_by_model',
  'generation_timestamp',
  'source_columns',
  'validation_status',
  'validation_message',
  'judge_grounding_score',
  'judge_quality_score',
  'refinement_iteration',
] as const;

const TRAILING_PROVENANCE_COLUMNS = [
  'generated_fields',
  'generated_by_model',
  'generation_timestamp',
  'source_columns',
  'validation_status',
  'validation_message',
  'judge_grounding_score',
  'judge_quality_score',
  'refinement_iteration',
] as const;

export function getAugmentedCsvColumns(run: Pick<RunState, 'domain' | 'records'>): string[] {
  if (run.domain) {
    if (run.domain.name === 'clinical_ae_augmentation') {
      return [...AUGMENTED_CSV_COLUMNS];
    }

    const ordered: string[] = ['augmented_id', 'seed_record_id'];
    const pushUnique = (col: string) => {
      if (col && !ordered.includes(col)) {
        ordered.push(col);
      }
    };

    for (const sCol of run.domain.seedColumns) {
      pushUnique(sCol);
    }
    for (const dim of run.domain.variationDimensions) {
      pushUnique(dim.name);
    }
    pushUnique('generation_variant');
    for (const gCol of run.domain.generatedColumns) {
      pushUnique(gCol.name);
    }
    for (const pCol of TRAILING_PROVENANCE_COLUMNS) {
      pushUnique(pCol);
    }
    return ordered;
  }

  if (run.records.length > 0) {
    const ordered: string[] = ['augmented_id', 'seed_record_id'];
    for (const key of Object.keys(run.records[0])) {
      if (key !== 'judge_rationale' && !ordered.includes(key)) {
        ordered.push(key);
      }
    }
    for (const pCol of TRAILING_PROVENANCE_COLUMNS) {
      if (!ordered.includes(pCol)) ordered.push(pCol);
    }
    return ordered;
  }

  return [...AUGMENTED_CSV_COLUMNS];
}

export function ensureRuntimeDirs(rootDir = process.cwd()): {
  runtimeDir: string;
  logsDir: string;
  outputsDir: string;
  feedbackFile: string;
  runsFile: string;
} {
  const runtimeDir = path.join(rootDir, 'runtime');
  const logsDir = path.join(runtimeDir, 'logs');
  const outputsDir = path.join(runtimeDir, 'outputs');
  fs.mkdirSync(logsDir, { recursive: true });
  fs.mkdirSync(outputsDir, { recursive: true });

  const feedbackFile = path.join(runtimeDir, 'feedback.jsonl');
  const runsFile = path.join(runtimeDir, 'runs.jsonl');

  if (!fs.existsSync(feedbackFile)) {
    fs.writeFileSync(feedbackFile, '', 'utf8');
  }
  if (!fs.existsSync(runsFile)) {
    fs.writeFileSync(runsFile, '', 'utf8');
  }

  return { runtimeDir, logsDir, outputsDir, feedbackFile, runsFile };
}

export function setLatestRun(run: RunState): void {
  RUNS[run.runId] = run;
  LATEST_RUN_ID = run.runId;
  run.updatedAt = new Date().toISOString();
  runEvents.emit(`update:${run.runId}`, run);
}

export function updateLastArtifacts(artifacts: LastArtifactsState): void {
  LAST_ARTIFACTS = { ...LAST_ARTIFACTS, ...artifacts };
}

export function buildRunDotGraph(run: RunState): string {
  const p = run.subAgents.profiler;
  const g = run.subAgents.generation_runner;
  const q = run.subAgents.qa_evaluator;
  const totalDelegations = p.callsExecuted + g.callsExecuted + q.callsExecuted;

  const statusColor = (status: string): string => {
    if (status === 'running') return '#2563eb';
    if (status === 'completed') return '#16a34a';
    if (status === 'failed') return '#dc2626';
    return '#64748b';
  };

  const profilerGeminiPart =
    p.llmCallsExecuted > 0 ? ` | gemini calls: ${p.llmCallsExecuted}` : '';

  const lines = [
    'digraph AgenticClinicalAugmentation {',
    '  rankdir=LR;',
    '  node [shape=box, style="rounded,filled", fontname="Plus Jakarta Sans", fontsize=11];',
    '  edge [fontname="IBM Plex Mono", fontsize=9, color="#475569"];',
    `  supervisor [label="Supervisor Agent\\ndelegations: ${totalDelegations} | gemini calls: ${run.budget.orchestrationCalls}\\nstatus: ${run.status}", fillcolor="#f8fafc", color="#0f172a"];`,
    `  profiler [label="Seed Profiler\\ntask calls: ${p.callsExecuted}${profilerGeminiPart} (${p.durationMs}ms)", fillcolor="#f1f5f9", color="${statusColor(p.status)}"];`,
    `  generation_runner [label="Record Generator\\ntask calls: ${g.callsExecuted} | gemini calls: ${g.llmCallsExecuted} (${g.durationMs}ms)", fillcolor="#f1f5f9", color="${statusColor(g.status)}"];`,
    `  qa_evaluator [label="QA & Grounding Reviewer\\ntask calls: ${q.callsExecuted} | gemini calls: ${q.llmCallsExecuted} (${q.durationMs}ms)", fillcolor="#f1f5f9", color="${statusColor(q.status)}"];`,
    `  human_review [label="Human Review Gate\\nrecords: ${run.records.length}\\nverdict: ${run.verdict ?? 'pending'}", fillcolor="#f8fafc", color="#334155"];`,
    `  supervisor -> profiler [label="task (${p.callsExecuted})"];`,
    '  profiler -> supervisor [label="workload + schema"];',
    `  supervisor -> generation_runner [label="task (${g.callsExecuted})"];`,
    '  generation_runner -> qa_evaluator [label="synthetic records"];',
    `  supervisor -> qa_evaluator [label="task (${q.callsExecuted})"];`,
    '  qa_evaluator -> supervisor [label="validation + grounding"];',
  ];

  if (run.refinementIterationsCompleted > 0) {
    lines.push(
      `  qa_evaluator -> generation_runner [label="refine x${run.refinementIterationsCompleted} (max 2)", color="#d97706"];`
    );
  }
  lines.push('  supervisor -> human_review [label="save_run_report"];');
  lines.push('}');

  return lines.join('\n') + '\n';
}

export function persistRunArtifacts(run: RunState, rootDir = process.cwd()): void {
  const { logsDir, outputsDir, runsFile } = ensureRuntimeDirs(rootDir);

  run.dotGraph = buildRunDotGraph(run);
  const exportColumns = getAugmentedCsvColumns(run);

  if (run.records.length > 0) {
    const generatedCsvPath = path.join(outputsDir, `${run.runId}_generated.csv`);
    fs.writeFileSync(
      generatedCsvPath,
      stringifyCsv(run.records as unknown as Record<string, unknown>[], exportColumns),
      'utf8'
    );
    run.generatedCsvPath = generatedCsvPath;
  }

  if (run.status === 'accepted' && run.records.length > 0) {
    const approvedCsvPath = path.join(outputsDir, `${run.runId}_approved.csv`);
    fs.writeFileSync(
      approvedCsvPath,
      stringifyCsv(run.records as unknown as Record<string, unknown>[], exportColumns),
      'utf8'
    );
    run.approvedCsvPath = approvedCsvPath;
  }

  const logJsonPath = path.join(logsDir, `${run.runId}.json`);
  const logDotPath = path.join(logsDir, `${run.runId}.dot`);
  fs.writeFileSync(logJsonPath, JSON.stringify(run, null, 2), 'utf8');
  fs.writeFileSync(logDotPath, run.dotGraph, 'utf8');

  const summaryLine = JSON.stringify({
    runId: run.runId,
    timestamp: new Date().toISOString(),
    status: run.status,
    domainName: run.domain?.name ?? 'clinical_ae_augmentation',
    verdict: run.verdict ?? null,
    model: run.config.model,
    seedRowCount: run.seedRowCount,
    generatedCount: run.records.length,
    refinementIterations: run.refinementIterationsCompleted,
    rulePassRate: run.qualityReport?.validation.rulePassRate ?? null,
    meanGroundingScore: run.qualityReport?.judge?.meanGroundingScore ?? null,
    totalCalls: run.budget.totalCalls,
  });

  fs.appendFileSync(runsFile, summaryLine + '\n', 'utf8');

  if (run.records.length > 0) {
    updateLastArtifacts({
      runId: run.runId,
      records: run.records,
      qualityReport: run.qualityReport,
      generatedCsvPath: run.generatedCsvPath,
      approvedCsvPath: run.approvedCsvPath,
    });
  }
}

export function appendUserFeedback(
  entry: FeedbackEntry,
  rootDir = process.cwd()
): FeedbackEntry {
  const { feedbackFile } = ensureRuntimeDirs(rootDir);
  fs.appendFileSync(feedbackFile, JSON.stringify(entry) + '\n', 'utf8');
  return entry;
}

export function readUserFeedbackEntries(rootDir = process.cwd()): FeedbackEntry[] {
  const { feedbackFile } = ensureRuntimeDirs(rootDir);
  if (!fs.existsSync(feedbackFile)) return [];
  const raw = fs.readFileSync(feedbackFile, 'utf8').trim();
  if (!raw) return [];

  const entries: FeedbackEntry[] = [];
  for (const line of raw.split('\n')) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    try {
      entries.push(JSON.parse(trimmed) as FeedbackEntry);
    } catch {
      // Ignore malformed line
    }
  }
  return entries;
}

export function hydrateRunsFromDisk(rootDir = process.cwd()): void {
  const { logsDir } = ensureRuntimeDirs(rootDir);
  if (!fs.existsSync(logsDir)) return;

  const files = fs
    .readdirSync(logsDir)
    .filter((f) => f.endsWith('.json'))
    .sort();

  for (const file of files) {
    try {
      const content = fs.readFileSync(path.join(logsDir, file), 'utf8');
      const parsed = JSON.parse(content) as RunState;
      // Only hydrate pure Gemini runs with the current RunState schema
      if (
        parsed &&
        parsed.runId &&
        parsed.progress &&
        parsed.config?.model &&
        !String(parsed.config.model).startsWith('mock-') &&
        !String(parsed.config.model).includes('nvidia')
      ) {
        for (const key of ['profiler', 'generation_runner', 'qa_evaluator'] as const) {
          const card = parsed.subAgents?.[key];
          if (card) {
            card.callsExecuted = card.callsExecuted ?? (card.status === 'completed' ? 1 : 0);
            card.durationMs = card.durationMs ?? 0;
            if (key === 'generation_runner') {
              card.llmCallsExecuted =
                card.llmCallsExecuted ??
                (parsed.budget?.generationCalls ?? 0) + (parsed.budget?.retryCalls ?? 0);
            } else if (key === 'qa_evaluator') {
              card.llmCallsExecuted = card.llmCallsExecuted ?? (parsed.budget?.judgingCalls ?? 0);
            } else {
              card.llmCallsExecuted = card.llmCallsExecuted ?? 0;
            }
          }
        }
        parsed.dotGraph = parsed.dotGraph || buildRunDotGraph(parsed);
        RUNS[parsed.runId] = parsed;
        LATEST_RUN_ID = parsed.runId;
        if (parsed.records && parsed.records.length > 0) {
          updateLastArtifacts({
            runId: parsed.runId,
            records: parsed.records,
            qualityReport: parsed.qualityReport,
            generatedCsvPath: parsed.generatedCsvPath,
            approvedCsvPath: parsed.approvedCsvPath,
          });
        }
      }
    } catch {
      // Skip corrupted or legacy log file
    }
  }
}
