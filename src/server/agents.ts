import { GoogleGenAI } from '@google/genai';
import {
  AugmentationQualityReport,
  DomainConfig,
  ExecutionStage,
  FeedbackEntry,
  FlaggedRowInfo,
  JudgeSummary,
  RunConfig,
  RunState,
  SeedRecord,
  ValidationSummary,
} from '../shared/types.ts';
import { get_domain, isClinicalAeSchema } from './domains.ts';
import { augmentation_report } from './evaluation.ts';
import {
  BudgetRefusalError,
  BudgetTracker,
  DEFAULT_BUDGET,
  DEFAULT_GEMINI_MODEL,
  GEMINI_API_KEY_ENV,
  HARD_CAP,
  LLMClient,
  MAX_REFINEMENT_ITERATIONS,
} from './llmClient.ts';
import {
  buildRunDotGraph,
  LAST_ARTIFACTS,
  persistRunArtifacts,
  readUserFeedbackEntries,
  RUNS,
  setLatestRun,
} from './runtimeStore.ts';
import {
  detectSeedIdColumn,
  extractSeedHeaders,
  resolveSeedRecordId,
} from './seedGenerator.ts';
import { summarize, validate_dataframe } from './validation.ts';

export type AgentName = 'supervisor' | 'profiler' | 'generation_runner' | 'qa_evaluator';

export interface AgentToolSpec<TArgs = Record<string, unknown>, TResult = unknown> {
  readonly name: string;
  readonly description: string;
  readonly execute: (args: TArgs) => Promise<TResult>;
}

export interface SubAgentSpec {
  readonly name: Exclude<AgentName, 'supervisor'>;
  readonly title: string;
  readonly description: string;
  readonly tools: Record<string, AgentToolSpec<any, any>>;
}

export interface DeepAgentSystem {
  readonly supervisor: {
    readonly name: 'supervisor';
    readonly tools: Record<string, AgentToolSpec<any, any>>;
    readonly subagents: Record<Exclude<AgentName, 'supervisor'>, SubAgentSpec>;
  };
  invokeTool: <T = unknown>(
    caller: AgentName,
    toolName: string,
    args?: Record<string, unknown>
  ) => Promise<T>;
  runWorkflow: () => Promise<RunState>;
}

export interface CreateDeepAgentParams {
  runState: RunState;
  domain?: DomainConfig;
  seedRows: SeedRecord[];
  llmClient: LLMClient;
  budgetTracker: BudgetTracker;
  rootDir?: string;
}

function headersMatchDomain(seedHeaders: readonly string[], domain: DomainConfig): boolean {
  if (seedHeaders.length !== domain.seedColumns.length) return false;
  const set = new Set(seedHeaders);
  return domain.seedColumns.every((c) => set.has(c));
}

export function create_deep_agent(params: CreateDeepAgentParams): DeepAgentSystem {
  const {
    runState,
    domain: initialDomain = get_domain('clinical_ae_augmentation'),
    seedRows,
    llmClient,
    budgetTracker,
    rootDir = process.cwd(),
  } = params;

  let activeDomain: DomainConfig = initialDomain;
  runState.domain = activeDomain;

  const seedHeaders = extractSeedHeaders(seedRows);
  const idColumn = detectSeedIdColumn(seedHeaders, seedRows);

  const seedRowsById = new Map<string, SeedRecord>();
  seedRows.forEach((s, idx) => {
    const resolvedId = resolveSeedRecordId(s, idx, idColumn);
    seedRowsById.set(resolvedId, s);
    if (s.record_id) {
      seedRowsById.set(s.record_id, s);
    }
  });

  let latestValidation: ValidationSummary | null = null;
  let latestJudge: JudgeSummary | null = null;
  let latestQuality: AugmentationQualityReport | null = null;
  let refineCallsExecuted = 0;

  const emitUpdate = () => {
    runState.domain = activeDomain;
    runState.budget = budgetTracker.snapshot();
    runState.subAgents.generation_runner.llmCallsExecuted =
      budgetTracker.generationCalls + budgetTracker.retryCalls;
    runState.subAgents.qa_evaluator.llmCallsExecuted = budgetTracker.judgingCalls;
    runState.dotGraph = buildRunDotGraph(runState);
    setLatestRun(runState);
  };

  const setProgress = (
    stage: ExecutionStage,
    headline: string,
    detail: string,
    completedUnits: number,
    totalUnits: number,
    percent: number
  ) => {
    runState.progress = {
      stage,
      headline,
      detail,
      completedUnits,
      totalUnits,
      percent: Math.max(0, Math.min(100, Math.round(percent))),
    };
    emitUpdate();
  };

  // --- Specialist Sub-Agent 1: Profiler ---
  const profileSeedTool: AgentToolSpec<
    { multiplier: number },
    NonNullable<RunState['profileSummary']>
  > = {
    name: 'profile_seed',
    description:
      'Inspect uploaded seed CSV schema, dynamically infer domain variation dimensions and synthetic columns when custom, and verify Gemini call workload',
    execute: async ({ multiplier }) => {
      if (seedRows.length === 0 || seedHeaders.length === 0) {
        throw new Error('Seed dataset has 0 rows or no columns.');
      }
      if (!Number.isInteger(multiplier) || multiplier < 1) {
        throw new Error(`Invalid multiplier "${multiplier}": must be an integer >= 1.`);
      }

      // Verify Gemini API key readiness upfront before progressing
      llmClient.ensure_ready();

      const estimatedGenerationCalls = seedRows.length * multiplier;
      const estimatedJudgeCalls = estimatedGenerationCalls;
      const estimatedMaxRefinementCalls = Math.ceil(estimatedGenerationCalls * 0.25);
      const mandatoryCalls = estimatedGenerationCalls + estimatedJudgeCalls;

      // Enforce call budget bounds before invoking schema inference or record synthesis
      budgetTracker.estimatedTotalCalls = mandatoryCalls;
      budgetTracker.checkPlannedCalls(mandatoryCalls);

      // Dynamically infer domain schema when uploaded CSV differs from the current domain
      if (!headersMatchDomain(seedHeaders, activeDomain)) {
        if (isClinicalAeSchema(seedHeaders)) {
          activeDomain = get_domain('clinical_ae_augmentation');
        } else {
          setProgress(
            'profiling',
            'Profiling custom CSV schema with Gemini',
            `Analyzing ${seedHeaders.length} uploaded columns (${seedHeaders.slice(0, 4).join(', ')}${
              seedHeaders.length > 4 ? ', ...' : ''
            })`,
            0,
            seedRows.length,
            7
          );
          const orchBefore = budgetTracker.orchestrationCalls + budgetTracker.retryCalls;
          activeDomain = await llmClient.infer_domain_config(seedHeaders, seedRows.slice(0, 5));
          const orchDelta =
            budgetTracker.orchestrationCalls + budgetTracker.retryCalls - orchBefore;
          runState.subAgents.profiler.llmCallsExecuted += Math.max(0, orchDelta);
        }
        runState.domain = activeDomain;
      }

      const variationSpaceSize = activeDomain.variationDimensions.reduce(
        (acc, d) => acc * d.values.length,
        1
      );

      const summary = {
        rowCount: seedRows.length,
        columns: [...activeDomain.seedColumns],
        generatedColumns: activeDomain.generatedColumns.map((c) => c.name),
        inferredDomainName: activeDomain.name,
        variationSpaceSize,
        estimatedGenerationCalls,
        estimatedJudgeCalls,
        estimatedMaxRefinementCalls,
        estimatedTotalCalls: mandatoryCalls,
        withinDefaultBudget: mandatoryCalls <= DEFAULT_BUDGET,
        withinHardCap: mandatoryCalls <= HARD_CAP,
      };

      runState.profileSummary = summary;
      return summary;
    },
  };

  const profilerAgent: SubAgentSpec = {
    name: 'profiler',
    title: 'Seed Profiler',
    description: 'Profiles arbitrary seed CSV schemas, infers domain augmentation fields, and checks workload',
    tools: {
      profile_seed: profileSeedTool,
    },
  };

  // --- Specialist Sub-Agent 2: Generation Runner ---
  const runAugmentationTool: AgentToolSpec<
    { numRecords: number; shuffleSeed: boolean; humanFeedback?: string },
    { generatedCount: number; failedCount: number; errors: string[] }
  > = {
    name: 'run_augmentation',
    description: 'Generate structured synthetic augmented records grounded in the seed CSV with Gemini',
    execute: async ({ numRecords, shuffleSeed, humanFeedback }) => {
      setProgress(
        'generating',
        `Generating synthetic records (${activeDomain.title})`,
        `0 of ${numRecords} records completed`,
        0,
        numRecords,
        10
      );

      const batch = await llmClient.generate_augmented(activeDomain, seedRows, numRecords, {
        shuffleSeed,
        humanFeedback,
        onProgress: (done, total) => {
          runState.subAgents.generation_runner.summaryText = `Generated ${done} of ${total} records`;
          const pct = 10 + (done / Math.max(1, total)) * 45;
          setProgress(
            'generating',
            `Generating synthetic records (${activeDomain.title})`,
            `${done} of ${total} records completed`,
            done,
            total,
            pct
          );
        },
      });

      runState.records = batch.records;
      runState.failedGenerationCount += batch.failedCount;
      runState.generationErrors.push(...batch.errors);

      if (batch.records.length === 0) {
        throw new Error(
          `Gemini generation failed (${batch.failedCount} failed). ${
            batch.errors[0] ?? 'Check your GEMINI_API_KEY configuration.'
          }`
        );
      }

      return {
        generatedCount: batch.records.length,
        failedCount: batch.failedCount,
        errors: batch.errors,
      };
    },
  };

  const refineFlaggedRowsTool: AgentToolSpec<
    { flaggedRows: FlaggedRowInfo[]; humanFeedback?: string },
    { regeneratedCount: number; failedCount: number; iteration: number }
  > = {
    name: 'refine_flagged_rows',
    description: 'Regenerate flagged records with QA critique while preserving passing rows',
    execute: async ({ flaggedRows, humanFeedback }) => {
      if (refineCallsExecuted >= MAX_REFINEMENT_ITERATIONS) {
        throw new Error(
          `Refinement limit enforced: maximum ${MAX_REFINEMENT_ITERATIONS} refinement iterations already executed.`
        );
      }

      refineCallsExecuted += 1;
      const currentIter = refineCallsExecuted;

      setProgress(
        'refining',
        `Refining flagged records (Pass ${currentIter} of ${MAX_REFINEMENT_ITERATIONS})`,
        `Updating ${flaggedRows.length} flagged record(s) with QA feedback`,
        0,
        flaggedRows.length,
        82
      );

      const result = await llmClient.regenerate_flagged_rows(
        activeDomain,
        runState.records,
        seedRowsById,
        flaggedRows,
        {
          iteration: currentIter,
          humanFeedback,
          onProgress: (done, total) => {
            runState.subAgents.generation_runner.summaryText = `Refining ${done} of ${total} flagged records`;
            setProgress(
              'refining',
              `Refining flagged records (Pass ${currentIter} of ${MAX_REFINEMENT_ITERATIONS})`,
              `${done} of ${total} flagged record(s) updated`,
              done,
              total,
              82 + (done / Math.max(1, total)) * 8
            );
          },
        }
      );

      runState.records = result.records;
      runState.refinementIterationsCompleted = currentIter;
      runState.failedGenerationCount += result.failedCount;
      runState.generationErrors.push(...result.errors);

      return {
        regeneratedCount: result.regeneratedCount,
        failedCount: result.failedCount,
        iteration: currentIter,
      };
    },
  };

  const generationRunnerAgent: SubAgentSpec = {
    name: 'generation_runner',
    title: 'Record Generator',
    description: 'Synthesizes structured domain records and refines flagged rows',
    tools: {
      run_augmentation: runAugmentationTool,
      refine_flagged_rows: refineFlaggedRowsTool,
    },
  };

  // --- Specialist Sub-Agent 3: QA Evaluator ---
  const getValidationReportTool: AgentToolSpec<Record<string, never>, ValidationSummary> = {
    name: 'get_validation_report',
    description: 'Validate generated records against active domain schema and grounding rules',
    execute: async () => {
      const rowResults = validate_dataframe(
        activeDomain,
        runState.records as unknown as Record<string, unknown>[]
      );
      rowResults.forEach((res, idx) => {
        if (runState.records[idx]) {
          runState.records[idx].validation_status = res.status;
          runState.records[idx].validation_message = res.message;
        }
      });
      latestValidation = summarize(rowResults, activeDomain);
      return latestValidation;
    },
  };

  const runLlmJudgeTool: AgentToolSpec<{ onlyIds?: string[] }, JudgeSummary> = {
    name: 'run_llm_judge',
    description: 'Score synthetic records (1-5) for seed grounding and internal coherence',
    execute: async ({ onlyIds }) => {
      const subset =
        onlyIds && onlyIds.length > 0
          ? runState.records.filter((r) => onlyIds.includes(r.augmented_id))
          : runState.records;

      const isPartialRejudge = Boolean(onlyIds && onlyIds.length > 0);
      setProgress(
        isPartialRejudge ? 'refining' : 'evaluating',
        isPartialRejudge ? 'Re-evaluating refined records' : 'Evaluating seed grounding & quality',
        `0 of ${subset.length} records reviewed`,
        0,
        subset.length,
        isPartialRejudge ? 90 : 58
      );

      const subsetSummary = await llmClient.judge_dataframe(
        activeDomain,
        subset,
        activeDomain.generatedColumns.map((c) => c.name),
        (done, total) => {
          runState.subAgents.qa_evaluator.summaryText = `Reviewed ${done} of ${total} records`;
          const basePct = isPartialRejudge ? 90 : 58;
          const span = isPartialRejudge ? 6 : 22;
          setProgress(
            isPartialRejudge ? 'refining' : 'evaluating',
            isPartialRejudge ? 'Re-evaluating refined records' : 'Evaluating seed grounding & quality',
            `${done} of ${total} records reviewed`,
            done,
            total,
            basePct + (done / Math.max(1, total)) * span
          );
        }
      );

      const mergedScores = {
        ...(latestJudge?.scoresByRecordId ?? {}),
        ...subsetSummary.scoresByRecordId,
      };

      const allEvaluated = Object.values(mergedScores);
      const evaluatedCount = allEvaluated.length;
      const meanGroundingScore =
        evaluatedCount > 0
          ? Number(
              (
                allEvaluated.reduce((acc, s) => acc + s.grounding_score, 0) / evaluatedCount
              ).toFixed(2)
            )
          : null;
      const meanQualityScore =
        evaluatedCount > 0
          ? Number(
              (
                allEvaluated.reduce((acc, s) => acc + s.quality_score, 0) / evaluatedCount
              ).toFixed(2)
            )
          : null;
      const lowGroundingCount = allEvaluated.filter((s) => s.grounding_score < 4).length;

      latestJudge = {
        evaluatedCount,
        failedJudgeCalls: (latestJudge?.failedJudgeCalls ?? 0) + subsetSummary.failedJudgeCalls,
        meanGroundingScore,
        meanQualityScore,
        lowGroundingCount,
        scoresByRecordId: mergedScores,
      };

      return latestJudge;
    },
  };

  const augmentationQualityReportTool: AgentToolSpec<
    Record<string, never>,
    AugmentationQualityReport
  > = {
    name: 'augmentation_quality_report',
    description: 'Compute duplicate stats, diversity, distributions, and variation coverage',
    execute: async () => {
      latestQuality = augmentation_report(
        activeDomain,
        seedRows as unknown as Record<string, unknown>[],
        runState.records as unknown as Record<string, unknown>[],
        latestJudge
      );
      runState.qualityReport = latestQuality;
      return latestQuality;
    },
  };

  const flagLowQualityRowsTool: AgentToolSpec<
    { humanFeedback?: string; targetedIds?: string[] },
    FlaggedRowInfo[]
  > = {
    name: 'flag_low_quality_rows',
    description: 'Flag records with validation failures, grounding score < 4, or rework targets',
    execute: async ({ humanFeedback, targetedIds }) => {
      if (!latestValidation) {
        await getValidationReportTool.execute({});
      }

      const targetSet = new Set(targetedIds ?? []);
      const flagged: FlaggedRowInfo[] = [];

      runState.records.forEach((rec, idx) => {
        const rowVal = latestValidation?.rowResults[idx];
        const judgeEntry = latestJudge?.scoresByRecordId[rec.augmented_id];
        const gScore = judgeEntry?.grounding_score ?? rec.judge_grounding_score ?? null;

        const reasons: string[] = [];
        if ((rowVal?.status ?? rec.validation_status) === 'fail') {
          reasons.push(`Validation failure: ${rowVal?.message ?? rec.validation_message}`);
        }
        if (gScore !== null && gScore < 4) {
          reasons.push(`Low grounding score (${gScore}/5)`);
        }
        if (targetSet.has(rec.augmented_id)) {
          reasons.push('Selected for human rework');
        }

        if (reasons.length > 0) {
          flagged.push({
            augmented_id: rec.augmented_id,
            seed_record_id: rec.seed_record_id,
            reasons,
            critique: [
              judgeEntry?.critique ?? rec.judge_rationale ?? '',
              humanFeedback ? `Reviewer note: ${humanFeedback}` : '',
            ]
              .filter(Boolean)
              .join(' '),
            validation_status: rowVal?.status ?? rec.validation_status,
            grounding_score: gScore,
          });
        }
      });

      runState.flaggedRows = flagged;
      return flagged;
    },
  };

  const qaEvaluatorAgent: SubAgentSpec = {
    name: 'qa_evaluator',
    title: 'QA & Grounding Reviewer',
    description: 'Checks schema compliance, narrative diversity, and seed grounding scores',
    tools: {
      get_validation_report: getValidationReportTool,
      augmentation_quality_report: augmentationQualityReportTool,
      run_llm_judge: runLlmJudgeTool,
      flag_low_quality_rows: flagLowQualityRowsTool,
    },
  };

  const subagents: Record<Exclude<AgentName, 'supervisor'>, SubAgentSpec> = {
    profiler: profilerAgent,
    generation_runner: generationRunnerAgent,
    qa_evaluator: qaEvaluatorAgent,
  };

  async function invokeTool<T = unknown>(
    caller: AgentName,
    toolName: string,
    args: Record<string, unknown> = {}
  ): Promise<T> {
    const registry = caller === 'supervisor' ? supervisorTools : subagents[caller]?.tools;

    if (!registry || !(toolName in registry)) {
      throw new Error(`Agent "${caller}" is not authorized to invoke tool "${toolName}".`);
    }

    const spec = registry[toolName];
    const startMs = Date.now();
    if (caller !== 'supervisor') {
      runState.subAgents[caller].status = 'running';
      emitUpdate();
    }

    try {
      const output = (await spec.execute(args)) as T;
      const elapsed = Date.now() - startMs;
      if (caller !== 'supervisor') {
        runState.subAgents[caller].callsExecuted += 1;
        runState.subAgents[caller].durationMs += elapsed;
        runState.subAgents[caller].status = 'completed';
        emitUpdate();
      }
      return output;
    } catch (err) {
      const elapsed = Date.now() - startMs;
      if (caller !== 'supervisor') {
        runState.subAgents[caller].durationMs += elapsed;
        runState.subAgents[caller].status = 'failed';
        runState.subAgents[caller].summaryText =
          err instanceof Error ? err.message : String(err);
        emitUpdate();
      }
      throw err;
    }
  }

  // --- Supervisor Tools ---
  const writeTodosTool: AgentToolSpec<{ stageNote: string }, string> = {
    name: 'write_todos',
    description: 'Update active orchestration milestone',
    execute: async ({ stageNote }) => stageNote,
  };

  const readUserFeedbackTool: AgentToolSpec<Record<string, never>, FeedbackEntry[]> = {
    name: 'read_user_feedback',
    description: 'Read persisted human review feedback',
    execute: async () => readUserFeedbackEntries(rootDir),
  };

  const taskDelegationTool: AgentToolSpec<
    {
      subagent: Exclude<AgentName, 'supervisor'>;
      toolName: string;
      toolArgs?: Record<string, unknown>;
    },
    unknown
  > = {
    name: 'task',
    description: 'Delegate work to Profiler, Record Generator, or QA & Grounding Reviewer',
    execute: async ({ subagent, toolName, toolArgs = {} }) => {
      if (!(subagent in subagents)) {
        throw new Error(`Unknown sub-agent "${subagent}"`);
      }
      return await invokeTool(subagent, toolName, toolArgs);
    },
  };

  const saveRunReportTool: AgentToolSpec<
    { verdict: string; rationale: string },
    { saved: boolean; runId: string; verdict: string }
  > = {
    name: 'save_run_report',
    description: 'Finalize run summary and persist generated CSV artifacts',
    execute: async ({ verdict, rationale }) => {
      runState.verdict = verdict;
      runState.verdictRationale = rationale;
      runState.status = 'awaiting_human_review';
      runState.completedAt = new Date().toISOString();
      setProgress(
        'completed',
        'Generation complete — ready for review',
        `${runState.records.length} synthetic records validated and ready`,
        runState.records.length,
        runState.records.length,
        100
      );
      persistRunArtifacts(runState, rootDir);
      emitUpdate();
      return { saved: true, runId: runState.runId, verdict };
    },
  };

  const supervisorTools: Record<string, AgentToolSpec<any, any>> = {
    write_todos: writeTodosTool,
    read_user_feedback: readUserFeedbackTool,
    task: taskDelegationTool,
    save_run_report: saveRunReportTool,
  };

  async function synthesizeSupervisorVerdict(
    quality: AugmentationQualityReport,
    flaggedCount: number,
    iterationsUsed: number
  ): Promise<{ verdict: string; rationale: string }> {
    const rulePass = quality.validation.rulePassRate;
    const meanGround = quality.judge?.meanGroundingScore ?? null;
    const div = quality.diversity.meanPairwiseJaccardDistance;

    const meetsThresholds =
      rulePass >= 1.0 && (meanGround === null || meanGround >= 4.2) && flaggedCount === 0;
    const defaultVerdict = meetsThresholds ? 'Ready for Approval' : 'Review Recommended';

    const fallbackRationale = meetsThresholds
      ? [
          `- Synthesized ${quality.generatedRowCount} domain-aligned records for "${activeDomain.title}" (${activeDomain.seedColumns.length} seed columns expanded with ${activeDomain.generatedColumns.length} synthetic fields).`,
          `- Achieved ${(rulePass * 100).toFixed(0)}% deterministic rule validation pass rate with ${(div * 100).toFixed(0)}% narrative diversity and ${quality.duplicates.exactDuplicateCount} exact duplicates.`,
          `- Recorded ${meanGround !== null ? `${meanGround.toFixed(2)} / 5.00 average Gemini Judge seed grounding` : 'verified seed lineage grounding'} without raw seed copy-pasting.`,
          `- Completed ${iterationsUsed} refinement loop(s) with 0 remaining flagged records — dataset is ready for human approval.`,
        ].join('\n')
      : [
          `- Generated ${quality.generatedRowCount} synthetic records for "${activeDomain.title}" across ${activeDomain.generatedColumns.length} synthesized columns.`,
          `- Recorded ${(rulePass * 100).toFixed(0)}% rule validation pass rate and ${(div * 100).toFixed(0)}% narrative diversity.`,
          `- Measured ${meanGround !== null ? `${meanGround.toFixed(2)} / 5.00 average Gemini Judge seed grounding` : 'partial seed grounding coverage'}.`,
          `- ${flaggedCount} record(s) remain flagged after ${iterationsUsed} refinement pass(es) and should be reviewed prior to approval.`,
        ].join('\n');

    const apiKey = process.env[GEMINI_API_KEY_ENV]?.trim();
    if (
      apiKey &&
      apiKey !== 'MY_GEMINI_API_KEY' &&
      budgetTracker.totalCalls + 1 <= budgetTracker.activeLimit
    ) {
      try {
        budgetTracker.consume('orchestration', 1);
        const ai = new GoogleGenAI({
          apiKey,
          httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
        });
        const modelName = runState.config.model || DEFAULT_GEMINI_MODEL;
        const supportsMinimal =
          modelName === 'gemini-helium' || modelName === 'gemini-3.5-flash-lite';
        const interaction = await ai.interactions.create({
          model: modelName,
          system_instruction: `You are the Supervisor Agent reviewing "${activeDomain.title}". Summarize the completed synthetic dataset batch in EXACTLY 3 or 4 concise plain-English bullet points (each line MUST start with "- "). Cover: (1) records synthesized and schema alignment, (2) validation pass rate and diversity, (3) Gemini Judge seed grounding score, and (4) refinement passes or review readiness. Do NOT write a paragraph and avoid internal code jargon.`,
          input: JSON.stringify({
            domainTitle: activeDomain.title,
            seedColumnCount: activeDomain.seedColumns.length,
            generatedColumnCount: activeDomain.generatedColumns.length,
            verdict: defaultVerdict,
            recordsGenerated: quality.generatedRowCount,
            validationPassRatePct: Number((rulePass * 100).toFixed(1)),
            meanGroundingOutOf5: meanGround,
            meanQualityOutOf5: quality.judge?.meanQualityScore ?? null,
            narrativeDiversityScore: div,
            exactDuplicates: quality.duplicates.exactDuplicateCount,
            refinementPassesUsed: iterationsUsed,
            flaggedRecordsRemaining: flaggedCount,
          }),
          generation_config: supportsMinimal
            ? { thinking_level: 'minimal' }
            : { thinking_level: 'low' },
          store: false,
        });
        const liveText = interaction.output_text?.trim();
        if (liveText && liveText.length > 20) {
          return { verdict: defaultVerdict, rationale: liveText };
        }
      } catch {
        // Fall back cleanly to metric-grounded bulleted summary
      }
    }

    return { verdict: defaultVerdict, rationale: fallbackRationale };
  }

  async function runWorkflow(): Promise<RunState> {
    runState.status = 'running';
    setProgress(
      'profiling',
      'Checking seed dataset & Gemini readiness',
      `Inspecting ${seedRows.length} seed rows`,
      0,
      seedRows.length,
      5
    );

    try {
      const feedbackHistory = await invokeTool<FeedbackEntry[]>(
        'supervisor',
        'read_user_feedback',
        {}
      );
      const latestReworkFeedback =
        runState.config.humanFeedback?.trim() ||
        [...feedbackHistory]
          .reverse()
          .find(
            (f) =>
              f.decision === 'rework' &&
              (!runState.config.reworkFromRunId || f.runId === runState.config.reworkFromRunId)
          )?.comment ||
        '';

      const targetedIdsFromFeedback =
        [...feedbackHistory]
          .reverse()
          .find(
            (f) =>
              f.decision === 'rework' &&
              f.runId === runState.config.reworkFromRunId &&
              f.targetRecordIds &&
              f.targetRecordIds.length > 0
          )?.targetRecordIds ?? [];

      await invokeTool('supervisor', 'write_todos', {
        stageNote: 'Profiling seed CSV schema and verifying workload',
      });

      const priorRun = runState.config.reworkFromRunId
        ? RUNS[runState.config.reworkFromRunId]
        : undefined;
      if (priorRun?.domain && headersMatchDomain(seedHeaders, priorRun.domain)) {
        activeDomain = priorRun.domain;
        runState.domain = activeDomain;
      }

      const profile = await invokeTool<NonNullable<RunState['profileSummary']>>(
        'supervisor',
        'task',
        {
          subagent: 'profiler',
          toolName: 'profile_seed',
          toolArgs: { multiplier: runState.config.multiplier },
        }
      );
      runState.subAgents.profiler.summaryText = `${profile.rowCount} seed rows · ${profile.columns.length} cols → +${activeDomain.generatedColumns.length} synthetic fields`;

      const reusableRecords =
        priorRun?.records &&
        priorRun.records.length > 0 &&
        priorRun.domain &&
        headersMatchDomain(seedHeaders, priorRun.domain)
          ? priorRun.records
          : runState.config.reworkFromRunId &&
            LAST_ARTIFACTS.records?.length &&
            priorRun?.domain &&
            headersMatchDomain(seedHeaders, priorRun.domain)
          ? LAST_ARTIFACTS.records
          : null;

      if (reusableRecords && reusableRecords.length > 0) {
        runState.records = reusableRecords.map((r) => ({ ...r }));
        runState.subAgents.generation_runner.status = 'completed';
        runState.subAgents.generation_runner.summaryText = `Loaded ${runState.records.length} existing records for rework`;
      } else {
        const genRes = await invokeTool<{
          generatedCount: number;
          failedCount: number;
        }>('supervisor', 'task', {
          subagent: 'generation_runner',
          toolName: 'run_augmentation',
          toolArgs: {
            numRecords: seedRows.length * runState.config.multiplier,
            shuffleSeed: runState.config.shuffleSeed,
            humanFeedback: latestReworkFeedback || undefined,
          },
        });
        runState.subAgents.generation_runner.summaryText = `${genRes.generatedCount} synthetic records generated`;
      }

      const valSummary = await invokeTool<ValidationSummary>('supervisor', 'task', {
        subagent: 'qa_evaluator',
        toolName: 'get_validation_report',
        toolArgs: {},
      });

      const judgeSummary = await invokeTool<JudgeSummary>('supervisor', 'task', {
        subagent: 'qa_evaluator',
        toolName: 'run_llm_judge',
        toolArgs: {},
      });

      let qualityReport = await invokeTool<AugmentationQualityReport>('supervisor', 'task', {
        subagent: 'qa_evaluator',
        toolName: 'augmentation_quality_report',
        toolArgs: {},
      });

      let flagged = await invokeTool<FlaggedRowInfo[]>('supervisor', 'task', {
        subagent: 'qa_evaluator',
        toolName: 'flag_low_quality_rows',
        toolArgs: {
          humanFeedback: latestReworkFeedback || undefined,
          targetedIds: targetedIdsFromFeedback,
        },
      });

      if (
        Boolean(runState.config.reworkFromRunId || runState.config.humanFeedback?.trim()) &&
        flagged.length === 0 &&
        runState.records.length > 0
      ) {
        const candidates = [...runState.records]
          .sort(
            (a, b) =>
              (a.judge_grounding_score ?? 5) +
              (a.judge_quality_score ?? 5) -
              ((b.judge_grounding_score ?? 5) + (b.judge_quality_score ?? 5))
          )
          .slice(0, Math.min(3, runState.records.length));

        flagged = candidates.map((rec) => ({
          augmented_id: rec.augmented_id,
          seed_record_id: rec.seed_record_id,
          reasons: ['Selected for rework refinement'],
          critique: latestReworkFeedback,
          validation_status: rec.validation_status,
          grounding_score: rec.judge_grounding_score ?? null,
        }));
        runState.flaggedRows = flagged;
      }

      runState.subAgents.qa_evaluator.summaryText = `${(valSummary.rulePassRate * 100).toFixed(
        0
      )}% pass · ${judgeSummary.meanGroundingScore ?? '—'}/5 grounding`;

      // Agentic Refinement Loop (Code-enforced maximum of 2 iterations)
      const hasHumanRework = Boolean(
        runState.config.reworkFromRunId || runState.config.humanFeedback?.trim()
      );

      let iteration = 0;
      while (iteration < MAX_REFINEMENT_ITERATIONS) {
        const rulePassBefore = qualityReport.validation.rulePassRate;
        const meanGroundingBefore = qualityReport.judge?.meanGroundingScore ?? null;

        const triggerReasons: string[] = [];
        if (rulePassBefore < 1.0) {
          triggerReasons.push('Validation check below 100%');
        }
        if (meanGroundingBefore !== null && meanGroundingBefore < 4.2) {
          triggerReasons.push(`Average grounding (${meanGroundingBefore}) below 4.2`);
        }
        if (iteration === 0 && hasHumanRework) {
          triggerReasons.push('Applying reviewer rework guidance');
        }

        if (triggerReasons.length === 0 || flagged.length === 0) {
          break;
        }

        const neededCalls = flagged.length * 2;
        if (budgetTracker.totalCalls + neededCalls > budgetTracker.activeLimit) {
          break;
        }

        iteration += 1;
        const flaggedIds = flagged.map((f) => f.augmented_id);

        const refineRes = await invokeTool<{
          regeneratedCount: number;
          failedCount: number;
          iteration: number;
        }>('supervisor', 'task', {
          subagent: 'generation_runner',
          toolName: 'refine_flagged_rows',
          toolArgs: {
            flaggedRows: flagged,
            humanFeedback: latestReworkFeedback || undefined,
          },
        });

        await invokeTool<ValidationSummary>('supervisor', 'task', {
          subagent: 'qa_evaluator',
          toolName: 'get_validation_report',
          toolArgs: {},
        });

        await invokeTool<JudgeSummary>('supervisor', 'task', {
          subagent: 'qa_evaluator',
          toolName: 'run_llm_judge',
          toolArgs: { onlyIds: flaggedIds },
        });

        qualityReport = await invokeTool<AugmentationQualityReport>('supervisor', 'task', {
          subagent: 'qa_evaluator',
          toolName: 'augmentation_quality_report',
          toolArgs: {},
        });

        flagged = await invokeTool<FlaggedRowInfo[]>('supervisor', 'task', {
          subagent: 'qa_evaluator',
          toolName: 'flag_low_quality_rows',
          toolArgs: {},
        });

        runState.refinementHistory.push({
          iteration,
          flaggedCount: flaggedIds.length,
          regeneratedCount: refineRes.regeneratedCount,
          failedRegenerations: refineRes.failedCount,
          rulePassRateBefore: rulePassBefore,
          rulePassRateAfter: qualityReport.validation.rulePassRate,
          meanGroundingBefore,
          meanGroundingAfter: qualityReport.judge?.meanGroundingScore ?? null,
          flaggedIds,
          triggerReasons,
        });

        runState.subAgents.generation_runner.summaryText = `${runState.records.length} records (${refineRes.regeneratedCount} refined)`;
        runState.subAgents.qa_evaluator.summaryText = `${(
          qualityReport.validation.rulePassRate * 100
        ).toFixed(0)}% pass · ${qualityReport.judge?.meanGroundingScore ?? '—'}/5 grounding`;
        emitUpdate();
      }

      const { verdict, rationale } = await synthesizeSupervisorVerdict(
        qualityReport,
        flagged.length,
        runState.refinementIterationsCompleted
      );

      await invokeTool('supervisor', 'save_run_report', { verdict, rationale });
      return runState;
    } catch (err) {
      if (err instanceof BudgetRefusalError) {
        runState.status = 'refused_budget';
        runState.recoverableBudgetError = err.recoverable;
        runState.errorMessage = err.message;
        runState.verdict = 'Workload Limit Exceeded';
        runState.verdictRationale = err.message;
      } else {
        runState.status = 'failed';
        runState.errorMessage = err instanceof Error ? err.message : String(err);
        runState.verdict = 'Run Stopped';
        runState.verdictRationale = runState.errorMessage;
      }
      runState.completedAt = new Date().toISOString();
      setProgress(
        'failed',
        runState.verdict ?? 'Run Failed',
        runState.errorMessage ?? 'An unexpected error occurred.',
        0,
        runState.targetRecordCount,
        100
      );
      persistRunArtifacts(runState, rootDir);
      emitUpdate();
      return runState;
    }
  }

  return {
    supervisor: {
      name: 'supervisor',
      tools: supervisorTools,
      subagents,
    },
    invokeTool,
    runWorkflow,
  };
}

export function createInitialRunState(
  runId: string,
  config: RunConfig,
  seedRowCount: number
): RunState {
  const now = new Date().toISOString();
  const targetCount = seedRowCount * config.multiplier;

  const initial: RunState = {
    runId,
    createdAt: now,
    updatedAt: now,
    status: 'queued',
    config,
    seedRowCount,
    targetRecordCount: targetCount,
    refinementIterationsCompleted: 0,
    maxRefinementIterations: MAX_REFINEMENT_ITERATIONS,
    progress: {
      stage: 'profiling',
      headline: 'Preparing synthetic data augmentation run',
      detail: `Initializing ${targetCount} target records with ${config.model}`,
      completedUnits: 0,
      totalUnits: targetCount,
      percent: 2,
    },
    subAgents: {
      profiler: {
        agentId: 'profiler',
        title: 'Seed Profiler',
        role: 'Profiles CSV schema & infers augmentation fields',
        status: 'idle',
        callsExecuted: 0,
        llmCallsExecuted: 0,
        durationMs: 0,
        summaryText: 'Waiting to start',
      },
      generation_runner: {
        agentId: 'generation_runner',
        title: 'Record Generator',
        role: 'Synthesizes domain-matched augmented records',
        status: 'idle',
        callsExecuted: 0,
        llmCallsExecuted: 0,
        durationMs: 0,
        summaryText: 'Waiting to start',
      },
      qa_evaluator: {
        agentId: 'qa_evaluator',
        title: 'QA & Grounding Reviewer',
        role: 'Validates schema, diversity & seed grounding',
        status: 'idle',
        callsExecuted: 0,
        llmCallsExecuted: 0,
        durationMs: 0,
        summaryText: 'Waiting to start',
      },
    },
    budget: {
      defaultBudget: DEFAULT_BUDGET,
      hardCap: HARD_CAP,
      allowBudgetOverride: config.allowBudgetOverride,
      estimatedTotalCalls: targetCount * 2,
      generationCalls: 0,
      retryCalls: 0,
      orchestrationCalls: 0,
      judgingCalls: 0,
      totalCalls: 0,
    },
    records: [],
    failedGenerationCount: 0,
    generationErrors: [],
    qualityReport: null,
    flaggedRows: [],
    refinementHistory: [],
    dotGraph: '',
  };
  initial.dotGraph = buildRunDotGraph(initial);
  return initial;
}

export async function executeAugmentationRun(
  config: RunConfig,
  seedRows: SeedRecord[],
  customClient?: LLMClient,
  rootDir = process.cwd()
): Promise<RunState> {
  const defaultDomain = get_domain('clinical_ae_augmentation');
  const slicedSeeds =
    config.seedRowLimit > 0 && config.seedRowLimit < seedRows.length
      ? seedRows.slice(0, config.seedRowLimit)
      : seedRows;

  const runId = `run-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
  const budgetTracker = new BudgetTracker(config.allowBudgetOverride);
  const runState = createInitialRunState(runId, config, slicedSeeds.length);
  setLatestRun(runState);

  const client =
    customClient ??
    new LLMClient({
      model: config.model || DEFAULT_GEMINI_MODEL,
      budgetTracker,
    });

  const agentSystem = create_deep_agent({
    runState,
    domain: defaultDomain,
    seedRows: slicedSeeds,
    llmClient: client,
    budgetTracker,
    rootDir,
  });

  return await agentSystem.runWorkflow();
}
