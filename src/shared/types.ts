export type ValidationStatus = 'pass' | 'warn' | 'fail';

export type GeminiModelId =
  | 'gemini-2.5-flash'
  | 'gemini-2.5-flash-lite'
  | 'gemini-helium'
  | 'gemini-3.5-flash-lite'
  | string;

export interface GeminiModelOption {
  id: GeminiModelId;
  label: string;
  description: string;
}

export interface ColumnSpec {
  readonly name: string;
  readonly dtype: 'categorical' | 'text';
  readonly description: string;
  readonly allowedValues?: readonly string[];
  readonly minLength?: number;
  readonly maxLength?: number;
  readonly mustMentionColumn?: string;
}

export interface VariationDimension {
  readonly name: string;
  readonly description: string;
  readonly values: readonly string[];
}

export interface DomainConfig {
  readonly name: string;
  readonly title: string;
  readonly description: string;
  readonly seedColumns: readonly string[];
  readonly generatedColumns: readonly ColumnSpec[];
  readonly variationDimensions: readonly VariationDimension[];
}

export type SeedRecord = Record<string, string>;

export interface GeneratedClinicalFields {
  ae_severity: 'mild' | 'moderate' | 'severe' | string;
  ae_narrative: string;
  ae_outcome: 'recovered' | 'recovering' | 'ongoing' | string;
  ae_action_taken:
    | 'none'
    | 'dose reduced'
    | 'drug interrupted'
    | 'drug withdrawn'
    | 'concomitant medication given'
    | string;
}

export interface AugmentedRecordBase {
  augmented_id: string;
  seed_record_id: string;
  generation_variant: string;
  generated_fields: string;
  generated_by_model: string;
  generation_timestamp: string;
  source_columns: string;
  validation_status: ValidationStatus;
  validation_message: string;
  judge_grounding_score?: number | null;
  judge_quality_score?: number | null;
  judge_rationale?: string;
  refinement_iteration?: number;
}

export type AugmentedRecord = AugmentedRecordBase & Record<string, unknown>;

export interface FieldValidationResult {
  column: string;
  status: ValidationStatus;
  messages: string[];
}

export interface RowValidationResult {
  rowIndex: number;
  recordId: string;
  seedRecordId: string;
  status: ValidationStatus;
  message: string;
  fieldResults: Record<string, FieldValidationResult>;
}

export interface ValidationSummary {
  totalRows: number;
  passCount: number;
  warnCount: number;
  failCount: number;
  rulePassRate: number;
  strictPassRate: number;
  failureReasons: Record<string, number>;
  warningReasons: Record<string, number>;
  fieldBreakdown: Record<string, { pass: number; warn: number; fail: number }>;
  rowResults: RowValidationResult[];
}

export interface DuplicateStats {
  totalRows: number;
  sampledRows: number;
  exactDuplicateCount: number;
  nearDuplicatePairs: number;
  nearDuplicateRowCount: number;
  nearDuplicateThreshold: number;
  maxSimilarity: number;
  DuplicateRowIds: string[];
}

export interface DiversityResult {
  sampledRows: number;
  meanPairwiseJaccardDistance: number;
  minPairwiseDistance: number;
  maxPairwiseDistance: number;
  uniqueTrigramCount: number;
}

export interface DistributionComparison {
  seedDistributions: Record<string, Record<string, number>>;
  outputDistributions: Record<string, Record<string, number>>;
  generatedDistributions: Record<string, Record<string, number>>;
  maxDriftPct: number;
}

export interface VariationCoverage {
  dimensionCoverage: Record<string, Record<string, number>>;
  uniqueVariantsObserved: number;
  totalPossibleVariants: number;
  variantCoverageRatio: number;
}

export interface JudgeRecordResult {
  augmented_id: string;
  grounding_score: number;
  quality_score: number;
  critique: string;
}

export interface JudgeSummary {
  evaluatedCount: number;
  failedJudgeCalls: number;
  meanGroundingScore: number | null;
  meanQualityScore: number | null;
  lowGroundingCount: number;
  scoresByRecordId: Record<string, JudgeRecordResult>;
}

export interface AugmentationQualityReport {
  seedRowCount: number;
  generatedRowCount: number;
  effectiveMultiplier: number;
  validation: ValidationSummary;
  duplicates: DuplicateStats;
  diversity: DiversityResult;
  distributions: DistributionComparison;
  variationCoverage: VariationCoverage;
  judge: JudgeSummary | null;
}

export interface BudgetMetrics {
  defaultBudget: number;
  hardCap: number;
  allowBudgetOverride: boolean;
  estimatedTotalCalls: number;
  generationCalls: number;
  retryCalls: number;
  orchestrationCalls: number;
  judgingCalls: number;
  totalCalls: number;
}

export interface FlaggedRowInfo {
  augmented_id: string;
  seed_record_id: string;
  reasons: string[];
  critique: string;
  validation_status: ValidationStatus;
  grounding_score: number | null;
}

export type ExecutionStage =
  | 'profiling'
  | 'generating'
  | 'evaluating'
  | 'refining'
  | 'completed'
  | 'failed';

export interface ExecutionProgress {
  stage: ExecutionStage;
  headline: string;
  detail: string;
  completedUnits: number;
  totalUnits: number;
  percent: number;
}

export interface SubAgentCardState {
  agentId: 'profiler' | 'generation_runner' | 'qa_evaluator';
  title: string;
  role: string;
  status: 'idle' | 'running' | 'completed' | 'failed';
  callsExecuted: number;
  llmCallsExecuted: number;
  durationMs: number;
  summaryText: string;
}

export interface RefinementIterationRecord {
  iteration: number;
  flaggedCount: number;
  regeneratedCount: number;
  failedRegenerations: number;
  rulePassRateBefore: number;
  rulePassRateAfter: number;
  meanGroundingBefore: number | null;
  meanGroundingAfter: number | null;
  flaggedIds: string[];
  triggerReasons: string[];
}

export type RunStatus =
  | 'queued'
  | 'running'
  | 'awaiting_human_review'
  | 'accepted'
  | 'rework_requested'
  | 'refused_budget'
  | 'failed';

export interface RunConfig {
  model: GeminiModelId | string;
  multiplier: number;
  seedRowLimit: number;
  shuffleSeed: boolean;
  allowBudgetOverride: boolean;
  reworkFromRunId?: string;
  humanFeedback?: string;
}

export interface RunState {
  runId: string;
  createdAt: string;
  updatedAt: string;
  completedAt?: string;
  status: RunStatus;
  domain?: DomainConfig;
  verdict?: string;
  verdictRationale?: string;
  errorMessage?: string;
  recoverableBudgetError?: boolean;
  config: RunConfig;
  seedRowCount: number;
  targetRecordCount: number;
  refinementIterationsCompleted: number;
  maxRefinementIterations: number;
  progress: ExecutionProgress;
  subAgents: Record<'profiler' | 'generation_runner' | 'qa_evaluator', SubAgentCardState>;
  budget: BudgetMetrics;
  profileSummary?: {
    rowCount: number;
    columns: string[];
    generatedColumns?: string[];
    inferredDomainName?: string;
    variationSpaceSize: number;
    estimatedGenerationCalls: number;
    estimatedJudgeCalls: number;
    estimatedMaxRefinementCalls: number;
    estimatedTotalCalls: number;
    withinDefaultBudget: boolean;
    withinHardCap: boolean;
  };
  records: AugmentedRecord[];
  failedGenerationCount: number;
  generationErrors: string[];
  qualityReport: AugmentationQualityReport | null;
  flaggedRows: FlaggedRowInfo[];
  refinementHistory: RefinementIterationRecord[];
  dotGraph: string;
  generatedCsvPath?: string;
  approvedCsvPath?: string;
}

export interface FeedbackEntry {
  id: string;
  timestamp: string;
  runId: string;
  decision: 'accept' | 'rework';
  comment: string;
  targetRecordIds?: string[];
}
