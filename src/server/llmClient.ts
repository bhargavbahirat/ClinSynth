import { GoogleGenAI } from '@google/genai';
import {
  AugmentedRecord,
  BudgetMetrics,
  DomainConfig,
  FlaggedRowInfo,
  GeminiModelOption,
  GeneratedClinicalFields,
  JudgeRecordResult,
  JudgeSummary,
  SeedRecord,
} from '../shared/types.ts';
import {
  CLINICAL_AE_AUGMENTATION,
  isClinicalAeSchema,
  sanitizeInferredDomain,
} from './domains.ts';
import {
  createSeededRng,
  detectSeedIdColumn,
  extractSeedHeaders,
  resolveSeedRecordId,
} from './seedGenerator.ts';
import { validate_dataframe } from './validation.ts';

export const DEFAULT_GEMINI_MODEL = 'gemini-helium';
export const GEMINI_API_KEY_ENV = 'GEMINI_API_KEY';

export const AVAILABLE_GEMINI_MODELS: readonly GeminiModelOption[] = Object.freeze([
  {
    id: 'gemini-helium',
    label: 'Gemini 4 Flash (gemini-helium)',
    description: 'Recommended balance of domain grounding, structured JSON reliability, and speed.',
  },
  {
    id: 'gemini-3.5-flash-lite',
    label: 'Gemini 3.5 Flash Lite (gemini-3.5-flash-lite)',
    description: 'High-throughput, ultra-low-latency generation for larger record batches.',
  },
]);

export const DEFAULT_BUDGET = 400;
export const HARD_CAP = 600;
export const MAX_REFINEMENT_ITERATIONS = 2;

export class BudgetRefusalError extends Error {
  public readonly recoverable: boolean;
  public readonly requestedCalls: number;
  public readonly limit: number;

  constructor(message: string, recoverable: boolean, requestedCalls: number, limit: number) {
    super(message);
    this.name = recoverable ? 'DefaultBudgetExceededError' : 'HardCapExceededError';
    this.recoverable = recoverable;
    this.requestedCalls = requestedCalls;
    this.limit = limit;
  }
}

export class BudgetTracker {
  public readonly defaultBudget: number;
  public readonly hardCap: number;
  public readonly allowBudgetOverride: boolean;
  public estimatedTotalCalls = 0;
  public generationCalls = 0;
  public retryCalls = 0;
  public orchestrationCalls = 0;
  public judgingCalls = 0;

  constructor(
    allowBudgetOverride = false,
    defaultBudget = DEFAULT_BUDGET,
    hardCap = HARD_CAP
  ) {
    this.allowBudgetOverride = allowBudgetOverride;
    this.defaultBudget = defaultBudget;
    this.hardCap = hardCap;
  }

  get activeLimit(): number {
    return this.allowBudgetOverride ? this.hardCap : this.defaultBudget;
  }

  get totalCalls(): number {
    return (
      this.generationCalls +
      this.retryCalls +
      this.orchestrationCalls +
      this.judgingCalls
    );
  }

  checkPlannedCalls(additionalEstimatedCalls: number): void {
    const projected = this.totalCalls + additionalEstimatedCalls;
    this.estimatedTotalCalls = Math.max(this.estimatedTotalCalls, projected);

    if (projected > this.hardCap) {
      throw new BudgetRefusalError(
        `Requested workload (${projected} estimated Gemini calls) exceeds the maximum limit of ${this.hardCap} calls. Reduce the multiplier or number of seed rows.`,
        false,
        projected,
        this.hardCap
      );
    }

    if (projected > this.defaultBudget && !this.allowBudgetOverride) {
      throw new BudgetRefusalError(
        `Requested workload (${projected} estimated Gemini calls) exceeds the standard ${this.defaultBudget}-call budget. Enable the extended budget option (up to ${this.hardCap}) or reduce the multiplier.`,
        true,
        projected,
        this.defaultBudget
      );
    }
  }

  consume(category: 'generation' | 'retry' | 'orchestration' | 'judging', count = 1): void {
    const nextTotal = this.totalCalls + count;
    if (nextTotal > this.hardCap) {
      throw new BudgetRefusalError(
        `Hard call limit reached (${nextTotal}/${this.hardCap} calls).`,
        false,
        nextTotal,
        this.hardCap
      );
    }
    if (nextTotal > this.defaultBudget && !this.allowBudgetOverride) {
      throw new BudgetRefusalError(
        `Standard budget limit reached (${nextTotal}/${this.defaultBudget} calls).`,
        true,
        nextTotal,
        this.defaultBudget
      );
    }

    if (category === 'generation') this.generationCalls += count;
    else if (category === 'retry') this.retryCalls += count;
    else if (category === 'orchestration') this.orchestrationCalls += count;
    else if (category === 'judging') this.judgingCalls += count;
  }

  snapshot(): BudgetMetrics {
    return {
      defaultBudget: this.defaultBudget,
      hardCap: this.hardCap,
      allowBudgetOverride: this.allowBudgetOverride,
      estimatedTotalCalls: this.estimatedTotalCalls,
      generationCalls: this.generationCalls,
      retryCalls: this.retryCalls,
      orchestrationCalls: this.orchestrationCalls,
      judgingCalls: this.judgingCalls,
      totalCalls: this.totalCalls,
    };
  }
}

function extractJsonObject(rawText: string, emptyErrorMsg: string): Record<string, unknown> {
  if (!rawText || !rawText.trim()) {
    throw new Error(emptyErrorMsg);
  }

  let candidate = rawText.trim();
  const fenceMatch = candidate.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fenceMatch && fenceMatch[1]) {
    candidate = fenceMatch[1].trim();
  } else {
    const firstBrace = candidate.indexOf('{');
    const lastBrace = candidate.lastIndexOf('}');
    if (firstBrace !== -1 && lastBrace > firstBrace) {
      candidate = candidate.slice(firstBrace, lastBrace + 1);
    }
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(candidate);
  } catch (err) {
    throw new Error(
      `Malformed JSON in structured output: ${err instanceof Error ? err.message : String(err)}`
    );
  }

  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('Structured output must be a JSON object');
  }

  return parsed as Record<string, unknown>;
}

export function parseStructuredGeneratedOutput(
  rawText: string,
  domain: DomainConfig
): Record<string, string> {
  const obj = extractJsonObject(rawText, 'Empty response received from Gemini');
  const result: Record<string, string> = {};

  for (const spec of domain.generatedColumns) {
    const key = spec.name;
    if (!(key in obj) || obj[key] === null || obj[key] === undefined) {
      throw new Error(`Missing required field "${key}" in structured output`);
    }
    if (typeof obj[key] !== 'string') {
      throw new Error(`Field "${key}" must be a string, received ${typeof obj[key]}`);
    }
    const trimmed = String(obj[key]).trim();
    if (trimmed.length === 0) {
      throw new Error(`Field "${key}" cannot be empty`);
    }

    if (spec.dtype === 'categorical') {
      const lowered = trimmed.toLowerCase();
      if (spec.allowedValues && spec.allowedValues.length > 0) {
        const canonical = spec.allowedValues.find((a) => a.toLowerCase() === lowered);
        result[key] = canonical ?? lowered;
      } else {
        result[key] = lowered;
      }
    } else {
      result[key] = trimmed;
    }
  }

  return result;
}

export function parseStructuredClinicalOutput(rawText: string): GeneratedClinicalFields {
  const parsed = parseStructuredGeneratedOutput(rawText, CLINICAL_AE_AUGMENTATION);
  return {
    ae_severity: parsed.ae_severity,
    ae_narrative: parsed.ae_narrative,
    ae_outcome: parsed.ae_outcome,
    ae_action_taken: parsed.ae_action_taken,
  };
}

export function parseStructuredJudgeOutput(rawText: string): {
  grounding_score: number;
  quality_score: number;
  critique: string;
} {
  const parsed = extractJsonObject(rawText, 'Empty judge response received from Gemini');
  const g = Number(parsed.grounding_score);
  const q = Number(parsed.quality_score);
  if (!Number.isInteger(g) || g < 1 || g > 5) {
    throw new Error(
      `Invalid judge grounding_score "${String(parsed.grounding_score)}": must be integer 1..5`
    );
  }
  if (!Number.isInteger(q) || q < 1 || q > 5) {
    throw new Error(
      `Invalid judge quality_score "${String(parsed.quality_score)}": must be integer 1..5`
    );
  }
  const critique =
    typeof parsed.critique === 'string' && parsed.critique.trim().length > 0
      ? parsed.critique.trim()
      : 'Evaluated against seed record grounding and domain schema constraints.';

  return { grounding_score: g, quality_score: q, critique };
}

export interface GeminiClientOptions {
  model?: string;
  apiKeyOverride?: string;
  timeoutMs?: number;
  maxRetries?: number;
  baseBackoffMs?: number;
  concurrency?: number;
  budgetTracker?: BudgetTracker;
}

export interface GenerationBatchResult {
  records: AugmentedRecord[];
  failedCount: number;
  errors: string[];
  callsUsed: number;
  retriesUsed: number;
}

export function buildDynamicJsonSchema(domain: DomainConfig): Record<string, unknown> {
  const properties: Record<string, Record<string, unknown>> = {};
  const required: string[] = [];

  for (const spec of domain.generatedColumns) {
    required.push(spec.name);
    if (spec.dtype === 'categorical' && spec.allowedValues && spec.allowedValues.length > 0) {
      properties[spec.name] = {
        type: 'string',
        enum: [...spec.allowedValues],
        description: `${spec.description}. Must be one of: ${spec.allowedValues.join(', ')}`,
      };
    } else {
      const minLen = spec.minLength ?? 120;
      const maxLen = spec.maxLength ?? 850;
      properties[spec.name] = {
        type: 'string',
        description: `${spec.description} (Target length: ${Math.max(minLen + 30, 150)} to ${Math.min(maxLen - 100, 750)} characters).`,
      };
    }
  }

  return {
    type: 'object',
    properties,
    required,
  };
}

const DOMAIN_INFERENCE_SCHEMA: Record<string, unknown> = {
  type: 'object',
  properties: {
    name: {
      type: 'string',
      description: 'Concise snake_case domain identifier, e.g. ecommerce_order_augmentation',
    },
    title: {
      type: 'string',
      description: 'Clear human-readable domain title (4-8 words) describing the dataset augmentation',
    },
    description: {
      type: 'string',
      description: '1-sentence summary of what synthetic fields and scenarios are synthesized from the seed CSV',
    },
    variationDimensions: {
      type: 'array',
      description: 'Exactly 3 domain-appropriate variation dimensions to diversify augmented variants',
      items: {
        type: 'object',
        properties: {
          name: {
            type: 'string',
            description: 'snake_case dimension name that does NOT match any seed column name',
          },
          description: {
            type: 'string',
            description: 'What scenario axis this dimension controls',
          },
          values: {
            type: 'array',
            items: { type: 'string' },
            description: '3 distinct scenario values for this variation dimension',
          },
        },
        required: ['name', 'description', 'values'],
      },
    },
    generatedColumns: {
      type: 'array',
      description:
        'Exactly 4 NEW synthetic columns to generate (3 categorical columns + 1 rich text narrative column) whose names do NOT collide with seed columns',
      items: {
        type: 'object',
        properties: {
          name: {
            type: 'string',
            description: 'snake_case column name that does NOT exist in the uploaded seed CSV',
          },
          dtype: {
            type: 'string',
            enum: ['categorical', 'text'],
            description: 'Use "categorical" for 3 structured classification fields and "text" for 1 detailed narrative/synthesis field',
          },
          description: {
            type: 'string',
            description: 'Clear domain meaning and grounding constraint for this synthetic field',
          },
          allowedValues: {
            type: 'array',
            items: { type: 'string' },
            description: 'For categorical columns only: 3 to 5 concise lowercase category labels',
          },
        },
        required: ['name', 'dtype', 'description'],
      },
    },
  },
  required: ['name', 'title', 'description', 'variationDimensions', 'generatedColumns'],
};

const JUDGE_JSON_SCHEMA = {
  type: 'object',
  properties: {
    grounding_score: {
      type: 'integer',
      description:
        'Integer 1 to 5 rating factual grounding in the seed record attributes (1=contradicts or ignores seed context, 5=accurately grounded in seed attributes and scenario variation).',
    },
    quality_score: {
      type: 'integer',
      description:
        'Integer 1 to 5 rating internal coherence, realism, and usefulness across all generated fields.',
    },
    critique: {
      type: 'string',
      description: 'Concise actionable QA critique (1-2 sentences).',
    },
  },
  required: ['grounding_score', 'quality_score', 'critique'],
};

function sampleVariations(
  domain: DomainConfig,
  numRecords: number,
  rng: () => number
): Array<Record<string, string>> {
  const dims = domain.variationDimensions;
  const allCombos: Array<Record<string, string>> = [{}];

  for (const dim of dims) {
    const next: Array<Record<string, string>> = [];
    for (const prefix of allCombos) {
      for (const val of dim.values) {
        next.push({ ...prefix, [dim.name]: val });
      }
    }
    allCombos.splice(0, allCombos.length, ...next);
  }

  const shuffledCombos = [...allCombos];
  for (let i = shuffledCombos.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [shuffledCombos[i], shuffledCombos[j]] = [shuffledCombos[j], shuffledCombos[i]];
  }

  const sampled: Array<Record<string, string>> = [];
  for (let i = 0; i < numRecords; i++) {
    sampled.push(shuffledCombos[i % shuffledCombos.length]);
  }
  return sampled;
}

function buildDynamicRecordPrompt(
  domain: DomainConfig,
  seed: SeedRecord,
  seedRecordId: string,
  variations: Record<string, string>,
  critique?: string,
  humanFeedback?: string,
  variantIndex = 0
): string {
  const isClinical = domain.name === 'clinical_ae_augmentation';
  const lines: string[] = [
    `Synthesize a realistic, domain-authentic augmented record for "${domain.title}" grounded strictly in this seed row:`,
    `- seed_record_id: ${seedRecordId}`,
  ];

  for (const col of domain.seedColumns) {
    if (col === 'record_id' && seedRecordId === seed[col]) continue;
    lines.push(`- ${col}: ${String(seed[col] ?? '')}`);
  }

  lines.push('', `Required Variation Profile (Variant #${variantIndex + 1}):`);
  for (const dim of domain.variationDimensions) {
    lines.push(`- ${dim.name}: ${variations[dim.name] ?? dim.values[0]}`);
  }

  lines.push('', 'Strict Field Constraints:');
  domain.generatedColumns.forEach((spec, idx) => {
    if (spec.dtype === 'categorical' && spec.allowedValues) {
      const allowedStr = spec.allowedValues.map((v) => `"${v}"`).join(', ');
      let extraNote = '';
      if (isClinical && spec.name === 'ae_action_taken') {
        extraNote =
          ' (coherent with ae_severity: severe events require study-drug action rather than "none"; mild events should not cause "drug withdrawn")';
      }
      lines.push(
        `${idx + 1}. ${spec.name} (${spec.description}) MUST be one of: ${allowedStr}${extraNote}.`
      );
    } else {
      const targetMin = Math.max((spec.minLength ?? 100) + 50, 160);
      const targetMax = Math.min((spec.maxLength ?? 1000) - 250, 700);
      const mentionClause =
        spec.mustMentionColumn && seed[spec.mustMentionColumn]
          ? `, MUST explicitly include the exact phrase "${seed[spec.mustMentionColumn]}"`
          : '';
      const labClause = isClinical
        ? ', and MUST NOT invent unsupported quantitative laboratory values or blood pressure numbers'
        : '';
      lines.push(
        `${idx + 1}. ${spec.name} (${spec.description}) MUST be ${targetMin} to ${targetMax} characters long${mentionClause}, reflect the variation profile naturally, synthesize rich new domain insight rather than copy-pasting raw seed cells${labClause}.`
      );
    }
  });

  if (critique) {
    lines.push('', `QA Refinement Critique to fix from prior attempt: ${critique}`);
  }
  if (humanFeedback) {
    lines.push('', `Human Reviewer Guidance: ${humanFeedback}`);
  }

  const fieldNames = domain.generatedColumns.map((c) => c.name).join(', ');
  lines.push('', `Return ONLY a valid JSON object containing: ${fieldNames}.`);
  return lines.join('\n');
}

async function sleep(ms: number): Promise<void> {
  if (ms <= 0) return;
  await new Promise((resolve) => setTimeout(resolve, ms));
}

async function withTimeout<T>(promise: Promise<T>, timeoutMs: number, label: string): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeoutPromise = new Promise<never>((_, reject) => {
    timer = setTimeout(() => {
      reject(new Error(`Request timed out after ${timeoutMs}ms (${label})`));
    }, timeoutMs);
  });
  try {
    return await Promise.race([promise, timeoutPromise]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

/**
 * Pure Google Gemini LLMClient powered by @google/genai Interactions API (`ai.interactions.create`).
 */
export class LLMClient {
  public readonly modelName: string;
  private readonly apiKeyOverride?: string;
  private readonly timeoutMs: number;
  private readonly maxRetries: number;
  private readonly baseBackoffMs: number;
  private readonly concurrency: number;
  private readonly budget?: BudgetTracker;
  private geminiClient: GoogleGenAI | null = null;

  constructor(options: GeminiClientOptions = {}) {
    this.modelName =
      options.model?.trim() || process.env.GEMINI_MODEL?.trim() || DEFAULT_GEMINI_MODEL;
    this.apiKeyOverride = options.apiKeyOverride;
    this.timeoutMs = options.timeoutMs ?? 30000;
    this.maxRetries = options.maxRetries ?? 2;
    this.baseBackoffMs = options.baseBackoffMs ?? 400;
    this.concurrency = options.concurrency ?? 6;
    this.budget = options.budgetTracker;
  }

  private resolveApiKey(): string {
    if (this.apiKeyOverride !== undefined) {
      return this.apiKeyOverride;
    }
    return process.env[GEMINI_API_KEY_ENV] ?? '';
  }

  ensure_ready(): void {
    if (!this.modelName || this.modelName.trim().length === 0) {
      throw new Error('Gemini model identifier cannot be empty.');
    }
    const key = this.resolveApiKey().trim();
    if (!key || key === 'MY_GEMINI_API_KEY') {
      throw new Error(
        'GEMINI_API_KEY is not configured. Add your Gemini API key in Settings > Secrets (or in .env if running locally).'
      );
    }
  }

  private getGemini(): GoogleGenAI {
    if (!this.geminiClient) {
      this.ensure_ready();
      this.geminiClient = new GoogleGenAI({
        apiKey: this.resolveApiKey(),
        httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
      });
    }
    return this.geminiClient;
  }

  private async invokeStructuredRaw(
    systemInstruction: string,
    prompt: string,
    schema: Record<string, unknown>
  ): Promise<string> {
    const ai = this.getGemini();
    const supportsMinimal =
      this.modelName === 'gemini-helium' || this.modelName === 'gemini-3.5-flash-lite';

    const interaction = await withTimeout(
      ai.interactions.create({
        model: this.modelName,
        input: prompt,
        system_instruction: systemInstruction,
        store: false,
        generation_config: supportsMinimal
          ? { thinking_level: 'minimal' }
          : { thinking_level: 'low' },
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema,
        },
      }),
      this.timeoutMs,
      `Gemini ${this.modelName}`
    );

    const text = interaction.output_text ?? '';
    if (!text.trim()) {
      throw new Error('Gemini returned an empty response');
    }
    return text;
  }

  private async callWithBoundedRetries<T>(
    category: 'generation' | 'judging' | 'orchestration',
    fn: () => Promise<T>
  ): Promise<{ value: T; retries: number }> {
    let lastError: Error | null = null;
    for (let attempt = 0; attempt <= this.maxRetries; attempt++) {
      try {
        this.budget?.consume(attempt === 0 ? category : 'retry', 1);
        const value = await fn();
        return { value, retries: attempt };
      } catch (err) {
        if (err instanceof BudgetRefusalError) {
          throw err;
        }
        lastError = err instanceof Error ? err : new Error(String(err));
        if (attempt < this.maxRetries) {
          const delay = this.baseBackoffMs * Math.pow(2, attempt);
          await sleep(delay);
        }
      }
    }
    throw lastError ?? new Error('Gemini API request failed after retries');
  }

  /**
   * Dynamically profiles an arbitrary CSV schema and uses Gemini to design
   * domain-tailored variation dimensions and synthetic augmentation columns.
   */
  async infer_domain_config(
    seedHeaders: readonly string[],
    sampleRows: readonly SeedRecord[]
  ): Promise<DomainConfig> {
    if (isClinicalAeSchema(seedHeaders)) {
      return CLINICAL_AE_AUGMENTATION;
    }

    this.ensure_ready();

    if (this.budget && this.budget.totalCalls + 1 > this.budget.activeLimit) {
      return sanitizeInferredDomain(null, seedHeaders);
    }

    const systemInstruction =
      'You are a principal synthetic data architect. Analyze the uploaded CSV columns and sample rows, infer the business or scientific domain, and design 3 realistic scenario variation dimensions plus 4 NEW complementary synthetic columns (3 categorical columns with 3-5 lowercase allowedValues + 1 rich text narrative column) for data augmentation. Never reuse any existing seed column name.';

    const prompt = [
      `Uploaded Seed CSV Columns (${seedHeaders.length}): ${seedHeaders.join(', ')}`,
      ``,
      `Sample Rows (up to 5):`,
      JSON.stringify(sampleRows.slice(0, 5), null, 2),
      ``,
      `Design a domain-tailored synthetic data augmentation schema that enriches each row with 3 categorical attributes and 1 detailed narrative/synthesis text attribute grounded in the seed values.`,
    ].join('\n');

    try {
      const { value: parsed } = await this.callWithBoundedRetries('orchestration', async () => {
        const raw = await this.invokeStructuredRaw(
          systemInstruction,
          prompt,
          DOMAIN_INFERENCE_SCHEMA
        );
        return extractJsonObject(raw, 'Empty schema inference response from Gemini');
      });
      return sanitizeInferredDomain(parsed, seedHeaders);
    } catch (err) {
      if (err instanceof BudgetRefusalError) {
        throw err;
      }
      return sanitizeInferredDomain(null, seedHeaders);
    }
  }

  async generate_augmented(
    domain: DomainConfig,
    seedRows: SeedRecord[],
    numRecords: number,
    options: {
      shuffleSeed?: boolean;
      idStartOffset?: number;
      humanFeedback?: string;
      onProgress?: (completed: number, total: number) => void;
    } = {}
  ): Promise<GenerationBatchResult> {
    if (!Array.isArray(seedRows) || seedRows.length === 0) {
      throw new Error('Seed dataset is empty; cannot generate synthetic records.');
    }
    if (!Number.isInteger(numRecords) || numRecords < 1) {
      throw new Error(`Invalid target record count (${numRecords}); must be a positive integer.`);
    }

    this.ensure_ready();
    this.budget?.checkPlannedCalls(numRecords);

    const seedHeaders =
      domain.seedColumns.length > 0 ? [...domain.seedColumns] : extractSeedHeaders(seedRows);
    const idColumn = detectSeedIdColumn(seedHeaders, seedRows);

    const indexedSeeds = seedRows.map((row, idx) => ({
      row,
      seedRecordId: resolveSeedRecordId(row, idx, idColumn),
    }));

    const rng = createSeededRng(42);
    const orderedSeeds = [...indexedSeeds];
    if (options.shuffleSeed) {
      for (let i = orderedSeeds.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [orderedSeeds[i], orderedSeeds[j]] = [orderedSeeds[j], orderedSeeds[i]];
      }
    }

    const variationsList = sampleVariations(domain, numRecords, rng);
    const idOffset = options.idStartOffset ?? 0;
    const dynamicSchema = buildDynamicJsonSchema(domain);

    const tasks = Array.from({ length: numRecords }, (_, idx) => {
      const picked = orderedSeeds[idx % orderedSeeds.length];
      return {
        index: idx,
        augmentedId: `aug-${String(idOffset + idx).padStart(5, '0')}`,
        seed: picked.row,
        seedRecordId: picked.seedRecordId,
        variations: variationsList[idx],
      };
    });

    const generatedByIndex = new Map<number, AugmentedRecord>();
    const errors: string[] = [];
    let failedCount = 0;
    let callsUsed = 0;
    let retriesUsed = 0;
    let completed = 0;

    const systemInstruction = `You are a domain-specialist synthetic data generator for "${domain.title}". Output strictly valid JSON matching the requested schema. Synthesize coherent, realistic augmented attributes grounded in the seed record without copy-pasting raw seed cells.`;

    let cursor = 0;
    const workerCount = Math.min(this.concurrency, tasks.length);
    const workers = Array.from({ length: workerCount }, async () => {
      while (true) {
        const currentIdx = cursor++;
        if (currentIdx >= tasks.length) break;
        const task = tasks[currentIdx];

        try {
          const prompt = buildDynamicRecordPrompt(
            domain,
            task.seed,
            task.seedRecordId,
            task.variations,
            undefined,
            options.humanFeedback,
            task.index
          );
          const { value: fields, retries } = await this.callWithBoundedRetries(
            'generation',
            async () => {
              const raw = await this.invokeStructuredRaw(systemInstruction, prompt, dynamicSchema);
              return parseStructuredGeneratedOutput(raw, domain);
            }
          );

          callsUsed += 1 + retries;
          retriesUsed += retries;

          const variantStr = domain.variationDimensions
            .map((d) => task.variations[d.name] ?? '')
            .filter(Boolean)
            .join(' | ');
          const timestamp = new Date().toISOString();

          const draftRecord: AugmentedRecord = {
            ...task.seed,
            ...task.variations,
            ...fields,
            augmented_id: task.augmentedId,
            seed_record_id: task.seedRecordId,
            generation_variant: variantStr,
            generated_fields: domain.generatedColumns.map((c) => c.name).join(','),
            generated_by_model: this.modelName,
            generation_timestamp: timestamp,
            source_columns: domain.seedColumns.join(','),
            validation_status: 'pass',
            validation_message: '',
            refinement_iteration: 0,
          };

          generatedByIndex.set(task.index, draftRecord);
        } catch (err) {
          if (err instanceof BudgetRefusalError) {
            throw err;
          }
          // Never fabricate replacement data when live inference fails
          failedCount++;
          const msg = `Record ${task.augmentedId} (seed ${task.seedRecordId}) failed: ${
            err instanceof Error ? err.message : String(err)
          }`;
          errors.push(msg);
        } finally {
          completed++;
          options.onProgress?.(completed, tasks.length);
        }
      }
    });

    await Promise.all(workers);

    const orderedRecords = Array.from(generatedByIndex.entries())
      .sort((a, b) => a[0] - b[0])
      .map((entry) => entry[1]);

    const validations = validate_dataframe(
      domain,
      orderedRecords as unknown as Record<string, unknown>[]
    );
    validations.forEach((v, i) => {
      orderedRecords[i].validation_status = v.status;
      orderedRecords[i].validation_message = v.message;
    });

    return {
      records: orderedRecords,
      failedCount,
      errors,
      callsUsed,
      retriesUsed,
    };
  }

  async regenerate_flagged_rows(
    domain: DomainConfig,
    existingRecords: AugmentedRecord[],
    seedRowsById: Map<string, SeedRecord>,
    flaggedRows: FlaggedRowInfo[],
    options: {
      iteration: number;
      humanFeedback?: string;
      onProgress?: (completed: number, total: number) => void;
    } = { iteration: 1 }
  ): Promise<{
    records: AugmentedRecord[];
    regeneratedCount: number;
    failedCount: number;
    errors: string[];
  }> {
    if (flaggedRows.length === 0) {
      return {
        records: [...existingRecords],
        regeneratedCount: 0,
        failedCount: 0,
        errors: [],
      };
    }

    this.ensure_ready();
    this.budget?.checkPlannedCalls(flaggedRows.length);

    const flaggedById = new Map<string, FlaggedRowInfo>();
    for (const f of flaggedRows) {
      flaggedById.set(f.augmented_id, f);
    }

    const updatedRecords = existingRecords.map((r) => ({ ...r }));
    const indicesToRefine: number[] = [];
    updatedRecords.forEach((rec, idx) => {
      if (flaggedById.has(rec.augmented_id)) {
        indicesToRefine.push(idx);
      }
    });

    const dynamicSchema = buildDynamicJsonSchema(domain);
    const systemInstruction = `You are a senior synthetic data QA specialist refining flagged records for "${domain.title}". Resolve every QA critique point while strictly grounding all fields in the seed record and schema constraints.`;

    let regeneratedCount = 0;
    let failedCount = 0;
    const errors: string[] = [];
    let completed = 0;
    let cursor = 0;

    const workerCount = Math.min(this.concurrency, Math.max(1, indicesToRefine.length));
    const workers = Array.from({ length: workerCount }, async () => {
      while (true) {
        const ptr = cursor++;
        if (ptr >= indicesToRefine.length) break;
        const rowIdx = indicesToRefine[ptr];
        const original = updatedRecords[rowIdx];
        const flagInfo = flaggedById.get(original.augmented_id)!;

        const reconstructedSeed: SeedRecord = {};
        for (const col of domain.seedColumns) {
          reconstructedSeed[col] = String(original[col] ?? '');
        }
        const seed: SeedRecord = seedRowsById.get(original.seed_record_id) ?? reconstructedSeed;

        const variationValues: Record<string, string> = {};
        for (const dim of domain.variationDimensions) {
          variationValues[dim.name] = String(original[dim.name] ?? dim.values[0] ?? '');
        }

        try {
          const prompt = buildDynamicRecordPrompt(
            domain,
            seed,
            original.seed_record_id,
            variationValues,
            `${flagInfo.reasons.join('; ')}. ${flagInfo.critique}`,
            options.humanFeedback,
            rowIdx + options.iteration * 100
          );

          const { value: fields } = await this.callWithBoundedRetries('generation', async () => {
            const raw = await this.invokeStructuredRaw(systemInstruction, prompt, dynamicSchema);
            return parseStructuredGeneratedOutput(raw, domain);
          });

          updatedRecords[rowIdx] = {
            ...original,
            ...fields,
            augmented_id: original.augmented_id,
            seed_record_id: original.seed_record_id,
            generated_by_model: this.modelName,
            generation_timestamp: new Date().toISOString(),
            refinement_iteration: options.iteration,
            judge_grounding_score: null,
            judge_quality_score: null,
            judge_rationale: undefined,
          };
          regeneratedCount++;
        } catch (err) {
          if (err instanceof BudgetRefusalError) {
            throw err;
          }
          failedCount++;
          errors.push(
            `Refinement failed for ${original.augmented_id}: ${
              err instanceof Error ? err.message : String(err)
            }`
          );
        } finally {
          completed++;
          options.onProgress?.(completed, indicesToRefine.length);
        }
      }
    });

    await Promise.all(workers);

    const validations = validate_dataframe(
      domain,
      updatedRecords as unknown as Record<string, unknown>[]
    );
    validations.forEach((v, i) => {
      updatedRecords[i].validation_status = v.status;
      updatedRecords[i].validation_message = v.message;
    });

    return {
      records: updatedRecords,
      regeneratedCount,
      failedCount,
      errors,
    };
  }

  async judge_dataframe(
    domain: DomainConfig,
    records: AugmentedRecord[],
    valueColumns?: string[],
    onProgress?: (completed: number, total: number) => void
  ): Promise<JudgeSummary> {
    if (records.length === 0) {
      return {
        evaluatedCount: 0,
        failedJudgeCalls: 0,
        meanGroundingScore: null,
        meanQualityScore: null,
        lowGroundingCount: 0,
        scoresByRecordId: {},
      };
    }

    this.ensure_ready();
    this.budget?.checkPlannedCalls(records.length);

    const cols = valueColumns ?? domain.generatedColumns.map((c) => c.name);
    const systemInstruction = `You are an independent synthetic data QA judge for "${domain.title}". Score grounding (1-5 integer) and coherence/quality (1-5 integer) strictly against the seed record attributes. Never output non-integer scores.`;

    const scoresByRecordId: Record<string, JudgeRecordResult> = {};
    let failedJudgeCalls = 0;
    let completed = 0;
    let cursor = 0;

    const workerCount = Math.min(this.concurrency, records.length);
    const workers = Array.from({ length: workerCount }, async () => {
      while (true) {
        const idx = cursor++;
        if (idx >= records.length) break;
        const rec = records[idx];

        const seedSnippet = domain.seedColumns
          .map((col) => `- ${col}: ${String(rec[col] ?? '')}`)
          .join('\n');

        const generatedSnippet = cols
          .map((col) => `- ${col}: ${String(rec[col] ?? '')}`)
          .join('\n');

        const mustMentionSpec = domain.generatedColumns.find((c) => Boolean(c.mustMentionColumn));
        const mustMentionHint =
          mustMentionSpec?.mustMentionColumn && rec[mustMentionSpec.mustMentionColumn]
            ? `explicitly incorporates "${String(rec[mustMentionSpec.mustMentionColumn])}" and `
            : '';

        const prompt = [
          `Evaluate this synthetic augmented record against its source seed record (${domain.title}):`,
          `Seed Context (seed_record_id: ${rec.seed_record_id}):`,
          seedSnippet,
          `- variation_target: ${rec.generation_variant}`,
          ``,
          `Generated Synthetic Fields:`,
          generatedSnippet,
          ``,
          `Rubric:`,
          `- grounding_score (integer 1-5): 5 = ${mustMentionHint}accurately reflects all seed attributes without contradiction or raw cell copy-pasting; <=3 = contradicts seed values or ignores key seed context.`,
          `- quality_score (integer 1-5): 5 = all generated fields (${cols.join(', ')}) are mutually coherent, realistic, and high quality.`,
          `Return JSON with grounding_score, quality_score, and critique.`,
        ].join('\n');

        try {
          const { value: judged } = await this.callWithBoundedRetries('judging', async () => {
            const raw = await this.invokeStructuredRaw(
              systemInstruction,
              prompt,
              JUDGE_JSON_SCHEMA
            );
            return parseStructuredJudgeOutput(raw);
          });

          scoresByRecordId[rec.augmented_id] = {
            augmented_id: rec.augmented_id,
            grounding_score: judged.grounding_score,
            quality_score: judged.quality_score,
            critique: judged.critique,
          };
          rec.judge_grounding_score = judged.grounding_score;
          rec.judge_quality_score = judged.quality_score;
          rec.judge_rationale = judged.critique;
        } catch (err) {
          if (err instanceof BudgetRefusalError) {
            throw err;
          }
          failedJudgeCalls++;
          rec.judge_grounding_score = null;
          rec.judge_quality_score = null;
        } finally {
          completed++;
          onProgress?.(completed, records.length);
        }
      }
    });

    await Promise.all(workers);

    const evaluated = Object.values(scoresByRecordId);
    const evaluatedCount = evaluated.length;
    const meanGroundingScore =
      evaluatedCount > 0
        ? Number(
            (
              evaluated.reduce((acc, s) => acc + s.grounding_score, 0) / evaluatedCount
            ).toFixed(2)
          )
        : null;
    const meanQualityScore =
      evaluatedCount > 0
        ? Number(
            (evaluated.reduce((acc, s) => acc + s.quality_score, 0) / evaluatedCount).toFixed(2)
          )
        : null;
    const lowGroundingCount = evaluated.filter((s) => s.grounding_score < 4).length;

    return {
      evaluatedCount,
      failedJudgeCalls,
      meanGroundingScore,
      meanQualityScore,
      lowGroundingCount,
      scoresByRecordId,
    };
  }
}
