import { ColumnSpec, DomainConfig, VariationDimension } from '../shared/types.ts';

const RESERVED_PROVENANCE_COLUMNS = new Set<string>([
  'augmented_id',
  'seed_record_id',
  'generation_variant',
  'generated_fields',
  'generated_by_model',
  'generation_timestamp',
  'source_columns',
  'validation_status',
  'validation_message',
  'judge_grounding_score',
  'judge_quality_score',
  'judge_rationale',
  'refinement_iteration',
]);

function freezeColumnSpec(spec: ColumnSpec): ColumnSpec {
  return Object.freeze({
    ...spec,
    allowedValues: spec.allowedValues ? Object.freeze([...spec.allowedValues]) : undefined,
  });
}

function freezeVariationDimension(dim: VariationDimension): VariationDimension {
  return Object.freeze({
    ...dim,
    values: Object.freeze([...dim.values]),
  });
}

export function createDomainConfig(config: DomainConfig): DomainConfig {
  return Object.freeze({
    ...config,
    seedColumns: Object.freeze([...config.seedColumns]),
    generatedColumns: Object.freeze(config.generatedColumns.map(freezeColumnSpec)),
    variationDimensions: Object.freeze(config.variationDimensions.map(freezeVariationDimension)),
  });
}

const DOMAIN_REGISTRY = new Map<string, DomainConfig>();

export function register(domain: DomainConfig): DomainConfig {
  const frozen = createDomainConfig(domain);
  DOMAIN_REGISTRY.set(frozen.name, frozen);
  return frozen;
}

export function get_domain(name: string): DomainConfig {
  const found = DOMAIN_REGISTRY.get(name);
  if (!found) {
    throw new Error(
      `Unknown domain "${name}". Registered domains: ${Array.from(DOMAIN_REGISTRY.keys()).join(', ')}`
    );
  }
  return found;
}

export function all_domains(): readonly DomainConfig[] {
  return Object.freeze(Array.from(DOMAIN_REGISTRY.values()));
}

export const CLINICAL_AE_AUGMENTATION = register({
  name: 'clinical_ae_augmentation',
  title: 'UC4 Synthetic Clinical Adverse-Event Augmentation',
  description:
    'Augments fictional clinical trial seed records into structured adverse-event narratives, severity classifications, outcomes, and study-drug actions across controlled variation dimensions.',
  seedColumns: [
    'record_id',
    'trial_arm',
    'age_band',
    'sex',
    'primary_comorbidity',
    'adverse_event_term',
  ],
  variationDimensions: [
    {
      name: 'severity_profile',
      description: 'Clinical intensity and required intervention posture',
      values: [
        'mild and self-limiting',
        'moderate, managed with intervention',
        'severe, requiring study-drug action',
      ],
    },
    {
      name: 'event_onset',
      description: 'Temporal onset window within the study protocol schedule',
      values: [
        'shortly after first dose',
        'mid-cycle around Week 4',
        'late in the treatment period',
      ],
    },
    {
      name: 'reporting_style',
      description: 'Documentation voice and clinical detail density',
      values: [
        'concise clinical',
        'detailed narrative',
        'site coordinator note',
      ],
    },
  ],
  generatedColumns: [
    {
      name: 'ae_severity',
      dtype: 'categorical',
      description: 'Standardized adverse event severity grade',
      allowedValues: ['mild', 'moderate', 'severe'],
    },
    {
      name: 'ae_narrative',
      dtype: 'text',
      description:
        'Fictional clinical adverse-event case narrative (120-1,000 characters) grounded in seed demographics, trial arm, comorbidity, and explicitly naming adverse_event_term without unsupported lab measurements.',
      minLength: 120,
      maxLength: 1000,
      mustMentionColumn: 'adverse_event_term',
    },
    {
      name: 'ae_outcome',
      dtype: 'categorical',
      description: 'Resolution status of the adverse event',
      allowedValues: ['recovered', 'recovering', 'ongoing'],
    },
    {
      name: 'ae_action_taken',
      dtype: 'categorical',
      description: 'Action taken with study intervention or concomitant therapy',
      allowedValues: [
        'none',
        'dose reduced',
        'drug interrupted',
        'drug withdrawn',
        'concomitant medication given',
      ],
    },
  ],
});

export function isClinicalAeSchema(headers: readonly string[]): boolean {
  if (headers.length !== CLINICAL_AE_AUGMENTATION.seedColumns.length) {
    return false;
  }
  const set = new Set(headers.map((h) => h.trim()));
  return CLINICAL_AE_AUGMENTATION.seedColumns.every((col) => set.has(col));
}

export function toSnakeIdentifier(raw: string, fallback: string): string {
  const cleaned = String(raw ?? '')
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '');
  if (!cleaned || /^\d/.test(cleaned)) {
    return fallback;
  }
  return cleaned.slice(0, 48);
}

function ensureNonCollidingName(
  candidate: string,
  takenLower: Set<string>,
  prefix = 'syn_'
): string {
  let name = candidate;
  if (takenLower.has(name.toLowerCase())) {
    name = `${prefix}${name}`;
  }
  let suffix = 2;
  while (takenLower.has(name.toLowerCase())) {
    name = `${prefix}${candidate}_${suffix}`;
    suffix++;
  }
  takenLower.add(name.toLowerCase());
  return name;
}

export function buildFallbackDynamicDomain(seedHeaders: readonly string[]): DomainConfig {
  const taken = new Set<string>([
    ...Array.from(RESERVED_PROVENANCE_COLUMNS),
    ...seedHeaders.map((h) => h.toLowerCase()),
  ]);

  const dim1 = ensureNonCollidingName('scenario_intensity', taken, 'dim_');
  const dim2 = ensureNonCollidingName('temporal_context', taken, 'dim_');
  const dim3 = ensureNonCollidingName('narrative_perspective', taken, 'dim_');

  const genCat1 = ensureNonCollidingName('risk_or_priority_tier', taken, 'syn_');
  const genCat2 = ensureNonCollidingName('outcome_classification', taken, 'syn_');
  const genCat3 = ensureNonCollidingName('recommended_next_action', taken, 'syn_');
  const genText = ensureNonCollidingName('synthetic_scenario_narrative', taken, 'syn_');

  const previewCols = seedHeaders.slice(0, 4).join(', ');

  return createDomainConfig({
    name: 'custom_dataset_augmentation',
    title: 'Custom Dataset Synthetic Augmentation',
    description: `Schema-adaptive synthetic data augmentation grounded in uploaded seed columns (${previewCols}${seedHeaders.length > 4 ? ', ...' : ''}).`,
    seedColumns: [...seedHeaders],
    variationDimensions: [
      {
        name: dim1,
        description: 'Operational complexity or scenario intensity level',
        values: ['routine baseline', 'elevated complexity', 'high-priority edge case'],
      },
      {
        name: dim2,
        description: 'Lifecycle stage or temporal context window',
        values: ['initial intake stage', 'mid-cycle active stage', 'follow-up resolution stage'],
      },
      {
        name: dim3,
        description: 'Analytical synthesis style and detail focus',
        values: ['concise operational summary', 'detailed analytical narrative', 'specialist review note'],
      },
    ],
    generatedColumns: [
      {
        name: genCat1,
        dtype: 'categorical',
        description: 'Synthesized priority or impact classification grounded in the seed record',
        allowedValues: ['low', 'medium', 'high', 'critical'],
      },
      {
        name: genCat2,
        dtype: 'categorical',
        description: 'Synthesized status or outcome state coherent with the scenario',
        allowedValues: ['resolved', 'in progress', 'escalated', 'monitoring'],
      },
      {
        name: genCat3,
        dtype: 'categorical',
        description: 'Recommended domain action aligned with priority and outcome',
        allowedValues: [
          'no action required',
          'standard follow-up',
          'targeted intervention',
          'immediate escalation',
        ],
      },
      {
        name: genText,
        dtype: 'text',
        description:
          'Rich domain-authentic synthetic narrative (100-1,000 characters) grounded strictly in the seed attributes and variation profile without copying raw seed cells.',
        minLength: 100,
        maxLength: 1000,
      },
    ],
  });
}

export function sanitizeInferredDomain(
  rawCandidate: Record<string, unknown> | null | undefined,
  seedHeaders: readonly string[]
): DomainConfig {
  const fallback = buildFallbackDynamicDomain(seedHeaders);
  if (!rawCandidate || typeof rawCandidate !== 'object') {
    return fallback;
  }

  const taken = new Set<string>([
    ...Array.from(RESERVED_PROVENANCE_COLUMNS),
    ...seedHeaders.map((h) => h.toLowerCase()),
  ]);

  const domainName = toSnakeIdentifier(
    String(rawCandidate.name ?? 'custom_dataset_augmentation'),
    'custom_dataset_augmentation'
  );
  const title =
    typeof rawCandidate.title === 'string' && rawCandidate.title.trim().length >= 4
      ? rawCandidate.title.trim().slice(0, 100)
      : fallback.title;
  const description =
    typeof rawCandidate.description === 'string' && rawCandidate.description.trim().length >= 10
      ? rawCandidate.description.trim().slice(0, 320)
      : fallback.description;

  // Sanitize Variation Dimensions (ensure 3 dimensions with >= 2 values each)
  const rawDims = Array.isArray(rawCandidate.variationDimensions)
    ? (rawCandidate.variationDimensions as Array<Record<string, unknown>>)
    : [];
  const variationDimensions: VariationDimension[] = [];

  for (let i = 0; i < Math.min(4, rawDims.length); i++) {
    const d = rawDims[i];
    if (!d || typeof d !== 'object') continue;
    const baseName = toSnakeIdentifier(String(d.name ?? ''), `variation_dim_${i + 1}`);
    const safeName = ensureNonCollidingName(baseName, taken, 'dim_');
    const rawVals = Array.isArray(d.values) ? d.values : [];
    const cleanVals = Array.from(
      new Set(
        rawVals
          .map((v) => String(v ?? '').trim())
          .filter((v) => v.length > 0 && v.length <= 70)
      )
    ).slice(0, 5);
    if (cleanVals.length >= 2) {
      variationDimensions.push({
        name: safeName,
        description:
          typeof d.description === 'string' && d.description.trim()
            ? d.description.trim().slice(0, 160)
            : `Variation dimension for ${safeName}`,
        values: cleanVals,
      });
    }
  }

  while (variationDimensions.length < 3) {
    const fbDim = fallback.variationDimensions[variationDimensions.length];
    const safeName = ensureNonCollidingName(fbDim.name, taken, 'dim_');
    variationDimensions.push({
      name: safeName,
      description: fbDim.description,
      values: [...fbDim.values],
    });
  }

  // Sanitize Generated Columns (ensure 2-3 categorical + 1 rich text column)
  const rawCols = Array.isArray(rawCandidate.generatedColumns)
    ? (rawCandidate.generatedColumns as Array<Record<string, unknown>>)
    : [];
  const categoricalSpecs: ColumnSpec[] = [];
  let textSpec: ColumnSpec | null = null;

  for (let i = 0; i < Math.min(6, rawCols.length); i++) {
    const c = rawCols[i];
    if (!c || typeof c !== 'object') continue;
    const dtype = String(c.dtype ?? '').trim().toLowerCase();
    const baseName = toSnakeIdentifier(String(c.name ?? ''), `synthetic_field_${i + 1}`);

    if (dtype === 'categorical' && categoricalSpecs.length < 3) {
      const rawAllowed = Array.isArray(c.allowedValues) ? c.allowedValues : [];
      const cleanAllowed = Array.from(
        new Set(
          rawAllowed
            .map((v) => String(v ?? '').trim().toLowerCase())
            .filter((v) => v.length > 0 && v.length <= 45)
        )
      ).slice(0, 6);

      if (cleanAllowed.length >= 2) {
        const safeName = ensureNonCollidingName(baseName, taken, 'syn_');
        categoricalSpecs.push({
          name: safeName,
          dtype: 'categorical',
          description:
            typeof c.description === 'string' && c.description.trim()
              ? c.description.trim().slice(0, 200)
              : `Synthesized categorical attribute ${safeName}`,
          allowedValues: cleanAllowed,
        });
      }
    } else if (dtype === 'text' && !textSpec) {
      const safeName = ensureNonCollidingName(baseName, taken, 'syn_');
      textSpec = {
        name: safeName,
        dtype: 'text',
        description:
          typeof c.description === 'string' && c.description.trim()
            ? c.description.trim().slice(0, 240)
            : 'Detailed synthetic narrative grounded strictly in the seed record attributes and variation profile.',
        minLength: 100,
        maxLength: 1000,
      };
    }
  }

  const fbCats = fallback.generatedColumns.filter((c) => c.dtype === 'categorical');
  while (categoricalSpecs.length < 2) {
    const fb = fbCats[categoricalSpecs.length];
    const safeName = ensureNonCollidingName(fb.name, taken, 'syn_');
    categoricalSpecs.push({
      ...fb,
      name: safeName,
      allowedValues: fb.allowedValues ? [...fb.allowedValues] : ['low', 'medium', 'high'],
    });
  }

  if (!textSpec) {
    const fbText = fallback.generatedColumns.find((c) => c.dtype === 'text')!;
    const safeName = ensureNonCollidingName(fbText.name, taken, 'syn_');
    textSpec = {
      ...fbText,
      name: safeName,
    };
  }

  return createDomainConfig({
    name: domainName,
    title,
    description,
    seedColumns: [...seedHeaders],
    variationDimensions,
    generatedColumns: [...categoricalSpecs, textSpec],
  });
}
