import 'dotenv/config';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { createServer as createViteServer } from 'vite';
import { RunConfig } from './src/shared/types.ts';
import { executeAugmentationRun } from './src/server/agents.ts';
import { parseCsv, stringifyCsv } from './src/server/csv.ts';
import { get_domain } from './src/server/domains.ts';
import {
  AVAILABLE_GEMINI_MODELS,
  DEFAULT_BUDGET,
  DEFAULT_GEMINI_MODEL,
  GEMINI_API_KEY_ENV,
  HARD_CAP,
  MAX_REFINEMENT_ITERATIONS,
} from './src/server/llmClient.ts';
import {
  appendUserFeedback,
  ensureRuntimeDirs,
  getAugmentedCsvColumns,
  hydrateRunsFromDisk,
  LAST_ARTIFACTS,
  LATEST_RUN_ID,
  persistRunArtifacts,
  readUserFeedbackEntries,
  runEvents,
  RUNS,
} from './src/server/runtimeStore.ts';
import {
  ensureOriginalSeedDataset,
  validateSeedSchema,
} from './src/server/seedGenerator.ts';

const PORT = 3000;

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '10mb' }));

  ensureOriginalSeedDataset();
  ensureRuntimeDirs();
  hydrateRunsFromDisk();

  // --- API: Gemini Runtime Configuration & Domain Metadata ---
  app.get('/api/config', (_req, res) => {
    const geminiConfigured =
      Boolean(process.env[GEMINI_API_KEY_ENV]?.trim()) &&
      process.env[GEMINI_API_KEY_ENV]?.trim() !== 'MY_GEMINI_API_KEY';
    const domain = get_domain('clinical_ae_augmentation');

    res.json({
      domain,
      defaults: {
        defaultGeminiModel: process.env.GEMINI_MODEL?.trim() || DEFAULT_GEMINI_MODEL,
        availableGeminiModels: AVAILABLE_GEMINI_MODELS,
        defaultBudget: DEFAULT_BUDGET,
        hardCap: HARD_CAP,
        maxRefinementIterations: MAX_REFINEMENT_ITERATIONS,
      },
      credentialsStatus: {
        geminiConfigured,
      },
    });
  });

  // --- API: Schema-Agnostic Seed Dataset Inspection, Upload, Reset & Download ---
  app.get('/api/seed', (_req, res) => {
    const { records, columns, originalPath, activePath } = ensureOriginalSeedDataset();
    const isOriginal =
      fs.readFileSync(originalPath, 'utf8').trim() ===
      fs.readFileSync(activePath, 'utf8').trim();
    res.json({
      columns,
      rowCount: records.length,
      isOriginal,
      records,
    });
  });

  app.post('/api/seed/upload', (req, res) => {
    const csvContent = String(req.body?.csvContent ?? '');
    const parsed = parseCsv(csvContent);
    const validation = validateSeedSchema(parsed.headers, parsed.rows);

    if (!validation.valid) {
      res.status(400).json({
        valid: false,
        errors: validation.errors,
      });
      return;
    }

    const { activePath } = ensureOriginalSeedDataset();
    fs.writeFileSync(
      activePath,
      stringifyCsv(
        validation.rows as unknown as Record<string, unknown>[],
        validation.headers
      ),
      'utf8'
    );
    res.json({
      valid: true,
      columns: validation.headers,
      rowCount: validation.rows.length,
      records: validation.rows,
    });
  });

  app.post('/api/seed/reset', (_req, res) => {
    const { originalPath, activePath } = ensureOriginalSeedDataset();
    fs.copyFileSync(originalPath, activePath);
    const parsed = parseCsv(fs.readFileSync(activePath, 'utf8'));
    res.json({
      valid: true,
      columns: parsed.headers,
      rowCount: parsed.rows.length,
      isOriginal: true,
      records: parsed.rows,
    });
  });

  app.get('/api/seed/download', (_req, res) => {
    const { activePath, originalPath } = ensureOriginalSeedDataset();
    const isOriginal =
      fs.readFileSync(originalPath, 'utf8').trim() ===
      fs.readFileSync(activePath, 'utf8').trim();
    const filename = isOriginal ? 'clinical_ae_seed.csv' : 'active_seed_dataset.csv';
    res.setHeader('Content-Type', 'text/csv; charset=utf-8');
    res.setHeader('Content-Disposition', `attachment; filename="${filename}"`);
    res.send(fs.readFileSync(activePath, 'utf8'));
  });

  // --- API: Runs State, Background Execution & Live SSE Stream ---
  app.get('/api/state', (_req, res) => {
    const runList = Object.values(RUNS)
      .sort((a, b) => b.createdAt.localeCompare(a.createdAt))
      .map((r) => ({
        runId: r.runId,
        createdAt: r.createdAt,
        status: r.status,
        verdict: r.verdict,
        model: r.config.model,
        domainTitle: r.domain?.title,
        seedRowCount: r.seedRowCount,
        generatedCount: r.records.length,
        rulePassRate: r.qualityReport?.validation.rulePassRate ?? null,
        meanGrounding: r.qualityReport?.judge?.meanGroundingScore ?? null,
      }));

    res.json({
      latestRunId: LATEST_RUN_ID,
      latestRun: LATEST_RUN_ID ? RUNS[LATEST_RUN_ID] ?? null : null,
      runs: runList,
      hasLastArtifacts: Boolean(LAST_ARTIFACTS.records?.length),
      lastArtifactsRunId: LAST_ARTIFACTS.runId ?? null,
      feedbackHistory: readUserFeedbackEntries().slice(-10).reverse(),
    });
  });

  app.get('/api/runs/:runId', (req, res) => {
    const run = RUNS[req.params.runId];
    if (!run) {
      res.status(404).json({ error: `Run "${req.params.runId}" not found` });
      return;
    }
    res.json(run);
  });

  app.get('/api/runs/:runId/stream', (req, res) => {
    const { runId } = req.params;
    const run = RUNS[runId];
    if (!run) {
      res.status(404).json({ error: 'Run not found' });
      return;
    }

    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.flushHeaders?.();

    const sendSnapshot = (state: unknown) => {
      res.write(`data: ${JSON.stringify(state)}\n\n`);
    };

    sendSnapshot(run);

    const listener = (updated: unknown) => {
      sendSnapshot(updated);
    };

    runEvents.on(`update:${runId}`, listener);
    req.on('close', () => {
      runEvents.off(`update:${runId}`, listener);
    });
  });

  app.post('/api/runs', (req, res) => {
    const body = req.body ?? {};
    const multiplier = Number(body.multiplier ?? 2);
    const seedRowLimit = Number(body.seedRowLimit ?? 10);

    if (!Number.isInteger(multiplier) || multiplier < 1 || multiplier > 50) {
      res.status(400).json({ error: 'Multiplier must be an integer between 1 and 50.' });
      return;
    }

    const { records: seedRecords } = ensureOriginalSeedDataset();
    if (seedRecords.length === 0) {
      res.status(400).json({ error: 'Active seed dataset is empty.' });
      return;
    }

    const requestedModel = String(body.model ?? '').trim() || DEFAULT_GEMINI_MODEL;

    const config: RunConfig = {
      model: requestedModel,
      multiplier,
      seedRowLimit:
        Number.isInteger(seedRowLimit) && seedRowLimit > 0
          ? Math.min(seedRowLimit, seedRecords.length)
          : seedRecords.length,
      shuffleSeed: Boolean(body.shuffleSeed),
      allowBudgetOverride: Boolean(body.allowBudgetOverride),
      reworkFromRunId: body.reworkFromRunId ? String(body.reworkFromRunId) : undefined,
      humanFeedback: body.humanFeedback ? String(body.humanFeedback) : undefined,
    };

    const effectiveSeeds = seedRecords.slice(0, config.seedRowLimit);
    const runPromise = executeAugmentationRun(config, effectiveSeeds);

    setTimeout(() => {
      res.json({
        started: true,
        runId: LATEST_RUN_ID,
        run: LATEST_RUN_ID ? RUNS[LATEST_RUN_ID] : null,
      });
    }, 25);

    runPromise.catch((err) => {
      console.error('Background Gemini augmentation run error:', err);
    });
  });

  // --- API: Human Review (Accept or Rework) ---
  app.post('/api/runs/:runId/accept', (req, res) => {
    const run = RUNS[req.params.runId];
    if (!run) {
      res.status(404).json({ error: 'Run not found' });
      return;
    }
    if (run.records.length === 0) {
      res.status(400).json({ error: 'Cannot accept a run with 0 generated records.' });
      return;
    }

    const comment = String(req.body?.comment ?? 'Approved by human reviewer.').trim();
    appendUserFeedback({
      id: `fb-${Date.now()}`,
      timestamp: new Date().toISOString(),
      runId: run.runId,
      decision: 'accept',
      comment,
    });

    run.status = 'accepted';
    run.verdict = 'Approved';
    run.verdictRationale = comment || run.verdictRationale;
    persistRunArtifacts(run);
    runEvents.emit(`update:${run.runId}`, run);

    res.json({ accepted: true, run });
  });

  app.post('/api/runs/:runId/rework', (req, res) => {
    const prevRun = RUNS[req.params.runId];
    if (!prevRun) {
      res.status(404).json({ error: 'Run not found' });
      return;
    }
    const comment = String(req.body?.comment ?? '').trim();
    if (!comment) {
      res.status(400).json({ error: 'Please enter rework instructions before submitting.' });
      return;
    }
    const targetRecordIds = Array.isArray(req.body?.targetRecordIds)
      ? (req.body.targetRecordIds as string[])
      : undefined;

    appendUserFeedback({
      id: `fb-${Date.now()}`,
      timestamp: new Date().toISOString(),
      runId: prevRun.runId,
      decision: 'rework',
      comment,
      targetRecordIds,
    });

    prevRun.status = 'rework_requested';
    persistRunArtifacts(prevRun);

    const { records: seedRecords } = ensureOriginalSeedDataset();
    const reworkConfig: RunConfig = {
      ...prevRun.config,
      reworkFromRunId: prevRun.runId,
      humanFeedback: comment,
    };

    const effectiveSeeds = seedRecords.slice(0, reworkConfig.seedRowLimit);
    const runPromise = executeAugmentationRun(reworkConfig, effectiveSeeds);

    setTimeout(() => {
      res.json({
        started: true,
        runId: LATEST_RUN_ID,
        run: LATEST_RUN_ID ? RUNS[LATEST_RUN_ID] : null,
      });
    }, 25);

    runPromise.catch((err) => {
      console.error('Background Gemini rework error:', err);
    });
  });

  // --- API: Dynamic CSV & Graphviz DOT Downloads ---
  app.get('/api/runs/:runId/download/:kind', (req, res) => {
    const run = RUNS[req.params.runId];
    if (!run) {
      res.status(404).json({ error: 'Run not found' });
      return;
    }
    const { kind } = req.params;

    if (kind === 'dot') {
      res.setHeader('Content-Type', 'text/vnd.graphviz; charset=utf-8');
      res.setHeader('Content-Disposition', `attachment; filename="${run.runId}_workflow.dot"`);
      res.send(run.dotGraph || '');
      return;
    }

    if (kind === 'approved' && run.status !== 'accepted') {
      res.status(400).json({ error: 'Dataset has not been approved yet.' });
      return;
    }

    const exportCols = getAugmentedCsvColumns(run);
    const csv = stringifyCsv(
      run.records as unknown as Record<string, unknown>[],
      exportCols
    );
    const domainSlug = run.domain?.name || 'synthetic_augmented';
    const filename =
      kind === 'approved'
        ? `approved_${domainSlug}_records.csv`
        : `generated_${domainSlug}_records.csv`;

    res.setHeader('Content-Type', 'text/csv; charset=utf-8');
    res.setHeader('Content-Disposition', `attachment; filename="${filename}"`);
    res.send(csv);
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Multi-Agent Synthetic Data Augmentation Console running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
