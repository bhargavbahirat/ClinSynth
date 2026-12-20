/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  BookOpen,
  Check,
  Cpu,
  Database,
  Download,
  FileSpreadsheet,
  History,
  Layers,
  LogOut,
  Network,
  Play,
  RotateCcw,
  ScanSearch,
  ShieldCheck,
  Shuffle,
  SlidersHorizontal,
  Upload,
  User,
} from 'lucide-react';
import { AboutPlatform } from './components/AboutPlatform';
import { AuthPortal, UserWorkspaceProfile } from './components/AuthPortal';
import { ClinSynthLogo } from './components/ClinSynthLogo';
import { QualityDashboard } from './components/QualityDashboard';
import { RecordsExplorer } from './components/RecordsExplorer';
import { SeedManager } from './components/SeedManager';
import { WorkflowGraph } from './components/WorkflowGraph';
import { AugmentedRecord, GeminiModelOption, RunState, SeedRecord } from './shared/types';

type ActiveTab = 'workspace' | 'seed' | 'quality' | 'records' | 'about';

const PROFILE_STORAGE_KEY = 'agentic_med_synth_profile';

interface RunSummaryItem {
  runId: string;
  createdAt: string;
  status: string;
  verdict?: string;
  domainTitle?: string;
  model: string;
  seedRowCount: number;
  generatedCount: number;
  rulePassRate: number | null;
  meanGrounding: number | null;
}

const DEFAULT_MODELS: GeminiModelOption[] = [
  {
    id: 'gemini-helium',
    label: 'Gemini 4 Flash (gemini-helium)',
    description: 'Recommended balance of domain grounding, structured JSON reliability, and speed.',
  },
  {
    id: 'gemini-3.5-flash-lite',
    label: 'Gemini 3.5 Flash Lite (gemini-3.5-flash-lite)',
    description: 'Fastest generation throughput for larger batches.',
  },
];

function parseVerdictBullets(rationale?: string): string[] {
  if (!rationale || !rationale.trim()) return [];
  const rawLines = rationale
    .split(/\r?\n/)
    .map((line) => line.replace(/^\s*(?:[-*•]|\d+[.)])\s*/, '').trim())
    .filter((line) => line.length > 0);

  if (rawLines.length >= 2) {
    return rawLines;
  }

  // Convert legacy paragraph rationales cleanly into distinct bullet points
  const single = rawLines[0] ?? rationale.trim();
  const sentences = single
    .split(/(?<=[.!?])\s+(?=[A-Z0-9"'])/)
    .map((s) => s.replace(/^\s*(?:[-*•]|\d+[.)])\s*/, '').trim())
    .filter((s) => s.length > 0);

  return sentences.length > 0 ? sentences : [single];
}

export default function App() {
  const [userProfile, setUserProfile] = useState<UserWorkspaceProfile | null>(() => {
    try {
      const saved = localStorage.getItem(PROFILE_STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved) as UserWorkspaceProfile;
        if (parsed && typeof parsed.name === 'string' && typeof parsed.email === 'string') {
          return parsed;
        }
      }
    } catch {
      // Ignore storage read issue
    }
    return null;
  });

  const [activeTab, setActiveTab] = useState<ActiveTab>('workspace');
  const [availableModels, setAvailableModels] = useState<GeminiModelOption[]>(DEFAULT_MODELS);
  const [geminiConfigured, setGeminiConfigured] = useState<boolean>(true);

  // Seed dataset (schema-agnostic)
  const [seedRecords, setSeedRecords] = useState<SeedRecord[]>([]);
  const [seedColumns, setSeedColumns] = useState<string[]>([]);
  const [isOriginalSeed, setIsOriginalSeed] = useState<boolean>(true);

  // Generation parameters
  const [model, setModel] = useState<string>('gemini-helium');
  const [seedRowLimit, setSeedRowLimit] = useState<number>(10);
  const [multiplier, setMultiplier] = useState<number>(2);
  const [shuffleSeed, setShuffleSeed] = useState<boolean>(false);
  const [allowBudgetOverride, setAllowBudgetOverride] = useState<boolean>(false);

  // Active run & history
  const [currentRun, setCurrentRun] = useState<RunState | null>(null);
  const [runHistory, setRunHistory] = useState<RunSummaryItem[]>([]);
  const [startingRun, setStartingRun] = useState<boolean>(false);
  const [actionError, setActionError] = useState<string | null>(null);

  // Reviewer decision controls
  const [showReworkForm, setShowReworkForm] = useState<boolean>(false);
  const [reviewComment, setReviewComment] = useState<string>('');
  const [selectedForRework, setSelectedForRework] = useState<string[]>([]);
  const [submittingReview, setSubmittingReview] = useState<boolean>(false);

  const eventSourceRef = useRef<EventSource | null>(null);

  const handleEnterWorkspace = (profile: UserWorkspaceProfile) => {
    setUserProfile(profile);
    try {
      localStorage.setItem(PROFILE_STORAGE_KEY, JSON.stringify(profile));
    } catch {
      // Ignore storage write issue
    }
  };

  const handleSignOut = () => {
    setUserProfile(null);
    try {
      localStorage.removeItem(PROFILE_STORAGE_KEY);
    } catch {
      // Ignore storage delete issue
    }
  };

  const connectRunStream = useCallback((runId: string) => {
    if (eventSourceRef.current) {
      eventSourceRef.current.close();
      eventSourceRef.current = null;
    }

    const es = new EventSource(`/api/runs/${runId}/stream`);
    eventSourceRef.current = es;

    es.onmessage = (evt) => {
      try {
        const updated = JSON.parse(evt.data) as RunState;
        setCurrentRun(updated);
        if (updated.status !== 'running' && updated.status !== 'queued') {
          es.close();
          eventSourceRef.current = null;
          fetch('/api/state')
            .then((r) => r.json())
            .then((st) => {
              setRunHistory(st.runs ?? []);
            })
            .catch(() => {});
        }
      } catch {
        // Ignore malformed event
      }
    };

    es.onerror = () => {
      es.close();
      eventSourceRef.current = null;
    };
  }, []);

  const loadSeed = useCallback(async () => {
    const res = await fetch('/api/seed');
    if (res.ok) {
      const data = await res.json();
      const rows: SeedRecord[] = data.records ?? [];
      const cols: string[] = Array.isArray(data.columns)
        ? data.columns
        : rows.length > 0
        ? Object.keys(rows[0])
        : [];
      setSeedRecords(rows);
      setSeedColumns(cols);
      setIsOriginalSeed(Boolean(data.isOriginal));
      setSeedRowLimit((prev) => {
        const maxRows = Math.max(1, rows.length || 30);
        return prev > maxRows ? maxRows : Math.max(1, prev);
      });
    }
  }, []);

  const loadInitialData = useCallback(async () => {
    const [cfgRes, stateRes] = await Promise.all([fetch('/api/config'), fetch('/api/state')]);

    if (cfgRes.ok) {
      const cfg = await cfgRes.json();
      setGeminiConfigured(Boolean(cfg.credentialsStatus?.geminiConfigured));
      if (Array.isArray(cfg.defaults?.availableGeminiModels)) {
        setAvailableModels(cfg.defaults.availableGeminiModels);
      }
      if (cfg.defaults?.defaultGeminiModel) {
        setModel(cfg.defaults.defaultGeminiModel);
      }
    }

    await loadSeed();

    if (stateRes.ok) {
      const st = await stateRes.json();
      setRunHistory(st.runs ?? []);
      if (st.latestRun) {
        setCurrentRun(st.latestRun);
        if (st.latestRun.status === 'running' || st.latestRun.status === 'queued') {
          connectRunStream(st.latestRun.runId);
        }
      }
    }
  }, [connectRunStream, loadSeed]);

  useEffect(() => {
    loadInitialData();
    return () => {
      if (eventSourceRef.current) {
        eventSourceRef.current.close();
      }
    };
  }, [loadInitialData]);

  const seedCompletenessPct = useMemo(() => {
    const total = seedRecords.length * seedColumns.length;
    if (total === 0) return 100;
    let filled = 0;
    for (const r of seedRecords) {
      for (const c of seedColumns) {
        if (String(r[c] ?? '').trim().length > 0) filled += 1;
      }
    }
    return Number(((filled / total) * 100).toFixed(1));
  }, [seedRecords, seedColumns]);

  const handleStartRun = async () => {
    setStartingRun(true);
    setActionError(null);
    setSelectedForRework([]);
    setShowReworkForm(false);

    try {
      const res = await fetch('/api/runs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model,
          multiplier,
          seedRowLimit,
          shuffleSeed,
          allowBudgetOverride,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        setActionError(data.error ?? 'Failed to start generation.');
      } else if (data.runId) {
        if (data.run) setCurrentRun(data.run);
        setActiveTab('workspace');
        connectRunStream(data.runId);
      }
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setStartingRun(false);
    }
  };

  const handleSelectRun = async (runId: string) => {
    const res = await fetch(`/api/runs/${runId}`);
    if (res.ok) {
      const run = (await res.json()) as RunState;
      setCurrentRun(run);
      setSelectedForRework([]);
      setShowReworkForm(false);
      if (activeTab === 'about') {
        setActiveTab('workspace');
      }
      if (run.status === 'running' || run.status === 'queued') {
        connectRunStream(run.runId);
      }
    }
  };

  const handleAcceptRun = async () => {
    if (!currentRun) return;
    setSubmittingReview(true);
    setActionError(null);
    try {
      const reviewerLabel = userProfile?.name ? `Approved by ${userProfile.name}.` : 'Approved by human reviewer.';
      const res = await fetch(`/api/runs/${currentRun.runId}/accept`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          comment: reviewerLabel,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        setActionError(data.error ?? 'Failed to approve dataset.');
      } else {
        setCurrentRun(data.run);
        setShowReworkForm(false);
        const st = await fetch('/api/state').then((r) => r.json());
        setRunHistory(st.runs ?? []);
      }
    } finally {
      setSubmittingReview(false);
    }
  };

  const handleReworkRun = async () => {
    if (!currentRun) return;
    if (!reviewComment.trim()) {
      setActionError('Please describe the adjustments you want before requesting rework.');
      return;
    }
    setSubmittingReview(true);
    setActionError(null);
    try {
      const res = await fetch(`/api/runs/${currentRun.runId}/rework`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          comment: reviewComment.trim(),
          targetRecordIds: selectedForRework.length > 0 ? selectedForRework : undefined,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        setActionError(data.error ?? 'Failed to start rework.');
      } else if (data.runId) {
        setReviewComment('');
        setSelectedForRework([]);
        setShowReworkForm(false);
        if (data.run) setCurrentRun(data.run);
        setActiveTab('workspace');
        connectRunStream(data.runId);
      }
    } finally {
      setSubmittingReview(false);
    }
  };

  const toggleReworkTarget = (augmentedId: string) => {
    setSelectedForRework((prev) =>
      prev.includes(augmentedId)
        ? prev.filter((id) => id !== augmentedId)
        : [...prev, augmentedId]
    );
  };

  if (!userProfile) {
    return <AuthPortal onEnterWorkspace={handleEnterWorkspace} />;
  }

  const totalSeedCount = Math.max(1, seedRecords.length || 30);
  const effectiveSeeds = Math.min(seedRowLimit, totalSeedCount);
  const targetRecords = effectiveSeeds * multiplier;
  const projectedCalls = targetRecords * 2;
  const isRunning = currentRun?.status === 'running' || currentRun?.status === 'queued';

  const activeRunDomain = currentRun?.domain;
  const primaryTextCol =
    activeRunDomain?.generatedColumns.find((c) => c.dtype === 'text')?.name ?? 'ae_narrative';
  const categoricalPreviewCols =
    activeRunDomain?.generatedColumns.filter((c) => c.dtype === 'categorical').map((c) => c.name) ??
    ['ae_severity', 'ae_outcome'];
  const seedPreviewCols = (activeRunDomain?.seedColumns ?? seedColumns)
    .filter((c) => !/(?:^|_)(?:id|uuid)$/i.test(c))
    .slice(0, 2);

  const buildSampleMetadataParts = (rec: AugmentedRecord): string[] => {
    const parts: string[] = [];
    for (const c of categoricalPreviewCols.slice(0, 2)) {
      const val = String(rec[c] ?? '').trim();
      if (val) parts.push(val);
    }
    for (const c of seedPreviewCols) {
      const val = String(rec[c] ?? '').trim();
      if (val) parts.push(val);
    }
    return parts;
  };

  const formatRunTime = (iso: string) => {
    try {
      const d = new Date(iso);
      return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    } catch {
      return '';
    }
  };

  const formatStatusLabel = (status: string) => {
    if (status === 'accepted') return '✓ Approved';
    if (status === 'awaiting_human_review') return 'Ready for Review';
    if (status === 'running' || status === 'queued') return '● Generating';
    if (status === 'rework_requested') return 'Reworked';
    return 'Stopped';
  };

  const verdictBullets = parseVerdictBullets(currentRun?.verdictRationale);

  const getSubAgentVisual = (key: 'profiler' | 'generation_runner' | 'qa_evaluator') => {
    if (key === 'profiler') {
      return { Icon: ScanSearch, bg: 'bg-[#FEF7E0]', color: 'text-[#B06000]' };
    }
    if (key === 'generation_runner') {
      return { Icon: Layers, bg: 'bg-[#E8F0FE]', color: 'text-[#1A73E8]' };
    }
    return { Icon: ShieldCheck, bg: 'bg-[#E6F4EA]', color: 'text-[#137333]' };
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#F8F9FA] text-[#202124]">
      {/* Sticky Google-Colored Header Extended Down to the Bottom Divider Line */}
      <header className="sticky top-0 z-20 border-b border-[#BDC1C6] bg-[linear-gradient(90deg,#D2E3FC_0%,#FAD2CF_34%,#FEEFC3_67%,#CEEAD6_100%)]">
        {/* Crisp 4-Color Google Top Edge */}
        <div className="grid grid-cols-4 h-1.5">
          <div className="bg-[#4285F4]" />
          <div className="bg-[#EA4335]" />
          <div className="bg-[#FBBC04]" />
          <div className="bg-[#34A853]" />
        </div>

        {/* Strict 3-Zone Top Bar Contract */}
        <div className="px-6 py-3 flex items-center justify-between gap-8">
          <a
            href="#workspace"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('workspace');
            }}
            className="inline-flex items-center gap-2.5 text-lg font-bold tracking-tight text-[#202124] whitespace-nowrap shrink-0"
          >
            <ClinSynthLogo size={32} />
            <span>ClinSynth</span>
          </a>

          <nav className="flex items-center gap-6 overflow-x-auto text-sm font-medium">
            {(
              [
                ['workspace', 'Workspace'],
                ['seed', 'Seed Data'],
                ['quality', 'Quality Summary'],
                ['records', 'Generated Records'],
                ['about', 'About'],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setActiveTab(key)}
                className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 ${
                  activeTab === key
                    ? 'border-[#174EA6] text-[#174EA6] font-bold'
                    : 'border-transparent text-[#3C4043] hover:text-[#202124]'
                }`}
              >
                {label}
              </button>
            ))}
          </nav>

          <div className="flex items-center shrink-0">
            <button
              type="button"
              disabled={startingRun || isRunning || projectedCalls > 600}
              onClick={handleStartRun}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-[#1A73E8] rounded-lg hover:bg-[#1557B0] shadow-xs disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
            >
              <Play className="w-3.5 h-3.5" />
              {isRunning ? 'Generating...' : 'Generate Records'}
            </button>
          </div>
        </div>
      </header>

      {/* Main Split Workspace */}
      <div className="flex-1 flex flex-col lg:flex-row max-w-[1440px] w-full mx-auto">
        {/* Left Configuration & Parameter Side Panel — Distinct Google-Blue Tinted Surface */}
        <aside className="w-full lg:w-[340px] shrink-0 bg-[#EAF1FB] border-b lg:border-b-0 lg:border-r border-[#BDD3F8] p-6 space-y-6">
          {/* Active Reviewer Session Card */}
          <div className="flex items-center justify-between gap-3 pb-5 border-b border-[#C6DAF8]">
            <div className="flex items-center gap-2.5 min-w-0">
              <div className="w-8 h-8 rounded-lg bg-white border border-[#C6DAF8] text-[#1A73E8] flex items-center justify-center shrink-0">
                <User className="w-4 h-4" />
              </div>
              <div className="min-w-0">
                <div className="text-xs font-semibold text-[#202124] truncate">
                  {userProfile.name}
                </div>
                <div className="text-[11px] text-[#3C4043] truncate">{userProfile.email}</div>
              </div>
            </div>
            <button
              type="button"
              onClick={handleSignOut}
              title="Sign out to Login / Sign Up screen"
              className="inline-flex items-center gap-1 px-2.5 py-1.5 text-[11px] font-medium text-[#3C4043] bg-white/80 border border-[#C6DAF8] hover:text-[#C5221F] hover:bg-[#FCE8E6] hover:border-[#F5C2C0] rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              <LogOut className="w-3.5 h-3.5" />
              Sign Out
            </button>
          </div>

          {/* Google Gemini Model Selection */}
          <div className="space-y-2.5">
            <div className="flex items-center gap-2">
              <Cpu className="w-4 h-4 text-[#1A73E8] shrink-0" />
              <h2 className="text-xs font-semibold text-[#202124]">Google Gemini Model</h2>
            </div>
            <select
              value={model}
              disabled={isRunning}
              onChange={(e) => setModel(e.target.value)}
              className="w-full px-3 py-2 text-xs bg-white border border-[#DADCE0] rounded-lg text-[#202124] focus:outline-none focus:ring-2 focus:ring-[#1A73E8]"
            >
              {availableModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
            <p className="text-[11px] text-[#5F6368] leading-relaxed">
              {availableModels.find((m) => m.id === model)?.description ??
                'Selects the Google Gemini model used to profile schemas, synthesize records, and score grounding.'}
            </p>
            {!geminiConfigured && (
              <p className="text-xs text-[#B06000]">
                ▲ GEMINI_API_KEY is not set yet. Add it in Settings &gt; Secrets to run live
                generation.
              </p>
            )}
          </div>

          {/* Batch Size & Generation Parameters with Explicit Descriptions */}
          <div className="pt-5 border-t border-[#C6DAF8] space-y-5">
            <div className="space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <SlidersHorizontal className="w-4 h-4 text-[#1A73E8] shrink-0" />
                  <h2 className="text-xs font-semibold text-[#202124]">Batch Size</h2>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={isRunning}
                    onClick={() => {
                      setSeedRowLimit(Math.min(5, totalSeedCount));
                      setMultiplier(1);
                    }}
                    className="px-2 py-0.5 text-[11px] font-semibold text-[#1A73E8] bg-white border border-[#BDD3F8] rounded hover:bg-[#D2E3FC] transition-colors whitespace-nowrap shrink-0"
                  >
                    {Math.min(5, totalSeedCount)}×1 Quick
                  </button>
                  <button
                    type="button"
                    disabled={isRunning}
                    onClick={() => {
                      setSeedRowLimit(totalSeedCount);
                      setMultiplier(3);
                    }}
                    className="px-2 py-0.5 text-[11px] font-semibold text-[#137333] bg-[#E6F4EA] border border-[#B7DFC2] rounded hover:bg-[#CEEAD6] transition-colors whitespace-nowrap shrink-0"
                  >
                    {totalSeedCount}×3 Full
                  </button>
                </div>
              </div>
              <p className="text-[11px] text-[#3C4043] leading-relaxed">
                Presets to quickly test a small validation sample or run a full multi-variant
                expansion across your seed dataset.
              </p>
            </div>

            {/* Seed Rows */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <label className="inline-flex items-center gap-1.5 font-medium text-[#202124]">
                  <Database className="w-3.5 h-3.5 text-[#B06000]" />
                  Seed Rows
                </label>
                <span className="font-mono tabular-nums font-semibold text-[#1A73E8]">
                  {effectiveSeeds} of {totalSeedCount}
                </span>
              </div>
              <input
                type="range"
                min={1}
                disabled={isRunning}
                max={totalSeedCount}
                value={effectiveSeeds}
                onChange={(e) => setSeedRowLimit(Number(e.target.value))}
                className="w-full accent-[#1A73E8]"
              />
              <p className="text-[11px] text-[#3C4043] leading-relaxed">
                Number of original rows sampled from your active seed CSV as factual grounding
                anchors.
              </p>
            </div>

            {/* Variants per Seed Row */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <label className="inline-flex items-center gap-1.5 font-medium text-[#202124]">
                  <Layers className="w-3.5 h-3.5 text-[#1A73E8]" />
                  Variants per Seed Row
                </label>
                <span className="font-mono tabular-nums font-semibold text-[#1A73E8]">
                  {multiplier}x
                </span>
              </div>
              <input
                type="number"
                min={1}
                max={10}
                disabled={isRunning}
                value={multiplier}
                onChange={(e) => setMultiplier(Math.max(1, Number(e.target.value) || 1))}
                className="w-full px-3 py-1.5 text-xs font-mono tabular-nums bg-white border border-[#BDD3F8] rounded-lg text-[#202124] focus:outline-none focus:ring-2 focus:ring-[#1A73E8]"
              />
              <p className="text-[11px] text-[#3C4043] leading-relaxed">
                Number of distinct synthetic scenario variants generated from each sampled seed row
                across variation dimensions.
              </p>
            </div>

            {/* Shuffle Seed Row Order */}
            <div className="space-y-1">
              <label className="flex items-center gap-2 text-xs font-medium text-[#202124] cursor-pointer">
                <input
                  type="checkbox"
                  disabled={isRunning}
                  checked={shuffleSeed}
                  onChange={(e) => setShuffleSeed(e.target.checked)}
                  className="rounded border-[#BDD3F8] text-[#1A73E8] focus:ring-[#1A73E8]"
                />
                <Shuffle className="w-3.5 h-3.5 text-[#137333]" />
                <span>Shuffle seed row order</span>
              </label>
              <p className="text-[11px] text-[#3C4043] leading-relaxed pl-6">
                Randomizes which rows are picked from your seed CSV instead of sampling sequentially
                from row 1.
              </p>
            </div>

            {/* Output Batch */}
            <div className="p-3.5 bg-white border border-[#BDD3F8] rounded-lg space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="inline-flex items-center gap-1.5 font-semibold text-[#202124]">
                  <FileSpreadsheet className="w-3.5 h-3.5 text-[#137333]" />
                  Output Batch
                </span>
                <span className="font-mono tabular-nums font-bold text-[#1A73E8]">
                  {targetRecords} synthetic records
                </span>
              </div>
              <p className="text-[11px] text-[#3C4043] leading-relaxed">
                Total synthetic records generated in this batch ({effectiveSeeds} seed rows ×{' '}
                {multiplier} variants), each validated and scored for grounding.
              </p>
            </div>

            {projectedCalls > 400 && projectedCalls <= 600 && (
              <label className="flex items-start gap-2 text-xs text-[#B06000] bg-[#FEF7E0] border border-[#FDE293] p-2.5 rounded-lg cursor-pointer">
                <input
                  type="checkbox"
                  disabled={isRunning}
                  checked={allowBudgetOverride}
                  onChange={(e) => setAllowBudgetOverride(e.target.checked)}
                  className="mt-0.5 rounded border-[#F9AB00] text-[#1A73E8]"
                />
                <span>Confirm extended Gemini call budget ({targetRecords} records)</span>
              </label>
            )}

            {projectedCalls > 600 && (
              <p className="text-xs text-[#C5221F]">
                ✕ Maximum batch size is 300 records per run. Reduce seed rows or variants.
              </p>
            )}
          </div>

          {/* Quantifiable Active Dataset Summary */}
          <div className="pt-5 border-t border-[#C6DAF8] space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="inline-flex items-center gap-1.5 font-semibold text-[#202124]">
                <Database className="w-3.5 h-3.5 text-[#1A73E8]" />
                Active Seed CSV
              </span>
              <button
                type="button"
                onClick={() => setActiveTab('seed')}
                className="text-[#1A73E8] hover:text-[#1557B0] font-semibold whitespace-nowrap"
              >
                Manage CSV
              </button>
            </div>
            <p className="text-xs text-[#3C4043] tabular-nums">
              {seedRecords.length} rows · {seedColumns.length} cols · {seedCompletenessPct}%
              complete · {isOriginalSeed ? 'Default seed' : 'Custom CSV'}
            </p>
          </div>

          {/* Recent Batches */}
          {runHistory.length > 0 && (
            <div className="pt-5 border-t border-[#C6DAF8] space-y-2">
              <div className="flex items-center gap-1.5">
                <History className="w-3.5 h-3.5 text-[#3C4043]" />
                <h2 className="text-xs font-semibold text-[#202124]">Recent Batches</h2>
              </div>
              <div className="space-y-1 max-h-48 overflow-y-auto">
                {runHistory.slice(0, 8).map((item) => {
                  const selected = currentRun?.runId === item.runId;
                  return (
                    <button
                      key={item.runId}
                      type="button"
                      onClick={() => handleSelectRun(item.runId)}
                      className={`w-full text-left px-3 py-2 rounded-lg text-xs transition-colors ${
                        selected
                          ? 'bg-white border border-[#1A73E8] text-[#1A73E8] font-semibold'
                          : 'bg-white/60 border border-transparent hover:bg-white text-[#202124]'
                      }`}
                    >
                      <div className="flex items-center justify-between tabular-nums">
                        <span>{item.generatedCount} records</span>
                        <span className="text-[#5F6368]">{formatRunTime(item.createdAt)}</span>
                      </div>
                      <div className="text-[11px] text-[#5F6368] mt-0.5 truncate">
                        {formatStatusLabel(item.status)}
                        {item.domainTitle ? ` · ${item.domainTitle}` : ''}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </aside>

        {/* Main Content Viewport */}
        <main className="flex-1 p-6 lg:p-8 space-y-6 min-w-0">
          {actionError && (
            <div className="p-4 bg-[#FCE8E6] border border-[#F5C2C0] rounded-xl text-xs text-[#C5221F] flex items-center justify-between gap-4">
              <span>✕ {actionError}</span>
              <button
                type="button"
                onClick={() => setActionError(null)}
                className="font-semibold underline whitespace-nowrap"
              >
                Dismiss
              </button>
            </div>
          )}

          {activeTab === 'about' && (
            <AboutPlatform
              isSignedIn={true}
              onPrimaryAction={() => setActiveTab('workspace')}
            />
          )}

          {activeTab === 'workspace' && (
            <div className="space-y-6">
              {/* Empty Welcome State */}
              {!currentRun && (
                <section className="bg-white border border-[#DADCE0] rounded-xl p-10 text-center">
                  <div className="flex items-center justify-center mx-auto mb-4">
                    <ClinSynthLogo size={48} />
                  </div>
                  <h1
                    className="text-xl font-bold text-[#202124]"
                    style={{ textWrap: 'balance' }}
                  >
                    ClinSynth
                  </h1>
                  <p className="text-sm text-[#5F6368] mt-2 max-w-xl mx-auto leading-relaxed">
                    {isOriginalSeed
                      ? 'Synthesize structured, medically coherent adverse-event records from the built-in 30-row clinical seed dataset—or upload any custom CSV for automatic schema-adaptive augmentation.'
                      : `Your custom CSV (${seedRecords.length} rows, ${seedColumns.length} columns, ${seedCompletenessPct}% completeness) is loaded. Google Gemini agents will infer domain fields, synthesize grounded variants, and validate quality automatically.`}
                  </p>
                  <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
                    <button
                      type="button"
                      onClick={handleStartRun}
                      className="inline-flex items-center gap-2 px-5 py-2.5 text-xs font-semibold text-white bg-[#1A73E8] rounded-lg hover:bg-[#1557B0] transition-colors whitespace-nowrap shrink-0"
                    >
                      <Play className="w-3.5 h-3.5" />
                      Generate {targetRecords} Synthetic Records
                    </button>
                    <button
                      type="button"
                      onClick={() => setActiveTab('seed')}
                      className="inline-flex items-center gap-2 px-4 py-2.5 text-xs font-medium text-[#202124] bg-white border border-[#DADCE0] rounded-lg hover:bg-[#F8F9FA] transition-colors whitespace-nowrap shrink-0"
                    >
                      <Upload className="w-3.5 h-3.5 text-[#1A73E8]" />
                      Upload Custom CSV
                    </button>
                    <button
                      type="button"
                      onClick={() => setActiveTab('about')}
                      className="inline-flex items-center gap-2 px-4 py-2.5 text-xs font-medium text-[#1A73E8] bg-[#E8F0FE] rounded-lg hover:bg-[#D2E3FC] transition-colors whitespace-nowrap shrink-0"
                    >
                      <BookOpen className="w-3.5 h-3.5" />
                      About Platform
                    </button>
                  </div>
                </section>
              )}

              {/* Focused Live Execution Card (Shown while running) */}
              {currentRun && isRunning && (
                <section className="bg-white border border-[#DADCE0] rounded-xl p-6 space-y-6">
                  <div className="flex flex-wrap items-center justify-between gap-4">
                    <div className="flex items-start gap-3">
                      <div className="w-10 h-10 rounded-lg bg-[#E8F0FE] text-[#1A73E8] flex items-center justify-center shrink-0">
                        <Network className="w-5 h-5" />
                      </div>
                      <div>
                        <div className="text-xs font-semibold text-[#1A73E8]">
                          ● Live Google Gemini Multi-Agent Execution
                        </div>
                        <h1 className="text-lg font-bold text-[#202124] mt-0.5">
                          {currentRun.progress?.headline ?? 'Generating synthetic records'}
                        </h1>
                        <p className="text-xs text-[#5F6368] mt-0.5 tabular-nums">
                          {currentRun.progress?.detail ?? 'Processing batch...'}
                        </p>
                      </div>
                    </div>
                    <div className="text-2xl font-bold font-mono tabular-nums text-[#1A73E8]">
                      {currentRun.progress?.percent ?? 10}%
                    </div>
                  </div>

                  {/* Google Blue Progress Bar */}
                  <div className="h-2 w-full bg-[#E8F0FE] rounded-full overflow-hidden">
                    <div
                      className="h-full bg-[#1A73E8] transition-all duration-200"
                      style={{ width: `${currentRun.progress?.percent ?? 10}%` }}
                    />
                  </div>

                  {/* Essential 3 Specialist Sub-Agents with Dedicated Agent Icons */}
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-3 border-t border-[#DADCE0]">
                    {(['profiler', 'generation_runner', 'qa_evaluator'] as const).map((key) => {
                      const agent = currentRun.subAgents[key];
                      const { Icon, bg, color } = getSubAgentVisual(key);
                      return (
                        <div key={key} className="flex items-start gap-3">
                          <div
                            className={`w-8 h-8 rounded-lg ${bg} ${color} flex items-center justify-center shrink-0`}
                          >
                            <Icon className="w-4 h-4" />
                          </div>
                          <div className="space-y-0.5 min-w-0 flex-1">
                            <div className="flex items-center justify-between gap-2 text-xs">
                              <span className="font-semibold text-[#202124] truncate">
                                {agent.title}
                              </span>
                              <span className="font-mono text-[11px] shrink-0">
                                {agent.status === 'running' && (
                                  <span className="text-[#1A73E8]">● Active</span>
                                )}
                                {agent.status === 'completed' && (
                                  <span className="text-[#137333]">✓ Done</span>
                                )}
                                {agent.status === 'idle' && (
                                  <span className="text-[#9AA0A6]">Waiting</span>
                                )}
                                {agent.status === 'failed' && (
                                  <span className="text-[#C5221F]">✕ Stopped</span>
                                )}
                              </span>
                            </div>
                            <p className="text-xs text-[#5F6368] truncate">{agent.summaryText}</p>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </section>
              )}

              {/* Live Multi-Agent Workflow & Call Trace Graph */}
              <WorkflowGraph run={currentRun} />

              {/* Failed or Refused State */}
              {currentRun &&
                !isRunning &&
                (currentRun.status === 'failed' || currentRun.status === 'refused_budget') && (
                  <section className="bg-white border border-[#F5C2C0] rounded-xl p-6 space-y-3">
                    <div className="text-xs font-semibold text-[#C5221F]">
                      ✕ {currentRun.verdict ?? 'Generation Stopped'}
                    </div>
                    <p className="text-sm text-[#202124]">
                      {currentRun.errorMessage ??
                        currentRun.verdictRationale ??
                        'Unable to complete the Gemini generation request.'}
                    </p>
                  </section>
                )}

              {/* Outcome, Bulleted Supervisor Verdict & Human Review Card */}
              {currentRun && !isRunning && currentRun.records.length > 0 && (
                <>
                  <section className="bg-white border border-[#DADCE0] rounded-xl p-6 space-y-6">
                    <div className="flex flex-wrap items-start justify-between gap-4">
                      <div className="flex items-start gap-3">
                        <div className="w-10 h-10 rounded-lg bg-[#E8F0FE] text-[#1A73E8] flex items-center justify-center shrink-0">
                          <Network className="w-5 h-5" />
                        </div>
                        <div>
                          <div className="text-xs font-medium text-[#5F6368]">
                            {currentRun.status === 'accepted' ? (
                              <span className="text-[#137333] font-semibold">
                                ✓ Approved Dataset
                              </span>
                            ) : (
                              <span className="text-[#1A73E8] font-semibold">
                                {currentRun.verdict ?? 'Ready for Review'}
                              </span>
                            )}
                            {' · '}
                            <span>{currentRun.config.model}</span>
                            {activeRunDomain && (
                              <>
                                {' · '}
                                <span className="font-mono text-[#3C4043]">
                                  {activeRunDomain.seedColumns.length} seed cols → +
                                  {activeRunDomain.generatedColumns.length} synthetic cols
                                </span>
                              </>
                            )}
                          </div>
                          <h1 className="text-lg font-bold text-[#202124] mt-0.5">
                            {activeRunDomain?.title ?? 'Synthetic Augmentation Summary'}
                          </h1>
                        </div>
                      </div>

                      <div className="flex flex-wrap items-center gap-2.5">
                        {currentRun.status !== 'accepted' && (
                          <button
                            type="button"
                            disabled={submittingReview}
                            onClick={handleAcceptRun}
                            className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold text-white bg-[#1E8E3E] rounded-lg hover:bg-[#137333] disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
                          >
                            <Check className="w-3.5 h-3.5" />
                            Approve Dataset
                          </button>
                        )}

                        <button
                          type="button"
                          onClick={() => setShowReworkForm((prev) => !prev)}
                          className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-[#202124] bg-white border border-[#DADCE0] rounded-lg hover:bg-[#F8F9FA] transition-colors whitespace-nowrap shrink-0"
                        >
                          <RotateCcw className="w-3.5 h-3.5 text-[#B06000]" />
                          Request Rework
                        </button>

                        <a
                          href={`/api/runs/${currentRun.runId}/download/${
                            currentRun.status === 'accepted' ? 'approved' : 'generated'
                          }`}
                          className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold text-[#1A73E8] bg-[#E8F0FE] rounded-lg hover:bg-[#D2E3FC] transition-colors whitespace-nowrap shrink-0"
                        >
                          <Download className="w-3.5 h-3.5" />
                          {currentRun.status === 'accepted'
                            ? 'Download Approved CSV'
                            : 'Download CSV'}
                        </a>
                      </div>
                    </div>

                    {/* 4 Essential Outcome Metrics */}
                    {currentRun.qualityReport && (
                      <div className="grid grid-cols-2 md:grid-cols-4 divide-y md:divide-y-0 md:divide-x divide-[#DADCE0] border border-[#DADCE0] rounded-lg">
                        <div className="p-4">
                          <div className="text-xs text-[#5F6368]">Records Generated</div>
                          <div className="mt-1 text-xl font-bold font-mono tabular-nums text-[#202124]">
                            {currentRun.records.length}
                          </div>
                        </div>
                        <div className="p-4">
                          <div className="text-xs text-[#5F6368]">Validation Pass Rate</div>
                          <div className="mt-1 text-xl font-bold font-mono tabular-nums text-[#137333]">
                            {(currentRun.qualityReport.validation.rulePassRate * 100).toFixed(0)}%
                          </div>
                        </div>
                        <div className="p-4">
                          <div className="text-xs text-[#5F6368]">Seed Grounding</div>
                          <div className="mt-1 text-xl font-bold font-mono tabular-nums text-[#1A73E8]">
                            {currentRun.qualityReport.judge?.meanGroundingScore?.toFixed(2) ?? '—'}
                            <span className="text-xs font-normal text-[#5F6368] ml-1">/ 5</span>
                          </div>
                        </div>
                        <div className="p-4">
                          <div className="text-xs text-[#5F6368]">Narrative Diversity</div>
                          <div className="mt-1 text-xl font-bold font-mono tabular-nums text-[#B06000]">
                            {(
                              currentRun.qualityReport.diversity.meanPairwiseJaccardDistance * 100
                            ).toFixed(0)}
                            %
                          </div>
                        </div>
                      </div>
                    )}

                    {/* Agent Supervisor Verdict (Formatted strictly as Bullet Points) */}
                    {verdictBullets.length > 0 && (
                      <div className="pt-4 border-t border-[#DADCE0] space-y-2.5">
                        <div className="flex items-center gap-2">
                          <ShieldCheck className="w-4 h-4 text-[#1A73E8] shrink-0" />
                          <h2 className="text-xs font-bold text-[#202124]">
                            Agent Supervisor Verdict ({currentRun.verdict ?? 'Ready for Review'})
                          </h2>
                        </div>
                        <ul className="list-disc pl-5 space-y-1.5 text-sm text-[#3C4043] leading-relaxed marker:text-[#1A73E8]">
                          {verdictBullets.map((item, idx) => (
                            <li key={idx}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {/* On-Demand Rework Drawer */}
                    {showReworkForm && (
                      <div className="p-4 bg-[#F8F9FA] border border-[#DADCE0] rounded-lg space-y-3">
                        <div className="text-xs font-semibold text-[#202124]">
                          Describe Rework Instructions
                        </div>
                        <textarea
                          rows={2}
                          value={reviewComment}
                          onChange={(e) => setReviewComment(e.target.value)}
                          placeholder="Example: Make synthesized narratives more concise and clearly state the recommended follow-up action..."
                          className="w-full px-3 py-2 text-xs bg-white border border-[#DADCE0] rounded-lg text-[#202124] placeholder:text-[#9AA0A6] focus:outline-none focus:ring-2 focus:ring-[#1A73E8]"
                        />
                        <div className="flex items-center justify-between gap-3">
                          <span className="text-xs text-[#5F6368]">
                            {selectedForRework.length > 0
                              ? `${selectedForRework.length} specific record(s) selected in Generated Records`
                              : 'Applies targeted refinement across the current batch'}
                          </span>
                          <button
                            type="button"
                            disabled={submittingReview}
                            onClick={handleReworkRun}
                            className="px-4 py-1.5 text-xs font-semibold text-white bg-[#1A73E8] rounded-lg hover:bg-[#1557B0] disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
                          >
                            Run Rework
                          </button>
                        </div>
                      </div>
                    )}
                  </section>

                  {/* Sample Preview of Generated Records */}
                  <section className="bg-white border border-[#DADCE0] rounded-xl">
                    <div className="px-6 py-4 border-b border-[#DADCE0] flex items-center justify-between gap-4">
                      <div className="flex items-center gap-2">
                        <FileSpreadsheet className="w-4 h-4 text-[#1A73E8]" />
                        <h2 className="text-sm font-semibold text-[#202124]">
                          Sample Generated Synthetic Narratives
                        </h2>
                      </div>
                      <button
                        type="button"
                        onClick={() => setActiveTab('records')}
                        className="inline-flex items-center gap-1 text-xs font-semibold text-[#1A73E8] hover:text-[#1557B0] whitespace-nowrap"
                      >
                        View all {currentRun.records.length} records
                        <ArrowRight className="w-3.5 h-3.5" />
                      </button>
                    </div>

                    <div className="divide-y divide-[#DADCE0]">
                      {currentRun.records.slice(0, 4).map((rec) => {
                        const metaParts = buildSampleMetadataParts(rec);
                        const narrativeText = String(rec[primaryTextCol] ?? '');
                        return (
                          <div key={rec.augmented_id} className="p-5 space-y-2">
                            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#5F6368]">
                              <div>
                                <span className="font-mono font-medium text-[#202124]">
                                  {rec.augmented_id}
                                </span>
                                {' · '}
                                <span className="font-mono text-[#5F6368]">
                                  {rec.seed_record_id}
                                </span>
                                {metaParts.map((part, idx) => (
                                  <React.Fragment key={idx}>
                                    {' · '}
                                    <span
                                      className={
                                        idx === 0 ? 'font-medium text-[#1A73E8] capitalize' : ''
                                      }
                                    >
                                      {part}
                                    </span>
                                  </React.Fragment>
                                ))}
                              </div>
                              <div className="font-mono tabular-nums">
                                {rec.validation_status === 'pass' ? (
                                  <span className="text-[#137333]">✓ Passed</span>
                                ) : (
                                  <span className="text-[#B06000]">▲ {rec.validation_status}</span>
                                )}
                                {rec.judge_grounding_score
                                  ? ` · ${rec.judge_grounding_score}/5 grounding`
                                  : ''}
                              </div>
                            </div>
                            <p className="text-sm text-[#3C4043] leading-relaxed">
                              {narrativeText}
                            </p>
                          </div>
                        );
                      })}
                    </div>
                  </section>
                </>
              )}
            </div>
          )}

          {activeTab === 'seed' && (
            <SeedManager
              seedRecords={seedRecords}
              seedColumns={seedColumns}
              isOriginalSeed={isOriginalSeed}
              onSeedUpdated={loadSeed}
            />
          )}

          {activeTab === 'quality' && (
            <QualityDashboard run={currentRun} onStartQuickRun={handleStartRun} />
          )}

          {activeTab === 'records' && (
            <RecordsExplorer
              run={currentRun}
              selectedForRework={selectedForRework}
              onToggleReworkRecord={toggleReworkTarget}
            />
          )}
        </main>
      </div>
    </div>
  );
}
