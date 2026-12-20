import React from 'react';
import {
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  Database,
  FileSpreadsheet,
  Layers,
  Network,
  ScanSearch,
  ShieldCheck,
  SlidersHorizontal,
  Upload,
  UserCheck,
} from 'lucide-react';
import { ClinSynthLogo } from './ClinSynthLogo';

interface AboutPlatformProps {
  isSignedIn: boolean;
  onPrimaryAction: () => void;
  onBackToAuth?: () => void;
}

export const AboutPlatform: React.FC<AboutPlatformProps> = ({
  isSignedIn,
  onPrimaryAction,
  onBackToAuth,
}) => {
  const agents = [
    {
      number: '01',
      name: 'Supervisor Agent',
      role: 'Workflow Orchestrator & Final Verdict Lead',
      description:
        'Coordinates task delegation across specialist sub-agents, enforces Gemini API call budgets, manages targeted refinement loops, and summarizes final dataset readiness in structured bullet points.',
      icon: Network,
      iconBg: 'bg-[#E8F0FE]',
      iconColor: 'text-[#1A73E8]',
      accentText: 'text-[#1A73E8]',
    },
    {
      number: '02',
      name: 'Seed Profiler Agent',
      role: 'Schema-Agnostic Dataset Inspector',
      description:
        'Profiles any uploaded medical, clinical, or custom tabular CSV dataset, quantifies row and column completeness, and designs domain-appropriate variation dimensions and complementary synthetic fields.',
      icon: ScanSearch,
      iconBg: 'bg-[#FEF7E0]',
      iconColor: 'text-[#B06000]',
      accentText: 'text-[#B06000]',
    },
    {
      number: '03',
      name: 'Record Generator Agent',
      role: 'Grounded Multi-Variant Synthesizer',
      description:
        'Expands each sampled seed record across distinct scenario variants using Google Gemini structured JSON synthesis—preserving seed lineage without copy-pasting raw seed values.',
      icon: Layers,
      iconBg: 'bg-[#E8F0FE]',
      iconColor: 'text-[#1A73E8]',
      accentText: 'text-[#1A73E8]',
    },
    {
      number: '04',
      name: 'QA & Grounding Reviewer',
      role: 'Rule Validator, Diversity & LLM Judge',
      description:
        'Runs deterministic validation checks, trigram Jaccard diversity analysis, and 1–5 Gemini Judge semantic grounding evaluations, flagging weak rows for automatic critique-driven regeneration.',
      icon: ShieldCheck,
      iconBg: 'bg-[#E6F4EA]',
      iconColor: 'text-[#137333]',
      accentText: 'text-[#137333]',
    },
    {
      number: '05',
      name: 'Human Review Gate',
      role: 'Reviewer Approval & Targeted Rework',
      description:
        'Presents quality metrics, call trace graphs, and synthesized narratives so human reviewers can approve verified CSV exports or request targeted rework with custom instructions.',
      icon: UserCheck,
      iconBg: 'bg-[#FCE8E6]',
      iconColor: 'text-[#C5221F]',
      accentText: 'text-[#C5221F]',
    },
  ];

  const workflowSteps = [
    {
      step: '01. Upload Any Seed CSV',
      detail:
        'Start with the built-in 30-row fictional clinical dataset or upload your own CSV with any column structure. Instant quantitative metrics summarize row counts, column types, and cell completeness.',
      icon: Upload,
      color: 'text-[#1A73E8]',
      bg: 'bg-[#E8F0FE]',
    },
    {
      step: '02. Configure Batch Parameters',
      detail:
        'Choose your Google Gemini model, select how many seed rows to sample, set variants per seed row, and optionally shuffle sampling order before launching the multi-agent pipeline.',
      icon: SlidersHorizontal,
      color: 'text-[#B06000]',
      bg: 'bg-[#FEF7E0]',
    },
    {
      step: '03. Inspect Graph, Review & Export',
      detail:
        'Trace real-time inter-agent calls on the workflow graph, review the bulleted Supervisor Verdict and grounding scores, and download clean generated or approved CSV datasets.',
      icon: FileSpreadsheet,
      color: 'text-[#137333]',
      bg: 'bg-[#E6F4EA]',
    },
  ];

  return (
    <div className="max-w-5xl mx-auto space-y-8 pb-10">
      {/* Top Google 4-Color Accent Card */}
      <section className="bg-white border border-[#DADCE0] rounded-xl overflow-hidden">
        <div className="grid grid-cols-4 h-1.5">
          <div className="bg-[#4285F4]" />
          <div className="bg-[#EA4335]" />
          <div className="bg-[#FBBC04]" />
          <div className="bg-[#34A853]" />
        </div>

        <div className="p-8 lg:p-10 space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="text-xs font-medium text-[#5F6368]">
              Platform Overview · Powered by Google Gemini Multi-Agent Architecture
            </div>
            {!isSignedIn && onBackToAuth && (
              <button
                type="button"
                onClick={onBackToAuth}
                className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#1A73E8] hover:text-[#1557B0] transition-colors whitespace-nowrap shrink-0"
              >
                <ArrowLeft className="w-3.5 h-3.5" />
                Back to Sign In / Sign Up
              </button>
            )}
          </div>

          <div className="space-y-3 max-w-3xl">
            <div className="flex items-center gap-3">
              <ClinSynthLogo size={40} />
              <h1
                className="text-2xl lg:text-3xl font-bold tracking-tight text-[#202124]"
                style={{ textWrap: 'balance' }}
              >
                ClinSynth
              </h1>
            </div>
            <p className="text-sm lg:text-base text-[#5F6368] leading-relaxed">
              <strong>ClinSynth</strong> is an end-to-end Google Gemini multi-agent platform
              engineered to expand small clinical, biomedical, and custom tabular seed datasets into
              diverse, schema-validated synthetic records—complete with automated grounding
              evaluation, self-refinement loops, and human sign-off.
            </p>
          </div>

          <div className="grid grid-cols-2 md:grid-cols-4 divide-y md:divide-y-0 md:divide-x divide-[#DADCE0] border border-[#DADCE0] rounded-lg">
            <div className="p-4">
              <div className="text-xs text-[#5F6368]">Agent Topology</div>
              <div className="mt-1 text-lg font-bold font-mono tabular-nums text-[#202124]">
                4 Agents + Gate
              </div>
            </div>
            <div className="p-4">
              <div className="text-xs text-[#5F6368]">CSV Schema Support</div>
              <div className="mt-1 text-lg font-bold font-mono tabular-nums text-[#1A73E8]">
                Any CSV Schema
              </div>
            </div>
            <div className="p-4">
              <div className="text-xs text-[#5F6368]">Grounding Verification</div>
              <div className="mt-1 text-lg font-bold font-mono tabular-nums text-[#137333]">
                1–5 Gemini Judge
              </div>
            </div>
            <div className="p-4">
              <div className="text-xs text-[#5F6368]">Auto-Refinement Cap</div>
              <div className="mt-1 text-lg font-bold font-mono tabular-nums text-[#B06000]">
                Up to 2 Loops
              </div>
            </div>
          </div>

          <div className="pt-1 flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={onPrimaryAction}
              className="inline-flex items-center gap-2 px-5 py-2.5 text-xs font-semibold text-white bg-[#1A73E8] rounded-lg hover:bg-[#1557B0] transition-colors whitespace-nowrap shrink-0"
            >
              {isSignedIn ? 'Open Generation Workspace' : 'Continue to Login / Sign Up'}
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </section>

      {/* How the 3-Step Workflow Operates */}
      <section className="bg-white border border-[#DADCE0] rounded-xl p-8 space-y-6">
        <div>
          <h2 className="text-lg font-bold text-[#202124]">How the Platform Works</h2>
          <p className="text-xs text-[#5F6368] mt-1">
            Three structured stages take your seed dataset from raw CSV rows to verified synthetic
            records
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {workflowSteps.map((item) => {
            const Icon = item.icon;
            return (
              <div key={item.step} className="space-y-3">
                <div
                  className={`w-10 h-10 rounded-lg ${item.bg} ${item.color} flex items-center justify-center`}
                >
                  <Icon className="w-5 h-5" />
                </div>
                <h3 className="text-sm font-semibold text-[#202124]">{item.step}</h3>
                <p className="text-xs text-[#5F6368] leading-relaxed">{item.detail}</p>
              </div>
            );
          })}
        </div>
      </section>

      {/* Dedicated Specialist Agents & Responsibilities */}
      <section className="bg-white border border-[#DADCE0] rounded-xl p-8 space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-lg font-bold text-[#202124]">
              Multi-Agent Pipeline &amp; Quality Safeguards
            </h2>
            <p className="text-xs text-[#5F6368] mt-1">
              Each agent executes authorized domain tools with zero raw copy-pasting of seed records
            </p>
          </div>
          <div className="inline-flex items-center gap-1.5 text-xs text-[#137333] font-medium">
            <CheckCircle2 className="w-4 h-4" />
            Anti-Copy-Paste Grounding Active
          </div>
        </div>

        <div className="divide-y divide-[#DADCE0]">
          {agents.map((agent) => {
            const Icon = agent.icon;
            return (
              <div
                key={agent.name}
                className="py-5 first:pt-1 last:pb-1 flex flex-col sm:flex-row sm:items-start gap-4"
              >
                <div
                  className={`w-10 h-10 rounded-lg ${agent.iconBg} ${agent.iconColor} flex items-center justify-center shrink-0`}
                >
                  <Icon className="w-5 h-5" />
                </div>
                <div className="space-y-1 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className={`text-xs font-mono font-semibold ${agent.accentText}`}>
                      {agent.number}.
                    </span>
                    <h3 className="text-sm font-bold text-[#202124]">{agent.name}</h3>
                    <span className="text-xs text-[#5F6368]">· {agent.role}</span>
                  </div>
                  <p className="text-xs text-[#5F6368] leading-relaxed">{agent.description}</p>
                </div>
              </div>
            );
          })}
        </div>

        <div className="pt-4 border-t border-[#DADCE0] flex flex-wrap items-center justify-between gap-4 text-xs text-[#5F6368]">
          <div className="inline-flex items-center gap-2">
            <Database className="w-4 h-4 text-[#1A73E8]" />
            <span>
              Includes a fictional 30-row medical adverse-event seed dataset plus universal custom
              CSV upload support.
            </span>
          </div>
          <button
            type="button"
            onClick={onPrimaryAction}
            className="inline-flex items-center gap-1.5 font-semibold text-[#1A73E8] hover:text-[#1557B0] whitespace-nowrap"
          >
            {isSignedIn ? 'Go to Workspace' : 'Proceed to Sign In'}
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </section>
    </div>
  );
};
