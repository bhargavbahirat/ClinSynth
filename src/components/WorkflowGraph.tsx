import React, { useState } from 'react';
import { Code2, Download, GitFork } from 'lucide-react';
import { RunState } from '../shared/types';

interface WorkflowGraphProps {
  run: RunState | null;
}

export const WorkflowGraph: React.FC<WorkflowGraphProps> = ({ run }) => {
  const [viewMode, setViewMode] = useState<'diagram' | 'dot'>('diagram');

  const profiler = run?.subAgents.profiler;
  const generator = run?.subAgents.generation_runner;
  const qa = run?.subAgents.qa_evaluator;

  const profilerStatus = profiler?.status ?? 'idle';
  const genStatus = generator?.status ?? 'idle';
  const qaStatus = qa?.status ?? 'idle';

  const totalDelegations =
    (profiler?.callsExecuted ?? 0) +
    (generator?.callsExecuted ?? 0) +
    (qa?.callsExecuted ?? 0);
  const totalGeminiCalls = run?.budget.totalCalls ?? 0;

  const supActive = run?.status === 'running' || run?.status === 'queued';
  const hasRefinement = (run?.refinementIterationsCompleted ?? 0) > 0;

  const nodeStroke = (status: string, defaultAccent: string, isSupervisor = false) => {
    if (isSupervisor) {
      if (supActive) return '#1A73E8';
      if (run?.status === 'accepted' || run?.status === 'awaiting_human_review') return '#34A853';
      if (run?.status === 'failed' || run?.status === 'refused_budget') return '#EA4335';
      return defaultAccent;
    }
    if (status === 'running') return '#1A73E8';
    if (status === 'completed') return '#34A853';
    if (status === 'failed') return '#EA4335';
    return defaultAccent;
  };

  const nodeFill = (status: string, isSupervisor = false) => {
    if (isSupervisor && supActive) return '#E8F0FE';
    if (status === 'running') return '#E8F0FE';
    if (status === 'completed') return '#FFFFFF';
    if (status === 'failed') return '#FCE8E6';
    return '#FFFFFF';
  };

  const statusLabel = (status: string) => {
    if (status === 'running') return '● Active';
    if (status === 'completed') return '✓ Done';
    if (status === 'failed') return '✕ Failed';
    return '○ Idle';
  };

  return (
    <section className="bg-white border border-[#DADCE0] rounded-xl p-6">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-[#DADCE0]">
        <div className="flex items-start gap-3">
          <div className="w-9 h-9 rounded-lg bg-[#E8F0FE] text-[#1A73E8] flex items-center justify-center shrink-0">
            <GitFork className="w-4 h-4" />
          </div>
          <div>
            <h2 className="text-base font-semibold text-[#202124]">
              Multi-Agent Workflow &amp; Call Trace Graph
            </h2>
            <p className="text-xs text-[#5F6368] mt-0.5 font-mono tabular-nums">
              {totalDelegations} inter-agent task call(s) · {totalGeminiCalls} Gemini API call(s)
            </p>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <div className="flex items-center gap-1 p-1 bg-[#F1F3F4] rounded-lg">
            <button
              type="button"
              onClick={() => setViewMode('diagram')}
              className={`inline-flex items-center gap-1.5 px-3 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                viewMode === 'diagram'
                  ? 'bg-white text-[#1A73E8] font-semibold shadow-xs'
                  : 'text-[#5F6368] hover:text-[#202124]'
              }`}
            >
              <GitFork className="w-3.5 h-3.5" />
              Flow Graph
            </button>
            <button
              type="button"
              onClick={() => setViewMode('dot')}
              className={`inline-flex items-center gap-1.5 px-3 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                viewMode === 'dot'
                  ? 'bg-white text-[#1A73E8] font-semibold shadow-xs'
                  : 'text-[#5F6368] hover:text-[#202124]'
              }`}
            >
              <Code2 className="w-3.5 h-3.5" />
              Graphviz DOT
            </button>
          </div>

          {run && (
            <a
              href={`/api/runs/${run.runId}/download/dot`}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#202124] bg-white border border-[#DADCE0] rounded-lg hover:bg-[#F8F9FA] transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5 text-[#1A73E8]" />
              Export .dot
            </a>
          )}
        </div>
      </div>

      {viewMode === 'diagram' ? (
        <div className="pt-5 overflow-x-auto">
          <svg
            viewBox="0 0 920 274"
            className="w-full min-w-[720px] h-auto"
            role="img"
            aria-label="Agentic Medical Synthetic Data Generation multi-agent call flow graph"
          >
            <defs>
              <marker
                id="arrow-google-neutral"
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#5F6368" />
              </marker>
              <marker
                id="arrow-google-blue"
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#1A73E8" />
              </marker>
              <marker
                id="arrow-google-yellow"
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#F9AB00" />
              </marker>
              <marker
                id="arrow-google-green"
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#34A853" />
              </marker>
            </defs>

            {/* Edge: Supervisor -> Seed Profiler */}
            <path
              d="M 218 112 C 266 112, 266 49, 320 49"
              fill="none"
              stroke={profilerStatus === 'running' ? '#1A73E8' : '#5F6368'}
              strokeWidth={profilerStatus === 'running' ? '2' : '1.5'}
              markerEnd={
                profilerStatus === 'running'
                  ? 'url(#arrow-google-blue)'
                  : 'url(#arrow-google-neutral)'
              }
            />
            <text
              x="236"
              y="67"
              fontSize="10"
              fill="#5F6368"
              fontFamily="IBM Plex Mono, monospace"
            >
              {profiler?.callsExecuted ?? 0} call(s)
            </text>

            {/* Edge: Supervisor -> Record Generator */}
            <path
              d="M 218 137 L 320 137"
              fill="none"
              stroke={genStatus === 'running' ? '#1A73E8' : '#5F6368'}
              strokeWidth={genStatus === 'running' ? '2' : '1.5'}
              markerEnd={
                genStatus === 'running'
                  ? 'url(#arrow-google-blue)'
                  : 'url(#arrow-google-neutral)'
              }
            />
            <text
              x="238"
              y="129"
              fontSize="10"
              fill="#5F6368"
              fontFamily="IBM Plex Mono, monospace"
            >
              {generator?.callsExecuted ?? 0} call(s)
            </text>

            {/* Edge: Supervisor -> QA & Grounding Reviewer */}
            <path
              d="M 218 162 C 266 162, 266 225, 320 225"
              fill="none"
              stroke={qaStatus === 'running' ? '#1A73E8' : '#5F6368'}
              strokeWidth={qaStatus === 'running' ? '2' : '1.5'}
              markerEnd={
                qaStatus === 'running'
                  ? 'url(#arrow-google-blue)'
                  : 'url(#arrow-google-neutral)'
              }
            />
            <text
              x="236"
              y="209"
              fontSize="10"
              fill="#5F6368"
              fontFamily="IBM Plex Mono, monospace"
            >
              {qa?.callsExecuted ?? 0} call(s)
            </text>

            {/* Data Handoff: Record Generator -> QA & Grounding Reviewer */}
            <path
              d="M 446 171 L 446 191"
              fill="none"
              stroke="#9AA0A6"
              strokeDasharray="3 3"
              strokeWidth="1.5"
              markerEnd="url(#arrow-google-neutral)"
            />

            {/* Refinement Loop: QA & Grounding Reviewer -> Record Generator */}
            <path
              d="M 572 225 C 636 225, 636 137, 572 137"
              fill="none"
              stroke={hasRefinement ? '#F9AB00' : '#DADCE0'}
              strokeWidth={hasRefinement ? '2' : '1.25'}
              strokeDasharray={hasRefinement ? undefined : '4 3'}
              markerEnd="url(#arrow-google-yellow)"
            />
            <text
              x="626"
              y="184"
              fill="#B06000"
              fontSize="10"
              fontFamily="IBM Plex Mono, monospace"
            >
              refine ({run?.refinementIterationsCompleted ?? 0}/2)
            </text>

            {/* Edges to Human Review Gate */}
            <path
              d="M 572 137 L 708 137"
              fill="none"
              stroke="#5F6368"
              strokeWidth="1.5"
              markerEnd="url(#arrow-google-neutral)"
            />
            <path
              d="M 572 225 C 654 225, 654 154, 708 154"
              fill="none"
              stroke="#34A853"
              strokeWidth="1.35"
              markerEnd="url(#arrow-google-green)"
            />

            {/* Node 1: Supervisor Agent (Google Blue Icon) */}
            <g transform="translate(14, 91)">
              <rect
                width="204"
                height="92"
                rx="8"
                fill={nodeFill('', true)}
                stroke={nodeStroke('', '#4285F4', true)}
                strokeWidth="1.75"
              />
              {/* Google Blue Agent Icon Box */}
              <rect x="12" y="11" width="20" height="20" rx="5" fill="#E8F0FE" />
              <circle cx="22" cy="17" r="2.2" fill="#1A73E8" />
              <circle cx="17.5" cy="25" r="2" fill="#1A73E8" />
              <circle cx="26.5" cy="25" r="2" fill="#1A73E8" />
              <path
                d="M 22 19 L 18.5 23.5 M 22 19 L 25.5 23.5"
                stroke="#1A73E8"
                strokeWidth="1.4"
              />
              <text x="39" y="25" fontSize="12" fontWeight="600" fill="#202124">
                Supervisor Agent
              </text>
              <text
                x="14"
                y="46"
                fontSize="10"
                fill="#3C4043"
                fontFamily="IBM Plex Mono, monospace"
              >
                delegations: {totalDelegations}
              </text>
              <text
                x="14"
                y="62"
                fontSize="10"
                fill="#5F6368"
                fontFamily="IBM Plex Mono, monospace"
              >
                gemini calls: {run?.budget.orchestrationCalls ?? 0}
              </text>
              <text
                x="14"
                y="78"
                fontSize="10"
                fill="#1A73E8"
                fontFamily="IBM Plex Mono, monospace"
              >
                {supActive
                  ? '● orchestrating'
                  : run
                  ? `✓ ${run.status === 'accepted' ? 'approved' : 'verdict ready'}`
                  : '○ ready'}
              </text>
            </g>

            {/* Node 2: Seed Profiler (Google Yellow Icon) */}
            <g transform="translate(320, 16)">
              <rect
                width="252"
                height="68"
                rx="8"
                fill={nodeFill(profilerStatus)}
                stroke={nodeStroke(profilerStatus, '#FBBC04')}
                strokeWidth="1.5"
              />
              <rect x="12" y="10" width="20" height="20" rx="5" fill="#FEF7E0" />
              <circle
                cx="21"
                cy="19"
                r="4.2"
                fill="none"
                stroke="#B06000"
                strokeWidth="1.6"
              />
              <path d="M 24.2 22.2 L 27.5 25.5" stroke="#B06000" strokeWidth="1.6" strokeLinecap="round" />
              <text x="39" y="24" fontSize="12" fontWeight="600" fill="#202124">
                Seed Profiler
              </text>
              <text
                x="176"
                y="24"
                fontSize="10"
                fill="#3C4043"
                fontFamily="IBM Plex Mono, monospace"
              >
                {statusLabel(profilerStatus)}
              </text>
              <text
                x="14"
                y="43"
                fontSize="10"
                fill="#3C4043"
                fontFamily="IBM Plex Mono, monospace"
              >
                agent calls: {profiler?.callsExecuted ?? 0}
                {(profiler?.llmCallsExecuted ?? 0) > 0
                  ? ` · gemini: ${profiler?.llmCallsExecuted}`
                  : ` · ${profiler?.durationMs ?? 0}ms`}
              </text>
              <text
                x="14"
                y="58"
                fontSize="10"
                fill="#5F6368"
                fontFamily="IBM Plex Mono, monospace"
              >
                {run?.seedRowCount ?? 0} seed rows · {run?.domain?.seedColumns.length ?? 0} cols
              </text>
            </g>

            {/* Node 3: Record Generator (Google Blue Layers Icon) */}
            <g transform="translate(320, 103)">
              <rect
                width="252"
                height="68"
                rx="8"
                fill={nodeFill(genStatus)}
                stroke={nodeStroke(genStatus, '#4285F4')}
                strokeWidth="1.5"
              />
              <rect x="12" y="10" width="20" height="20" rx="5" fill="#E8F0FE" />
              <path
                d="M 22 14 L 27.5 17 L 22 20 L 16.5 17 Z"
                fill="none"
                stroke="#1A73E8"
                strokeWidth="1.4"
                strokeLinejoin="round"
              />
              <path
                d="M 16.5 21 L 22 24 L 27.5 21"
                fill="none"
                stroke="#1A73E8"
                strokeWidth="1.4"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <text x="39" y="24" fontSize="12" fontWeight="600" fill="#202124">
                Record Generator
              </text>
              <text
                x="176"
                y="24"
                fontSize="10"
                fill="#3C4043"
                fontFamily="IBM Plex Mono, monospace"
              >
                {statusLabel(genStatus)}
              </text>
              <text
                x="14"
                y="43"
                fontSize="10"
                fill="#3C4043"
                fontFamily="IBM Plex Mono, monospace"
              >
                agent calls: {generator?.callsExecuted ?? 0} · gemini:{' '}
                {generator?.llmCallsExecuted ?? 0}
              </text>
              <text
                x="14"
                y="58"
                fontSize="10"
                fill="#5F6368"
                fontFamily="IBM Plex Mono, monospace"
              >
                {run?.records.length ?? 0} records · {generator?.durationMs ?? 0}ms
              </text>
            </g>

            {/* Node 4: QA & Grounding Reviewer (Google Green Shield Icon) */}
            <g transform="translate(320, 190)">
              <rect
                width="252"
                height="68"
                rx="8"
                fill={nodeFill(qaStatus)}
                stroke={nodeStroke(qaStatus, '#34A853')}
                strokeWidth="1.5"
              />
              <rect x="12" y="10" width="20" height="20" rx="5" fill="#E6F4EA" />
              <path
                d="M 22 13.8 L 27 15.8 V 19.8 C 27 23 24.8 25.4 22 26.4 C 19.2 25.4 17 23 17 19.8 V 15.8 Z"
                fill="none"
                stroke="#137333"
                strokeWidth="1.4"
                strokeLinejoin="round"
              />
              <path
                d="M 19.8 20.1 L 21.4 21.7 L 24.4 18.5"
                fill="none"
                stroke="#137333"
                strokeWidth="1.4"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <text x="39" y="24" fontSize="11.5" fontWeight="600" fill="#202124">
                QA &amp; Grounding Reviewer
              </text>
              <text
                x="184"
                y="24"
                fontSize="10"
                fill="#3C4043"
                fontFamily="IBM Plex Mono, monospace"
              >
                {statusLabel(qaStatus)}
              </text>
              <text
                x="14"
                y="43"
                fontSize="10"
                fill="#3C4043"
                fontFamily="IBM Plex Mono, monospace"
              >
                agent calls: {qa?.callsExecuted ?? 0} · gemini: {qa?.llmCallsExecuted ?? 0}
              </text>
              <text
                x="14"
                y="58"
                fontSize="10"
                fill="#5F6368"
                fontFamily="IBM Plex Mono, monospace"
              >
                {run?.flaggedRows.length ?? 0} flagged · {qa?.durationMs ?? 0}ms
              </text>
            </g>

            {/* Node 5: Human Review Gate (Google Red / Green Check Icon) */}
            <g transform="translate(708, 91)">
              <rect
                width="198"
                height="92"
                rx="8"
                fill={run?.status === 'accepted' ? '#E6F4EA' : '#FFFFFF'}
                stroke={run?.status === 'accepted' ? '#34A853' : '#EA4335'}
                strokeWidth="1.5"
              />
              <rect
                x="12"
                y="11"
                width="20"
                height="20"
                rx="5"
                fill={run?.status === 'accepted' ? '#CEEAD6' : '#FCE8E6'}
              />
              <circle
                cx="21"
                cy="18"
                r="2.6"
                fill="none"
                stroke={run?.status === 'accepted' ? '#137333' : '#C5221F'}
                strokeWidth="1.4"
              />
              <path
                d="M 16.8 25.5 C 17.6 23.2 24.4 23.2 25.2 25.5"
                fill="none"
                stroke={run?.status === 'accepted' ? '#137333' : '#C5221F'}
                strokeWidth="1.4"
                strokeLinecap="round"
              />
              <text x="39" y="25" fontSize="12" fontWeight="600" fill="#202124">
                Human Review Gate
              </text>
              <text
                x="14"
                y="46"
                fontSize="10"
                fill="#3C4043"
                fontFamily="IBM Plex Mono, monospace"
              >
                {run?.records.length ?? 0} records ready
              </text>
              <text
                x="14"
                y="62"
                fontSize="10"
                fill="#5F6368"
                fontFamily="IBM Plex Mono, monospace"
              >
                total calls: {totalGeminiCalls}
              </text>
              <text
                x="14"
                y="78"
                fontSize="10"
                fill={run?.status === 'accepted' ? '#137333' : '#C5221F'}
                fontFamily="IBM Plex Mono, monospace"
              >
                {run?.status === 'accepted'
                  ? '✓ Approved CSV'
                  : run?.status === 'awaiting_human_review'
                  ? '● Ready for decision'
                  : '○ Pending'}
              </text>
            </g>
          </svg>
        </div>
      ) : (
        <pre className="mt-4 p-4 bg-[#202124] text-[#F8F9FA] rounded-lg text-xs font-mono overflow-x-auto leading-relaxed">
          {run?.dotGraph ||
            'digraph AgenticClinicalAugmentation {\n  // Start a generation run to trace live inter-agent calls\n}'}
        </pre>
      )}
    </section>
  );
};
