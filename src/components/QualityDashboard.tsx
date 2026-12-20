import React from 'react';
import { BarChart3, CheckCircle2, Layers, Play, ScanSearch, ShieldCheck } from 'lucide-react';
import { RunState } from '../shared/types';

interface QualityDashboardProps {
  run: RunState | null;
  onStartQuickRun: () => void;
}

const KNOWN_FIELD_LABELS: Record<string, string> = {
  ae_severity: 'Adverse Event Severity',
  ae_narrative: 'Clinical Narrative',
  ae_outcome: 'Clinical Outcome',
  ae_action_taken: 'Study-Drug Action',
  severity_profile: 'Severity Profile',
  event_onset: 'Onset Timing',
  reporting_style: 'Reporting Style',
};

function formatFieldLabel(col: string): string {
  if (KNOWN_FIELD_LABELS[col]) return KNOWN_FIELD_LABELS[col];
  return col
    .replace(/[_-]+/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export const QualityDashboard: React.FC<QualityDashboardProps> = ({
  run,
  onStartQuickRun,
}) => {
  const report = run?.qualityReport;

  if (!run || !report) {
    return (
      <div className="bg-white border border-[#DADCE0] rounded-xl p-10 text-center">
        <div className="w-11 h-11 rounded-lg bg-[#E6F4EA] text-[#137333] flex items-center justify-center mx-auto mb-3">
          <ShieldCheck className="w-5 h-5" />
        </div>
        <h2 className="text-lg font-semibold text-[#202124]">
          No Quality Summary Available Yet
        </h2>
        <p className="text-sm text-[#5F6368] mt-2 max-w-md mx-auto">
          Generate a batch of synthetic records to view validation rates, seed grounding scores,
          narrative diversity, and generated field distributions.
        </p>
        <button
          type="button"
          onClick={onStartQuickRun}
          className="mt-5 inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-[#1A73E8] rounded-lg hover:bg-[#1557B0] transition-colors whitespace-nowrap shrink-0"
        >
          <Play className="w-3.5 h-3.5" />
          Generate Records
        </button>
      </div>
    );
  }

  const { validation, duplicates, diversity, distributions, variationCoverage, judge } = report;

  return (
    <div className="space-y-6">
      {/* Inferred / Active Domain Schema Context */}
      {run.domain && (
        <section className="bg-white border border-[#DADCE0] rounded-xl p-5 flex flex-wrap items-start justify-between gap-4">
          <div className="flex items-start gap-3 max-w-3xl">
            <div className="w-9 h-9 rounded-lg bg-[#FEF7E0] text-[#B06000] flex items-center justify-center shrink-0">
              <ScanSearch className="w-4 h-4" />
            </div>
            <div className="space-y-1">
              <div className="text-xs text-[#5F6368]">
                Active Augmentation Schema ·{' '}
                <span className="font-mono text-[#202124]">{run.domain.name}</span>
              </div>
              <h2 className="text-base font-semibold text-[#202124]">{run.domain.title}</h2>
              <p className="text-xs text-[#5F6368] leading-relaxed">{run.domain.description}</p>
            </div>
          </div>
          <div className="text-xs text-[#1A73E8] font-mono font-medium tabular-nums">
            {run.domain.seedColumns.length} seed cols → +{run.domain.generatedColumns.length}{' '}
            synthetic cols
          </div>
        </section>
      )}

      {/* Core Quality Metrics */}
      <section className="bg-white border border-[#DADCE0] rounded-xl divide-y md:divide-y-0 md:divide-x divide-[#DADCE0] grid grid-cols-2 md:grid-cols-4">
        <div className="p-5">
          <div className="text-xs text-[#5F6368]">Validation Pass Rate</div>
          <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-[#137333]">
            {(validation.rulePassRate * 100).toFixed(1)}%
          </div>
          <div className="mt-1 text-xs text-[#5F6368] tabular-nums">
            {validation.passCount} passed · {validation.warnCount} warnings ·{' '}
            {validation.failCount} flagged
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs text-[#5F6368]">Seed Grounding Score</div>
          <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-[#1A73E8]">
            {judge?.meanGroundingScore !== null && judge?.meanGroundingScore !== undefined
              ? judge.meanGroundingScore.toFixed(2)
              : '—'}
            <span className="text-xs font-normal text-[#5F6368] ml-1">/ 5.00</span>
          </div>
          <div className="mt-1 text-xs text-[#5F6368] tabular-nums">
            Coherence:{' '}
            {judge?.meanQualityScore !== null && judge?.meanQualityScore !== undefined
              ? `${judge.meanQualityScore.toFixed(2)} / 5.00`
              : '—'}
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs text-[#5F6368]">Narrative Diversity</div>
          <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-[#202124]">
            {(diversity.meanPairwiseJaccardDistance * 100).toFixed(0)}%
          </div>
          <div className="mt-1 text-xs text-[#5F6368] tabular-nums">
            {duplicates.exactDuplicateCount} exact duplicates
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs text-[#5F6368]">Scenario Coverage</div>
          <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-[#B06000]">
            {variationCoverage.uniqueVariantsObserved} / {variationCoverage.totalPossibleVariants}
          </div>
          <div className="mt-1 text-xs text-[#5F6368] tabular-nums">
            {report.effectiveMultiplier}x expansion ({report.generatedRowCount} records)
          </div>
        </div>
      </section>

      {/* Field Checks & Distributions */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="bg-white border border-[#DADCE0] rounded-xl p-6">
          <div className="flex items-center gap-2.5">
            <CheckCircle2 className="w-4 h-4 text-[#137333] shrink-0" />
            <h3 className="text-base font-semibold text-[#202124]">Field Quality Checks</h3>
          </div>
          <p className="text-xs text-[#5F6368] mt-1">
            Compliance across generated categorical fields, text synthesis length, and seed grounding
          </p>

          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-[#DADCE0] text-[#5F6368]">
                  <th className="py-2.5 pr-4 font-medium">Generated Field</th>
                  <th className="py-2.5 px-3 font-medium text-right">Passed</th>
                  <th className="py-2.5 px-3 font-medium text-right">Warnings</th>
                  <th className="py-2.5 pl-3 font-medium text-right">Failed</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F1F3F4] tabular-nums">
                {Object.entries(validation.fieldBreakdown).map(([col, counts]) => (
                  <tr key={col} className="hover:bg-[#F8F9FA]">
                    <td className="py-2.5 pr-4 font-medium text-[#202124]">
                      {formatFieldLabel(col)}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono text-[#137333]">
                      {counts.pass}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono text-[#B06000]">
                      {counts.warn}
                    </td>
                    <td className="py-2.5 pl-3 text-right font-mono text-[#C5221F]">
                      {counts.fail}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {run.refinementIterationsCompleted > 0 && (
            <div className="mt-5 pt-4 border-t border-[#DADCE0] text-xs text-[#5F6368]">
              <span className="font-semibold text-[#202124]">Automatic QA Refinement: </span>
              Completed {run.refinementIterationsCompleted} refinement pass(es) to resolve flagged
              records automatically.
            </div>
          )}
        </section>

        <section className="bg-white border border-[#DADCE0] rounded-xl p-6">
          <div className="flex items-center gap-2.5">
            <BarChart3 className="w-4 h-4 text-[#1A73E8] shrink-0" />
            <h3 className="text-base font-semibold text-[#202124]">
              Generated Field Distributions
            </h3>
          </div>
          <p className="text-xs text-[#5F6368] mt-1">
            Breakdown of synthesized categorical attributes across the generated batch
          </p>

          <div className="mt-4 space-y-5">
            {Object.entries(distributions.generatedDistributions).map(([col, dist]) => (
              <div key={col}>
                <div className="text-xs font-medium text-[#202124] mb-2">
                  {formatFieldLabel(col)}
                </div>
                <div className="space-y-2">
                  {Object.entries(dist)
                    .sort((a, b) => b[1] - a[1])
                    .map(([category, pct]) => (
                      <div key={category} className="space-y-1">
                        <div className="flex items-center justify-between text-xs">
                          <span className="text-[#3C4043] capitalize">{category}</span>
                          <span className="font-mono tabular-nums text-[#5F6368]">
                            {pct.toFixed(1)}%
                          </span>
                        </div>
                        <div className="h-1.5 bg-[#F1F3F4] rounded-sm overflow-hidden">
                          <div
                            className="h-full bg-[#1A73E8] rounded-sm"
                            style={{ width: `${Math.min(100, pct)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>

      {/* Variation Scenarios */}
      <section className="bg-white border border-[#DADCE0] rounded-xl p-6">
        <div className="flex items-center gap-2.5">
          <Layers className="w-4 h-4 text-[#B06000] shrink-0" />
          <h3 className="text-base font-semibold text-[#202124]">Variation Scenario Balance</h3>
        </div>
        <p className="text-xs text-[#5F6368] mt-1">
          Distribution across sampled domain variation dimensions
        </p>

        <div className="mt-4 grid grid-cols-1 md:grid-cols-3 gap-6">
          {Object.entries(variationCoverage.dimensionCoverage).map(([dim, counts], idx) => {
            const total = Object.values(counts).reduce((a, b) => a + b, 0) || 1;
            const barColor =
              idx % 3 === 0
                ? 'bg-[#4285F4]'
                : idx % 3 === 1
                ? 'bg-[#34A853]'
                : 'bg-[#FBBC04]';
            return (
              <div key={dim} className="space-y-2">
                <div className="text-xs font-semibold text-[#202124]">
                  {formatFieldLabel(dim)}
                </div>
                {Object.entries(counts).map(([label, count]) => {
                  const pct = (count / total) * 100;
                  return (
                    <div key={label} className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <span className="text-[#3C4043]">{label}</span>
                        <span className="font-mono tabular-nums text-[#5F6368]">{count}</span>
                      </div>
                      <div className="h-1.5 bg-[#F1F3F4] rounded-sm overflow-hidden">
                        <div
                          className={`h-full ${barColor} rounded-sm`}
                          style={{ width: `${Math.min(100, pct)}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
};
