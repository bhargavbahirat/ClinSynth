import React, { useEffect, useMemo, useState } from 'react';
import { ChevronDown, ChevronRight, Download, FileSpreadsheet, Search } from 'lucide-react';
import { AugmentedRecord, RunState } from '../shared/types';

interface RecordsExplorerProps {
  run: RunState | null;
  selectedForRework: string[];
  onToggleReworkRecord: (augmentedId: string) => void;
}

const KNOWN_LABELS: Record<string, string> = {
  record_id: 'Participant ID',
  trial_arm: 'Trial Arm',
  age_band: 'Age Band',
  sex: 'Sex',
  primary_comorbidity: 'Comorbidity',
  adverse_event_term: 'Adverse Event',
  ae_severity: 'Severity',
  ae_narrative: 'Clinical Case Narrative',
  ae_outcome: 'Outcome',
  ae_action_taken: 'Study-Drug Action',
};

function formatFieldLabel(col: string): string {
  if (KNOWN_LABELS[col]) return KNOWN_LABELS[col];
  return col
    .replace(/[_-]+/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export const RecordsExplorer: React.FC<RecordsExplorerProps> = ({
  run,
  selectedForRework,
  onToggleReworkRecord,
}) => {
  const [searchQuery, setSearchQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState<'all' | 'pass' | 'warn' | 'fail'>('all');
  const [categoryFilter, setCategoryFilter] = useState<string>('all');
  const [expandedId, setExpandedId] = useState<string | null>(null);

  useEffect(() => {
    setCategoryFilter('all');
    setExpandedId(null);
  }, [run?.runId]);

  const records = run?.records ?? [];
  const domain = run?.domain;

  const primaryTextCol = useMemo(() => {
    return (
      domain?.generatedColumns.find((c) => c.dtype === 'text')?.name ?? 'ae_narrative'
    );
  }, [domain]);

  const categoricalCols = useMemo(() => {
    if (domain?.generatedColumns) {
      return domain.generatedColumns.filter((c) => c.dtype === 'categorical');
    }
    return [];
  }, [domain]);

  const primaryFilterSpec = categoricalCols[0] ?? null;

  const keySeedCols = useMemo(() => {
    const cols = domain?.seedColumns ?? [];
    if (cols.includes('adverse_event_term')) {
      return ['adverse_event_term'];
    }
    const nonId = cols.filter((c) => !/(?:^|_)(?:id|uuid)$/i.test(c));
    return (nonId.length > 0 ? nonId : cols).slice(0, 2);
  }, [domain]);

  const filteredRecords = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return records.filter((rec) => {
      if (statusFilter !== 'all' && rec.validation_status !== statusFilter) return false;
      if (
        primaryFilterSpec &&
        categoryFilter !== 'all' &&
        String(rec[primaryFilterSpec.name] ?? '').toLowerCase() !== categoryFilter.toLowerCase()
      ) {
        return false;
      }

      if (!q) return true;
      return Object.values(rec).some(
        (v) => v !== null && v !== undefined && String(v).toLowerCase().includes(q)
      );
    });
  }, [records, searchQuery, statusFilter, primaryFilterSpec, categoryFilter]);

  const renderValidationText = (rec: AugmentedRecord) => {
    if (rec.validation_status === 'pass') {
      return <span className="text-[#137333] font-medium">✓ Passed</span>;
    }
    if (rec.validation_status === 'warn') {
      return <span className="text-[#B06000] font-medium">▲ Warning</span>;
    }
    return <span className="text-[#C5221F] font-medium">✕ Needs Review</span>;
  };

  if (!run || records.length === 0) {
    return (
      <div className="bg-white border border-[#DADCE0] rounded-xl p-10 text-center">
        <div className="w-11 h-11 rounded-lg bg-[#E8F0FE] text-[#1A73E8] flex items-center justify-center mx-auto mb-3">
          <FileSpreadsheet className="w-5 h-5" />
        </div>
        <h2 className="text-lg font-semibold text-[#202124]">No Generated Records Yet</h2>
        <p className="text-sm text-[#5F6368] mt-2 max-w-md mx-auto">
          Click &ldquo;Generate Records&rdquo; to synthesize domain-grounded augmented records from
          your active seed dataset.
        </p>
      </div>
    );
  }

  const totalTableColumns = 6 + keySeedCols.length + categoricalCols.length;
  const filterOptions = (primaryFilterSpec?.allowedValues ?? []).slice(0, 5);

  return (
    <section className="bg-white border border-[#DADCE0] rounded-xl">
      {/* Header */}
      <div className="p-5 border-b border-[#DADCE0] flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-start gap-3">
          <div className="w-9 h-9 rounded-lg bg-[#E8F0FE] text-[#1A73E8] flex items-center justify-center shrink-0">
            <FileSpreadsheet className="w-4 h-4" />
          </div>
          <div>
            <h2 className="text-base font-semibold text-[#202124]">
              Generated Synthetic Records
            </h2>
            <p className="text-xs text-[#5F6368] mt-0.5 tabular-nums">
              Showing {filteredRecords.length} of {records.length} records
              {domain?.title ? ` · ${domain.title}` : ''}
              {selectedForRework.length > 0 &&
                ` · ${selectedForRework.length} selected for rework`}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <a
            href={`/api/runs/${run.runId}/download/generated`}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium text-[#202124] bg-white border border-[#DADCE0] rounded-lg hover:bg-[#F8F9FA] transition-colors whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5 text-[#1A73E8]" />
            Download CSV
          </a>

          {run.status === 'accepted' && (
            <a
              href={`/api/runs/${run.runId}/download/approved`}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-semibold text-white bg-[#1E8E3E] rounded-lg hover:bg-[#137333] transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" />
              Download Approved CSV
            </a>
          )}
        </div>
      </div>

      {/* Search & Filters */}
      <div className="px-5 py-3.5 border-b border-[#DADCE0] bg-[#F8F9FA] flex flex-wrap items-center justify-between gap-3">
        <div className="relative flex-1 min-w-[220px] max-w-md">
          <Search className="w-4 h-4 text-[#5F6368] absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search across seed attributes, generated fields, or narratives..."
            className="w-full pl-9 pr-3 py-1.5 text-xs bg-white border border-[#DADCE0] rounded-lg text-[#202124] placeholder:text-[#9AA0A6] focus:outline-none focus:ring-2 focus:ring-[#1A73E8]"
          />
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1 p-1 bg-[#E8EAED] rounded-lg">
            {(
              [
                ['all', 'All'],
                ['pass', 'Passed'],
                ['warn', 'Warning'],
                ['fail', 'Flagged'],
              ] as const
            ).map(([st, label]) => (
              <button
                key={st}
                type="button"
                onClick={() => setStatusFilter(st)}
                className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  statusFilter === st
                    ? 'bg-white text-[#1A73E8] font-semibold shadow-xs'
                    : 'text-[#5F6368] hover:text-[#202124]'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {primaryFilterSpec && filterOptions.length > 0 && (
            <div className="flex items-center gap-1 p-1 bg-[#E8EAED] rounded-lg overflow-x-auto">
              <button
                type="button"
                onClick={() => setCategoryFilter('all')}
                className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  categoryFilter === 'all'
                    ? 'bg-white text-[#1A73E8] font-semibold shadow-xs'
                    : 'text-[#5F6368] hover:text-[#202124]'
                }`}
              >
                All {formatFieldLabel(primaryFilterSpec.name)}
              </button>
              {filterOptions.map((opt) => (
                <button
                  key={opt}
                  type="button"
                  onClick={() => setCategoryFilter(opt)}
                  className={`px-2.5 py-1 text-xs font-medium rounded-md capitalize transition-colors whitespace-nowrap shrink-0 ${
                    categoryFilter === opt
                      ? 'bg-white text-[#1A73E8] font-semibold shadow-xs'
                      : 'text-[#5F6368] hover:text-[#202124]'
                  }`}
                >
                  {opt}
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Table */}
      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse text-xs">
          <thead>
            <tr className="border-b border-[#DADCE0] text-[#5F6368] bg-[#F8F9FA]">
              <th className="py-2.5 pl-4 pr-2 font-medium w-8" title="Select for rework">
                Rework
              </th>
              <th className="py-2.5 px-2 font-medium w-8"></th>
              <th className="py-2.5 px-3 font-medium whitespace-nowrap">Record ID</th>
              <th className="py-2.5 px-3 font-medium whitespace-nowrap">Seed ID</th>
              {keySeedCols.map((col) => (
                <th key={col} className="py-2.5 px-3 font-medium whitespace-nowrap">
                  {formatFieldLabel(col)}
                </th>
              ))}
              {categoricalCols.map((spec) => (
                <th key={spec.name} className="py-2.5 px-3 font-medium whitespace-nowrap">
                  {formatFieldLabel(spec.name)}
                </th>
              ))}
              <th className="py-2.5 px-3 font-medium whitespace-nowrap">Quality Check</th>
              <th className="py-2.5 pl-3 pr-5 font-medium text-right whitespace-nowrap">
                Grounding
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#DADCE0]">
            {filteredRecords.map((rec) => {
              const isExpanded = expandedId === rec.augmented_id;
              const isTargeted = selectedForRework.includes(rec.augmented_id);
              const narrativeValue = String(rec[primaryTextCol] ?? '');

              return (
                <React.Fragment key={rec.augmented_id}>
                  <tr
                    onClick={() => setExpandedId(isExpanded ? null : rec.augmented_id)}
                    className="hover:bg-[#F8F9FA] cursor-pointer transition-colors"
                  >
                    <td
                      className="py-2.5 pl-4 pr-2"
                      onClick={(e) => {
                        e.stopPropagation();
                      }}
                    >
                      <input
                        type="checkbox"
                        checked={isTargeted}
                        onChange={() => onToggleReworkRecord(rec.augmented_id)}
                        aria-label={`Select ${rec.augmented_id} for rework`}
                        className="rounded border-[#DADCE0] text-[#1A73E8] focus:ring-[#1A73E8]"
                      />
                    </td>
                    <td className="py-2.5 px-2 text-[#5F6368]">
                      {isExpanded ? (
                        <ChevronDown className="w-3.5 h-3.5" />
                      ) : (
                        <ChevronRight className="w-3.5 h-3.5" />
                      )}
                    </td>
                    <td className="py-2.5 px-3 font-mono font-medium text-[#202124] whitespace-nowrap">
                      {rec.augmented_id}
                    </td>
                    <td className="py-2.5 px-3 font-mono text-[#5F6368] whitespace-nowrap">
                      {rec.seed_record_id}
                    </td>
                    {keySeedCols.map((col) => (
                      <td
                        key={col}
                        className="py-2.5 px-3 font-medium text-[#202124] max-w-[220px] truncate"
                      >
                        {String(rec[col] ?? '—')}
                      </td>
                    ))}
                    {categoricalCols.map((spec) => (
                      <td
                        key={spec.name}
                        className="py-2.5 px-3 capitalize text-[#3C4043] whitespace-nowrap"
                      >
                        {String(rec[spec.name] ?? '—')}
                      </td>
                    ))}
                    <td className="py-2.5 px-3 whitespace-nowrap">{renderValidationText(rec)}</td>
                    <td className="py-2.5 pl-3 pr-5 text-right font-mono tabular-nums text-[#202124] whitespace-nowrap">
                      {rec.judge_grounding_score !== null &&
                      rec.judge_grounding_score !== undefined
                        ? `${rec.judge_grounding_score}/5`
                        : '—'}
                    </td>
                  </tr>

                  {isExpanded && (
                    <tr className="bg-[#F8F9FA]">
                      <td colSpan={totalTableColumns} className="px-6 py-4">
                        <div className="space-y-3 max-w-4xl">
                          <div>
                            <div className="text-xs font-semibold text-[#202124]">
                              {formatFieldLabel(primaryTextCol)}
                            </div>
                            <p className="mt-1 text-sm text-[#202124] leading-relaxed">
                              {narrativeValue || '—'}
                            </p>
                          </div>

                          <div className="pt-2 border-t border-[#DADCE0] grid grid-cols-1 md:grid-cols-2 gap-2.5 text-xs text-[#5F6368]">
                            <div>
                              <span className="font-medium text-[#202124]">
                                Source Seed Attributes:{' '}
                              </span>
                              {(domain?.seedColumns ?? [])
                                .map((col) => `${formatFieldLabel(col)}: ${String(rec[col] ?? '—')}`)
                                .join(' · ')}
                            </div>
                            <div>
                              <span className="font-medium text-[#202124]">
                                Variation Scenario:{' '}
                              </span>
                              {rec.generation_variant}
                            </div>
                            {rec.judge_rationale && (
                              <div className="md:col-span-2">
                                <span className="font-medium text-[#202124]">QA Review Note: </span>
                                {rec.judge_rationale}
                              </div>
                            )}
                          </div>
                        </div>
                      </td>
                    </tr>
                  )}
                </React.Fragment>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
};
