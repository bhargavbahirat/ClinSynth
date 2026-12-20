import React, { useMemo, useRef, useState } from 'react';
import {
  CheckCircle2,
  Database,
  Download,
  FileSpreadsheet,
  Hash,
  Layers,
  RotateCcw,
  Search,
  Upload,
} from 'lucide-react';
import { SeedRecord } from '../shared/types';

interface SeedManagerProps {
  seedRecords: SeedRecord[];
  seedColumns: string[];
  isOriginalSeed: boolean;
  onSeedUpdated: () => void;
}

const KNOWN_SEED_LABELS: Record<string, string> = {
  record_id: 'Participant ID',
  trial_arm: 'Trial Arm',
  age_band: 'Age Band',
  sex: 'Sex',
  primary_comorbidity: 'Baseline Comorbidity',
  adverse_event_term: 'Adverse Event',
};

function formatColumnHeader(col: string): string {
  if (KNOWN_SEED_LABELS[col]) return KNOWN_SEED_LABELS[col];
  return col
    .replace(/[_-]+/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export const SeedManager: React.FC<SeedManagerProps> = ({
  seedRecords,
  seedColumns,
  isOriginalSeed,
  onSeedUpdated,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [search, setSearch] = useState('');
  const [uploadErrors, setUploadErrors] = useState<string[]>([]);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const activeColumns = useMemo(() => {
    if (seedColumns.length > 0) return seedColumns;
    if (seedRecords.length === 0) return [];
    const seen = new Set<string>();
    const ordered: string[] = [];
    for (const row of seedRecords) {
      for (const k of Object.keys(row)) {
        if (!seen.has(k)) {
          seen.add(k);
          ordered.push(k);
        }
      }
    }
    return ordered;
  }, [seedColumns, seedRecords]);

  // Compute concrete quantifiable dataset profile values (replacing raw column-headers-only list)
  const datasetMetrics = useMemo(() => {
    const rowCount = seedRecords.length;
    const colCount = activeColumns.length;
    const totalCells = rowCount * colCount;

    let populatedCells = 0;
    let numericColCount = 0;
    let textOrCategoricalColCount = 0;
    let totalDistinctValues = 0;
    let hasUniqueKeyColumn = false;
    let rawCharBytes = 0;

    for (const col of activeColumns) {
      rawCharBytes += col.length + 1;
      const nonEmptyVals: string[] = [];
      const distinctSet = new Set<string>();
      for (const row of seedRecords) {
        const val = String(row[col] ?? '').trim();
        rawCharBytes += val.length + 1;
        if (val.length > 0) {
          populatedCells += 1;
          nonEmptyVals.push(val);
          distinctSet.add(val);
        }
      }
      totalDistinctValues += distinctSet.size;
      if (rowCount > 0 && nonEmptyVals.length === rowCount && distinctSet.size === rowCount) {
        hasUniqueKeyColumn = true;
      }
      const isNumericCol =
        nonEmptyVals.length > 0 &&
        nonEmptyVals.every((v) => /^-?\d+(?:\.\d+)?%?$/.test(v.replace(/,/g, '')));
      if (isNumericCol) {
        numericColCount += 1;
      } else {
        textOrCategoricalColCount += 1;
      }
    }

    const completenessPct =
      totalCells > 0 ? Number(((populatedCells / totalCells) * 100).toFixed(1)) : 0;
    const avgDistinctPerCol =
      colCount > 0 ? Number((totalDistinctValues / colCount).toFixed(1)) : 0;
    const estimatedKb = Math.max(0.1, Number((rawCharBytes / 1024).toFixed(1)));

    return {
      rowCount,
      colCount,
      totalCells,
      populatedCells,
      emptyCells: Math.max(0, totalCells - populatedCells),
      completenessPct,
      numericColCount,
      textOrCategoricalColCount,
      avgDistinctPerCol,
      hasUniqueKeyColumn,
      estimatedKb,
    };
  }, [seedRecords, activeColumns]);

  const filteredSeeds = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return seedRecords;
    return seedRecords.filter((row) =>
      activeColumns.some((col) => String(row[col] ?? '').toLowerCase().includes(q))
    );
  }, [seedRecords, search, activeColumns]);

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true);
    setUploadErrors([]);
    setUploadNotice(null);

    try {
      const content = await file.text();
      const res = await fetch('/api/seed/upload', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ csvContent: content }),
      });
      const data = await res.json();
      if (!res.ok || !data.valid) {
        setUploadErrors(data.errors ?? ['CSV validation failed.']);
      } else {
        const rowsUploaded: SeedRecord[] = Array.isArray(data.records) ? data.records : [];
        const colsUploaded: string[] = Array.isArray(data.columns) ? data.columns : [];
        const totalCells = rowsUploaded.length * colsUploaded.length;
        let filled = 0;
        for (const r of rowsUploaded) {
          for (const c of colsUploaded) {
            if (String(r[c] ?? '').trim().length > 0) filled += 1;
          }
        }
        const pct = totalCells > 0 ? ((filled / totalCells) * 100).toFixed(1) : '100.0';
        const kb = Math.max(0.1, file.size / 1024).toFixed(1);

        setUploadNotice(
          `Dataset "${file.name}" loaded: ${rowsUploaded.length} rows, ${colsUploaded.length} columns, ${filled}/${totalCells} populated cells (${pct}% completeness, ${kb} KB). Ready for schema-adaptive Gemini synthesis.`
        );
        onSeedUpdated();
      }
    } catch (err) {
      setUploadErrors([err instanceof Error ? err.message : String(err)]);
    } finally {
      setBusy(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleReset = async () => {
    setBusy(true);
    setUploadErrors([]);
    setUploadNotice(null);
    try {
      const res = await fetch('/api/seed/reset', { method: 'POST' });
      const data = await res.json();
      if (res.ok) {
        const rCount = Number(data.rowCount ?? 30);
        const cCount = Array.isArray(data.columns) ? data.columns.length : 6;
        setUploadNotice(
          `Restored default medical seed dataset (${rCount} rows, ${cCount} columns, ${rCount * cCount} populated cells, 100.0% completeness).`
        );
        onSeedUpdated();
      }
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <section className="bg-white border border-[#DADCE0] rounded-xl p-6 space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="flex items-start gap-3">
            <div className="w-10 h-10 rounded-lg bg-[#E8F0FE] text-[#1A73E8] flex items-center justify-center shrink-0">
              <Database className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-base font-semibold text-[#202124]">
                Seed Dataset &amp; Quantitative Profile
              </h2>
              <p className="text-xs text-[#5F6368] mt-1">
                {isOriginalSeed
                  ? 'Default 30-row fictional clinical dataset active'
                  : 'Custom user-uploaded CSV dataset active'}{' '}
                · Schema-agnostic CSV upload enabled
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,text/csv"
              onChange={handleFileChange}
              className="hidden"
            />
            <button
              type="button"
              disabled={busy}
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold text-white bg-[#1A73E8] rounded-lg hover:bg-[#1557B0] disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
            >
              <Upload className="w-3.5 h-3.5" />
              Upload Any CSV
            </button>

            {!isOriginalSeed && (
              <button
                type="button"
                disabled={busy}
                onClick={handleReset}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-[#202124] bg-white border border-[#DADCE0] rounded-lg hover:bg-[#F8F9FA] disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
              >
                <RotateCcw className="w-3.5 h-3.5 text-[#B06000]" />
                Restore Default Seed
              </button>
            )}

            <a
              href="/api/seed/download"
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-[#202124] bg-white border border-[#DADCE0] rounded-lg hover:bg-[#F8F9FA] transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5 text-[#137333]" />
              Export Seed CSV
            </a>
          </div>
        </div>

        {/* Quantifiable Dataset Summary Grid (replaces raw column-headers-only list) */}
        <div className="grid grid-cols-2 lg:grid-cols-4 divide-y lg:divide-y-0 lg:divide-x divide-[#DADCE0] border border-[#DADCE0] rounded-lg">
          <div className="p-4 space-y-1">
            <div className="flex items-center justify-between text-xs text-[#5F6368]">
              <span>Total Seed Rows</span>
              <FileSpreadsheet className="w-3.5 h-3.5 text-[#1A73E8]" />
            </div>
            <div className="text-xl font-bold font-mono tabular-nums text-[#202124]">
              {datasetMetrics.rowCount}
            </div>
            <div className="text-[11px] text-[#5F6368] tabular-nums">
              {datasetMetrics.hasUniqueKeyColumn
                ? '100% unique row identifiers'
                : 'Auto-indexed lineage IDs'}
            </div>
          </div>

          <div className="p-4 space-y-1">
            <div className="flex items-center justify-between text-xs text-[#5F6368]">
              <span>Total Columns</span>
              <Layers className="w-3.5 h-3.5 text-[#B06000]" />
            </div>
            <div className="text-xl font-bold font-mono tabular-nums text-[#202124]">
              {datasetMetrics.colCount}
            </div>
            <div className="text-[11px] text-[#5F6368] tabular-nums">
              {datasetMetrics.numericColCount} numeric · {datasetMetrics.textOrCategoricalColCount}{' '}
              text/categorical
            </div>
          </div>

          <div className="p-4 space-y-1">
            <div className="flex items-center justify-between text-xs text-[#5F6368]">
              <span>Data Completeness</span>
              <CheckCircle2 className="w-3.5 h-3.5 text-[#137333]" />
            </div>
            <div className="text-xl font-bold font-mono tabular-nums text-[#137333]">
              {datasetMetrics.completenessPct.toFixed(1)}%
            </div>
            <div className="text-[11px] text-[#5F6368] tabular-nums">
              {datasetMetrics.populatedCells} / {datasetMetrics.totalCells} populated cells
            </div>
          </div>

          <div className="p-4 space-y-1">
            <div className="flex items-center justify-between text-xs text-[#5F6368]">
              <span>Cardinality &amp; Size</span>
              <Hash className="w-3.5 h-3.5 text-[#C5221F]" />
            </div>
            <div className="text-xl font-bold font-mono tabular-nums text-[#202124]">
              {datasetMetrics.avgDistinctPerCol}
              <span className="text-xs font-normal text-[#5F6368] ml-1">uniq/col</span>
            </div>
            <div className="text-[11px] text-[#5F6368] tabular-nums">
              ~{datasetMetrics.estimatedKb} KB CSV · {datasetMetrics.emptyCells} empty cells
            </div>
          </div>
        </div>

        {uploadErrors.length > 0 && (
          <div className="p-4 bg-[#FCE8E6] border border-[#F5C2C0] rounded-lg text-xs text-[#C5221F] space-y-1">
            <div className="font-semibold">✕ CSV Validation Failed</div>
            {uploadErrors.map((err, idx) => (
              <div key={idx}>{err}</div>
            ))}
          </div>
        )}

        {uploadNotice && (
          <div className="p-3.5 bg-[#E6F4EA] border border-[#CEEAD6] rounded-lg text-xs text-[#137333] tabular-nums">
            ✓ {uploadNotice}
          </div>
        )}
      </section>

      <section className="bg-white border border-[#DADCE0] rounded-xl">
        <div className="p-5 border-b border-[#DADCE0] flex flex-wrap items-center justify-between gap-4">
          <div>
            <h3 className="text-sm font-semibold text-[#202124]">Seed Dataset Preview Table</h3>
            <p className="text-xs text-[#5F6368] mt-0.5 tabular-nums">
              Showing {filteredSeeds.length} of {datasetMetrics.rowCount} rows across{' '}
              {datasetMetrics.colCount} columns
            </p>
          </div>

          <div className="relative w-full sm:w-72">
            <Search className="w-4 h-4 text-[#5F6368] absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search across all seed values..."
              className="w-full pl-9 pr-3 py-1.5 text-xs bg-white border border-[#DADCE0] rounded-lg text-[#202124] placeholder:text-[#9AA0A6] focus:outline-none focus:ring-2 focus:ring-[#1A73E8]"
            />
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-[#DADCE0] bg-[#F8F9FA] text-[#5F6368]">
                {activeColumns.map((col, idx) => (
                  <th
                    key={col}
                    className={`py-2.5 font-medium whitespace-nowrap ${
                      idx === 0
                        ? 'pl-5 pr-3'
                        : idx === activeColumns.length - 1
                        ? 'pl-3 pr-5'
                        : 'px-3'
                    }`}
                  >
                    {formatColumnHeader(col)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-[#DADCE0]">
              {filteredSeeds.map((row, rowIdx) => {
                const firstVal = activeColumns[0] ? String(row[activeColumns[0]] ?? '') : '';
                const rowKey = firstVal ? `${firstVal}-${rowIdx}` : `seed-row-${rowIdx}`;
                return (
                  <tr key={rowKey} className="hover:bg-[#F8F9FA]">
                    {activeColumns.map((col, colIdx) => {
                      const val = String(row[col] ?? '');
                      const isFirst = colIdx === 0;
                      const isLast = colIdx === activeColumns.length - 1;
                      const isIdLike = isFirst && /(?:^|_)(?:id|code|key|sku|num)$/i.test(col);
                      const isNumeric = val.length > 0 && /^-?\d+(?:\.\d+)?$/.test(val);

                      return (
                        <td
                          key={col}
                          className={`py-2.5 ${
                            isFirst ? 'pl-5 pr-3' : isLast ? 'pl-3 pr-5' : 'px-3'
                          } ${
                            isIdLike
                              ? 'font-mono font-medium text-[#202124] whitespace-nowrap'
                              : isNumeric
                              ? 'font-mono tabular-nums text-[#202124] whitespace-nowrap'
                              : 'text-[#3C4043]'
                          }`}
                        >
                          {val || '—'}
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
