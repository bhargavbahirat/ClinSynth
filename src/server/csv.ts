/**
 * RFC-4180 compliant CSV parser and serializer.
 * Handles quoted fields, embedded commas, CRLF/LF newlines, and escaped double quotes.
 */

export function parseCsv(content: string): { headers: string[]; rows: Record<string, string>[] } {
  const clean = content.replace(/^\uFEFF/, '');
  if (!clean.trim()) {
    return { headers: [], rows: [] };
  }

  const records: string[][] = [];
  let currentRow: string[] = [];
  let currentField = '';
  let inQuotes = false;

  for (let i = 0; i < clean.length; i++) {
    const ch = clean[i];
    const next = clean[i + 1];

    if (inQuotes) {
      if (ch === '"' && next === '"') {
        currentField += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        currentField += ch;
      }
    } else {
      if (ch === '"') {
        inQuotes = true;
      } else if (ch === ',') {
        currentRow.push(currentField);
        currentField = '';
      } else if (ch === '\r' && next === '\n') {
        currentRow.push(currentField);
        records.push(currentRow);
        currentRow = [];
        currentField = '';
        i++;
      } else if (ch === '\n' || ch === '\r') {
        currentRow.push(currentField);
        records.push(currentRow);
        currentRow = [];
        currentField = '';
      } else {
        currentField += ch;
      }
    }
  }

  if (currentField.length > 0 || currentRow.length > 0) {
    currentRow.push(currentField);
    records.push(currentRow);
  }

  const nonEmptyRecords = records.filter(
    (r) => !(r.length === 1 && r[0].trim() === '')
  );
  if (nonEmptyRecords.length === 0) {
    return { headers: [], rows: [] };
  }

  const headers = nonEmptyRecords[0].map((h) => h.trim());
  const rows: Record<string, string>[] = [];

  for (let r = 1; r < nonEmptyRecords.length; r++) {
    const values = nonEmptyRecords[r];
    const obj: Record<string, string> = {};
    for (let c = 0; c < headers.length; c++) {
      obj[headers[c]] = (values[c] ?? '').trim();
    }
    rows.push(obj);
  }

  return { headers, rows };
}

function escapeCsvCell(value: unknown): string {
  if (value === null || value === undefined) {
    return '';
  }
  const str = String(value);
  if (str.includes('"') || str.includes(',') || str.includes('\n') || str.includes('\r')) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function stringifyCsv(rows: Record<string, unknown>[], columns?: string[]): string {
  if (rows.length === 0 && (!columns || columns.length === 0)) {
    return '';
  }
  const headers = columns && columns.length > 0 ? columns : Object.keys(rows[0] ?? {});
  const lines: string[] = [headers.map(escapeCsvCell).join(',')];

  for (const row of rows) {
    lines.push(headers.map((col) => escapeCsvCell(row[col])).join(','));
  }

  return lines.join('\n') + '\n';
}
