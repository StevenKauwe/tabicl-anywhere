// CSV syntax matches src/csv.rs. Streaming the rows also lets the compact classifier
// select a bounded context without retaining a second copy of every parsed cell.
export const csvCell = (s) => (/[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s);

function* csvRows(text) {
  let row = [], field = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (c === '"' && quoted && text[i + 1] === '"') { field += '"'; i++; }
    else if (c === '"') quoted = !quoted;
    else if (c === "," && !quoted) { row.push(field); field = ""; }
    else if (c === "\n" && !quoted) {
      if (field || row.length) { row.push(field); yield row; }
      row = []; field = "";
    } else if (c !== "\r" || quoted) field += c;
  }
  if (field || row.length) { row.push(field); yield row; }
}
export const parseCsv = (text) => [...csvRows(text)];

export const COMPACT_ROWS = 128;

/** Two passes: count each class, then reservoir-sample its quota (no replacement).
 * Round-robin allocates the budget evenly, redistributing slots from exhausted classes.
 * A fixed seed makes identical training files reproducible. No prediction rows are input.
 * Only the selected rows/labels and one parsed row are kept between steps. */
export function compactClassCsv(text, target, limit = COMPACT_ROWS) {
  if (!Number.isSafeInteger(limit) || limit < 2) throw new Error("invalid compact context size");
  const first = csvRows(text), header = first.next().value;
  if (!header) throw new Error("empty training table");
  const col = header.findIndex(c => c.trim() === target);
  if (col < 0) throw new Error("missing target column");
  const groups = new Map();
  let rows = 0;
  for (const row of first) {
    if (row.length !== header.length) throw new Error("training row has the wrong number of columns");
    const label = row[col].trim();
    if (/^(?:|\?|na|nan|null)$/i.test(label)) throw new Error("the target column has missing values");
    const g = groups.get(label) ?? { count: 0, quota: 0, seen: 0, sampled: [] };
    g.count++; groups.set(label, g); rows++;
    if (groups.size > limit) throw new Error("more classes than compact rows; use all rows");
  }
  if (rows <= limit) return { text, sourceRows: rows };
  let seed = 0x42ec2026;
  const rnd = (n) => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return Math.floor((seed / 4294967296) * n);
  };
  const labels = [...groups.keys()].sort();
  for (let i = labels.length - 1; i > 0; i--) {
    const j = rnd(i + 1);
    [labels[i], labels[j]] = [labels[j], labels[i]];
  }
  let remaining = limit;
  while (remaining) {
    for (const label of labels) {
      const g = groups.get(label);
      if (g.quota < g.count) { g.quota++; if (!--remaining) break; }
    }
  }
  const stream = csvRows(text); stream.next();
  let index = 0;
  for (const row of stream) {
    const g = groups.get(row[col].trim());
    const slot = g.seen < g.quota ? g.seen : rnd(g.seen + 1);
    if (slot < g.quota) g.sampled[slot] = { index, row };
    g.seen++; index++;
  }
  const selected = [...groups.values()].flatMap(g => g.sampled).sort((a,b) => a.index - b.index);
  const encode = row => row.map(csvCell).join(",");
  return { text: [encode(header), ...selected.map(s => encode(s.row))].join("\n") + "\n", sourceRows: rows };
}
