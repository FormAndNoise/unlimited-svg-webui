/**
 * SVG validation, error location, and non-destructive salvage.
 *
 * Display rule (blueprint): SVGs render only after a DOMParser
 * ('image/svg+xml') validation pass, via a Blob URL inside <img>.
 * Raw model output is never injected into the DOM.
 *
 * DOMParser error coordinates vary by browser (and jsdom is lenient), so
 * validation combines the DOMParser result with a deterministic tag-stack
 * scan. The scan also powers Line:Col location, ±5-line diagnostics
 * context, and Auto-Close salvage.
 */

export interface ParseLocation {
  line: number;
  col: number;
  message: string;
}

export interface ValidationResult {
  valid: boolean;
  message?: string;
}

export interface SvgSummary {
  valid: boolean;
  elements: number;
  paths: number;
  error: ParseLocation | null;
}

export interface ContextLine {
  lineNo: number;
  text: string;
  isError: boolean;
}

type ScanErrorKind = 'mismatch' | 'incomplete';

interface ScanResult {
  /** First structural error, if any. */
  error: { index: number; kind: ScanErrorKind; message: string } | null;
  /** Tag names still open at the scan stop point, outermost first. */
  open: string[];
  sawRoot: boolean;
  /** Index just past the root element's closing '>', once closed. */
  rootEnd: number | null;
  /** Index of the '<' that starts an incomplete trailing construct. */
  incompleteStart: number | null;
}

const TAG_NAME = /^[A-Za-z_][\w:.-]*/;

function isRootSvgName(name: string): boolean {
  const local = name.includes(':') ? name.slice(name.indexOf(':') + 1) : name;
  return local === 'svg';
}

/** Index of the closing '>' for a start tag, honoring quoted attributes. -1 at EOF. */
function findTagEnd(text: string, from: number): number {
  let quote: string | null = null;
  for (let i = from; i < text.length; i += 1) {
    const ch = text[i];
    if (quote) {
      if (ch === quote) quote = null;
    } else if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === '>') {
      return i;
    }
  }
  return -1;
}

function scanXmlTags(text: string): ScanResult {
  const open: string[] = [];
  let sawRoot = false;
  let rootEnd: number | null = null;
  let error: ScanResult['error'] = null;
  let incompleteStart: number | null = null;

  const finish = (): ScanResult => ({ error, open: [...open], sawRoot, rootEnd, incompleteStart });

  let i = 0;
  while (i < text.length) {
    const lt = text.indexOf('<', i);
    if (lt === -1) break;

    if (text.startsWith('<!--', lt)) {
      const end = text.indexOf('-->', lt + 4);
      if (end === -1) { incompleteStart = lt; break; }
      i = end + 3;
      continue;
    }
    if (text.startsWith('<![CDATA[', lt)) {
      const end = text.indexOf(']]>', lt + 9);
      if (end === -1) { incompleteStart = lt; break; }
      i = end + 3;
      continue;
    }
    if (text.startsWith('<?', lt)) {
      const end = text.indexOf('?>', lt + 2);
      if (end === -1) { incompleteStart = lt; break; }
      i = end + 2;
      continue;
    }
    if (text.startsWith('<!', lt)) {
      // DOCTYPE etc.: skip to '>' at bracket depth 0 (internal subset).
      let depth = 0;
      let j = lt + 2;
      let closed = false;
      while (j < text.length) {
        if (text[j] === '[') depth += 1;
        else if (text[j] === ']') depth = Math.max(0, depth - 1);
        else if (text[j] === '>' && depth === 0) { closed = true; break; }
        j += 1;
      }
      if (!closed) { incompleteStart = lt; break; }
      i = j + 1;
      continue;
    }
    if (text.startsWith('</', lt)) {
      const m = TAG_NAME.exec(text.slice(lt + 2));
      if (!m) { i = lt + 2; continue; }
      const name = m[0];
      const gt = text.indexOf('>', lt + 2 + name.length);
      if (gt === -1) { incompleteStart = lt; break; }
      const expected = open.length ? open[open.length - 1] : null;
      if (expected !== name) {
        error = {
          index: lt,
          kind: 'mismatch',
          message: expected
            ? `Mismatched closing tag </${name}>; expected </${expected}>.`
            : `Unexpected closing tag </${name}> with no open element.`,
        };
        return finish();
      }
      open.pop();
      if (sawRoot && open.length === 0 && rootEnd === null) rootEnd = gt + 1;
      i = gt + 1;
      continue;
    }

    const m = TAG_NAME.exec(text.slice(lt + 1));
    if (!m) { i = lt + 1; continue; }
    const name = m[0];
    const gt = findTagEnd(text, lt + 1 + name.length);
    if (gt === -1) { incompleteStart = lt; break; }
    const selfClosing = text[gt - 1] === '/';
    if (!sawRoot && isRootSvgName(name)) {
      sawRoot = true;
      if (selfClosing && rootEnd === null) rootEnd = gt + 1;
    }
    if (!selfClosing) open.push(name);
    i = gt + 1;
  }
  return finish();
}

export function indexToLineCol(text: string, index: number): { line: number; col: number } {
  const clamped = Math.max(0, Math.min(index, text.length));
  const before = text.slice(0, clamped);
  const line = before.split('\n').length;
  const lastNl = before.lastIndexOf('\n');
  const col = clamped - lastNl;
  return { line, col };
}

/**
 * Deterministic structural location: mismatched close, incomplete trailing
 * tag, or EOF with unclosed elements. Null when the markup is balanced.
 */
export function locateXmlError(text: string): ParseLocation | null {
  const scan = scanXmlTags(text);
  if (scan.error && scan.error.kind === 'mismatch') {
    const { line, col } = indexToLineCol(text, scan.error.index);
    return { line, col, message: scan.error.message };
  }
  if (scan.incompleteStart !== null) {
    const { line, col } = indexToLineCol(text, scan.incompleteStart);
    return { line, col, message: 'Incomplete tag at end of output (truncated stream?).' };
  }
  if (!scan.sawRoot) {
    return { line: 1, col: 1, message: 'No <svg> root element found.' };
  }
  if (scan.open.length > 0) {
    const innermost = scan.open[scan.open.length - 1];
    const { line, col } = indexToLineCol(text, text.length);
    return { line, col, message: `Unclosed element <${innermost}> at end of output.` };
  }
  return null;
}

function isBalanced(text: string): boolean {
  const scan = scanXmlTags(text);
  return scan.sawRoot && scan.error === null && scan.incompleteStart === null && scan.open.length === 0;
}

/**
 * Validate SVG text. Requires both a clean DOMParser parse (when available)
 * and a balanced tag scan, so truncated output can never slip through a
 * lenient parser.
 */
export function validateSvg(text: string): ValidationResult {
  if (!text || !text.trim()) {
    return { valid: false, message: 'Output is empty.' };
  }
  const scanError = locateXmlError(text);
  if (typeof DOMParser !== 'undefined') {
    try {
      const doc = new DOMParser().parseFromString(text, 'image/svg+xml');
      const parserError = doc.querySelector('parsererror');
      if (parserError) {
        return { valid: false, message: (parserError.textContent ?? 'XML parse error.').trim() };
      }
      if (!doc.documentElement || doc.documentElement.tagName.toLowerCase() !== 'svg') {
        return { valid: false, message: 'Root element is not <svg>.' };
      }
    } catch {
      // Fall through to the structural scan result.
    }
  }
  if (scanError) {
    return { valid: false, message: `${scanError.message} (line ${scanError.line}, column ${scanError.col})` };
  }
  return { valid: true };
}

/**
 * Extract a Line:Col from a parser/backend message. Handles the common
 * shapes ("Line Number 12, Column 5", "…:12:5", "line 12 col 5"); falls
 * back to the structural scan of `text` when the message carries none.
 */
export function extractParseLocation(message: string, text?: string): ParseLocation | null {
  const patterns: RegExp[] = [
    /line\s*(?:number|:)?\s*(\d+)\s*[:,]?\s*col(?:umn)?\s*:?\s*(\d+)/i,
    /:(\d+):(\d+)\b/,
  ];
  for (const pattern of patterns) {
    const m = pattern.exec(message);
    if (m) {
      return { line: Number(m[1]), col: Number(m[2]), message };
    }
  }
  if (text !== undefined) return locateXmlError(text);
  return null;
}

/** Lines around `centerLine` (1-based), inclusive, for diagnostics display. */
export function getContextLines(text: string, centerLine: number, radius = 5): ContextLine[] {
  const lines = text.split('\n');
  const center = Math.max(1, Math.min(centerLine, lines.length));
  const start = Math.max(1, center - radius);
  const end = Math.min(lines.length, center + radius);
  const out: ContextLine[] = [];
  for (let n = start; n <= end; n += 1) {
    out.push({ lineNo: n, text: lines[n - 1] ?? '', isError: n === center });
  }
  return out;
}

function stripTrailingPartialEntity(text: string): string {
  const tailStart = text.lastIndexOf('>');
  const tail = text.slice(tailStart + 1);
  const m = /&[#A-Za-z0-9]*$/.exec(tail);
  if (m) return text.slice(0, text.length - m[0].length);
  return text;
}

function closeOpenElements(base: string, open: string[]): string {
  const trimmed = base.trimEnd();
  const closers = [...open].reverse().map((name) => `</${name}>`).join('');
  return trimmed + closers;
}

/**
 * Non-destructive Auto-Close salvage: truncate an incomplete trailing tag
 * (or trailing junk after the root), then append closing tags for every
 * element left open. The raw output.txt text is never modified — this
 * returns a new string to preview/export as `-repaired.svg`.
 */
export function salvageSvg(raw: string): string {
  const text = raw.trim();
  if (!text) return raw;
  if (validateSvg(text).valid) return text;

  const scan = scanXmlTags(text);
  if (!scan.sawRoot) return raw;

  if (scan.rootEnd !== null) {
    const candidate = text.slice(0, scan.rootEnd);
    if (isBalanced(candidate)) return candidate;
  }

  if (scan.error?.kind === 'mismatch') {
    const cut = text.slice(0, scan.error.index);
    const rescan = scanXmlTags(cut);
    if (rescan.sawRoot) return closeOpenElements(cut, rescan.open);
    return raw;
  }

  let base = text;
  if (scan.incompleteStart !== null) base = text.slice(0, scan.incompleteStart);
  base = stripTrailingPartialEntity(base);
  const rescan = scanXmlTags(base);
  if (!rescan.sawRoot) return raw;
  return closeOpenElements(base, rescan.open);
}

/** `output.txt` → `output-repaired.svg`, `foo.svg` → `foo-repaired.svg`. */
export function repairedFilename(filename: string): string {
  const base = filename.replace(/\.(svg|txt)$/i, '');
  return `${base}-repaired.svg`;
}

/** Element/path counts for XML Diagnostics (regex-based, works on invalid XML). */
export function summarizeSvg(text: string): SvgSummary {
  const elements = (text.match(/<[A-Za-z_][\w:.-]*/g) ?? []).length;
  const paths = (text.match(/<path(?=[\s/>])/g) ?? []).length;
  return {
    valid: validateSvg(text).valid,
    elements,
    paths,
    error: locateXmlError(text),
  };
}

export function svgTextToBlobUrl(text: string): string {
  const blob = new Blob([text], { type: 'image/svg+xml' });
  return URL.createObjectURL(blob);
}

export function revokeObjectUrl(url: string | null | undefined): void {
  if (!url) return;
  try {
    URL.revokeObjectURL(url);
  } catch {
    // Already revoked / unsupported in this environment.
  }
}
