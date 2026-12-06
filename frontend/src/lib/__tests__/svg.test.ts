import { describe, expect, it } from 'vitest';
import {
  extractParseLocation,
  getContextLines,
  locateXmlError,
  repairedFilename,
  salvageSvg,
  summarizeSvg,
  validateSvg,
} from '../svg';

const VALID =
  '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">' +
  '<path d="M0 0 L10 10" stroke="black"/>' +
  '<circle cx="5" cy="5" r="2"/>' +
  '</svg>';

describe('validateSvg', () => {
  it('accepts a well-formed SVG', () => {
    expect(validateSvg(VALID).valid).toBe(true);
  });

  it('rejects unclosed elements', () => {
    expect(validateSvg('<svg viewBox="0 0 10 10"><path d="M0 0">').valid).toBe(false);
  });

  it('rejects mismatched closing tags', () => {
    expect(validateSvg('<svg><g></svg>').valid).toBe(false);
  });

  it('rejects empty output', () => {
    expect(validateSvg('   ').valid).toBe(false);
  });

  it('tolerates > inside quoted attributes and tags inside comments', () => {
    const tricky =
      '<svg viewBox="0 0 10 10"><!-- <path> --><path d="M0 > 0 L1 1"/></svg>';
    expect(validateSvg(tricky).valid).toBe(true);
  });
});

describe('locateXmlError (Line:Col extraction)', () => {
  it('points at a mismatched closing tag', () => {
    const text = '<svg>\n<path d="M0"/>\n</wrong>\n</svg>';
    const loc = locateXmlError(text);
    expect(loc?.line).toBe(3);
    expect(loc?.col).toBe(1);
    expect(loc?.message).toContain('</wrong>');
  });

  it('points at EOF for unclosed elements', () => {
    const text = '<svg>\n<path d="M0">\n';
    const loc = locateXmlError(text);
    expect(loc?.line).toBe(3);
    expect(loc?.message).toContain('Unclosed');
  });

  it('points at the start of an incomplete trailing tag', () => {
    const text = '<svg>\n<circle cx="5"';
    const loc = locateXmlError(text);
    expect(loc?.line).toBe(2);
    expect(loc?.message).toContain('Incomplete');
  });

  it('returns null for balanced markup', () => {
    expect(locateXmlError(VALID)).toBeNull();
  });

  it('parses Firefox-style "Line Number X, Column Y" messages', () => {
    const loc = extractParseLocation('XML Parsing Error: junk. Line Number 12, Column 5');
    expect(loc?.line).toBe(12);
    expect(loc?.col).toBe(5);
  });

  it('parses ":line:col" messages', () => {
    const loc = extractParseLocation('ParseError: input:3:7: mismatched tag');
    expect(loc?.line).toBe(3);
    expect(loc?.col).toBe(7);
  });

  it('falls back to the structural scan when the message has no coords', () => {
    const text = '<svg>\n</oops>\n</svg>';
    const loc = extractParseLocation('some parser complaint', text);
    expect(loc?.line).toBe(2);
  });
});

describe('salvageSvg (Auto-Close & Preview)', () => {
  it('closes unclosed elements without mutating the raw text', () => {
    const raw = '<svg viewBox="0 0 10 10"><path d="M0 0 L10 10">';
    const fixed = salvageSvg(raw);
    expect(validateSvg(fixed).valid).toBe(true);
    expect(fixed.endsWith('</path></svg>')).toBe(true);
    expect(raw).toBe('<svg viewBox="0 0 10 10"><path d="M0 0 L10 10">');
  });

  it('drops a truncated trailing tag, then closes the stack', () => {
    const raw = '<svg viewBox="0 0 10 10"><path d="M0 0" /><circle cx="5"';
    const fixed = salvageSvg(raw);
    expect(validateSvg(fixed).valid).toBe(true);
    expect(fixed.endsWith('</svg>')).toBe(true);
    expect(fixed).not.toContain('circle');
  });

  it('salvages a mismatched close by truncating before it', () => {
    const fixed = salvageSvg('<svg><g></svg>');
    expect(validateSvg(fixed).valid).toBe(true);
  });

  it('returns already-valid SVG unchanged (trimmed)', () => {
    expect(salvageSvg(`  ${VALID}\n`)).toBe(VALID);
  });

  it('leaves non-SVG fragments untouched', () => {
    expect(salvageSvg('not xml at all')).toBe('not xml at all');
  });

  it('names repaired exports with -repaired.svg', () => {
    expect(repairedFilename('output.txt')).toBe('output-repaired.svg');
    expect(repairedFilename('output.svg')).toBe('output-repaired.svg');
    expect(repairedFilename('drawing')).toBe('drawing-repaired.svg');
  });
});

describe('diagnostics helpers', () => {
  it('returns ±5 context lines around the error line', () => {
    const text = Array.from({ length: 20 }, (_, i) => `line ${i + 1}`).join('\n');
    const ctx = getContextLines(text, 10, 5);
    expect(ctx).toHaveLength(11);
    expect(ctx[0].lineNo).toBe(5);
    expect(ctx[ctx.length - 1].lineNo).toBe(15);
    expect(ctx.find((l) => l.isError)?.lineNo).toBe(10);
  });

  it('clamps context at the start of the file', () => {
    const text = Array.from({ length: 20 }, (_, i) => `line ${i + 1}`).join('\n');
    const ctx = getContextLines(text, 2, 5);
    expect(ctx[0].lineNo).toBe(1);
    expect(ctx[ctx.length - 1].lineNo).toBe(7);
  });

  it('summarizes element/path counts even for invalid XML', () => {
    const summary = summarizeSvg('<svg><path d="M0"/><path d="M1"/></svg>');
    expect(summary.valid).toBe(true);
    expect(summary.elements).toBe(3);
    expect(summary.paths).toBe(2);
    expect(summary.error).toBeNull();

    const broken = summarizeSvg('<svg><path d="M0">');
    expect(broken.valid).toBe(false);
    expect(broken.paths).toBe(1);
    expect(broken.error?.line).toBeGreaterThanOrEqual(1);
  });
});
