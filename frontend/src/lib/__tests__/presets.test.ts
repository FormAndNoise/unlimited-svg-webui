import { describe, expect, it } from 'vitest';
import {
  TOKEN_QUICK_PICKS,
  applyParamPatch,
  buildCliFlags,
  clampParams,
  paramsForPreset,
  samplingControlsDisabled,
  summaryBadge,
  type SamplingParams,
} from '../presets';

describe('preset defaults', () => {
  it('Diagram / CAD defaults to greedy with 30k budget', () => {
    const p = paramsForPreset('diagram');
    expect(p).toEqual({
      do_sample: false,
      temperature: 0,
      top_p: 1,
      top_k: 0,
      repetition_penalty: 1,
      max_new_tokens: 30000,
    });
  });

  it('Photo / Scene defaults to sampling', () => {
    const p = paramsForPreset('photo');
    expect(p.do_sample).toBe(true);
    expect(p.temperature).toBe(0.7);
    expect(p.top_p).toBe(0.95);
    expect(p.top_k).toBe(50);
    expect(p.repetition_penalty).toBe(1.05);
    expect(p.max_new_tokens).toBe(30000);
  });

  it('returns a copy that cannot mutate the defaults', () => {
    const p = paramsForPreset('diagram');
    p.temperature = 9;
    expect(paramsForPreset('diagram').temperature).toBe(0);
  });

  it('exposes the 4k/12k/20k/30k quick-picks', () => {
    expect([...TOKEN_QUICK_PICKS]).toEqual([4000, 12000, 20000, 30000]);
  });
});

describe('preset coupling', () => {
  const diagram = paramsForPreset('diagram');

  it('demotes to Custom when any sampling slider changes', () => {
    expect(applyParamPatch(diagram, 'diagram', { temperature: 0.4 }).preset).toBe('custom');
    expect(applyParamPatch(diagram, 'diagram', { top_p: 0.9 }).preset).toBe('custom');
    expect(applyParamPatch(diagram, 'diagram', { top_k: 20 }).preset).toBe('custom');
    expect(applyParamPatch(diagram, 'diagram', { repetition_penalty: 1.1 }).preset).toBe('custom');
  });

  it('demotes to Custom when do_sample toggles', () => {
    const { params, preset } = applyParamPatch(diagram, 'diagram', { do_sample: true });
    expect(preset).toBe('custom');
    expect(params.do_sample).toBe(true);
  });

  it('keeps the preset when only the token budget changes', () => {
    const { params, preset } = applyParamPatch(diagram, 'diagram', { max_new_tokens: 4000 });
    expect(preset).toBe('diagram');
    expect(params.max_new_tokens).toBe(4000);
  });

  it('disables temperature/top_p/top_k in place while greedy', () => {
    expect(samplingControlsDisabled({ ...diagram, do_sample: false })).toBe(true);
    expect(samplingControlsDisabled({ ...diagram, do_sample: true })).toBe(false);
  });
});

describe('clamping', () => {
  it('clamps every parameter to its blueprint range', () => {
    const wild: SamplingParams = {
      do_sample: true,
      temperature: 99,
      top_p: 0,
      top_k: 999.6,
      repetition_penalty: 0.5,
      max_new_tokens: 999999,
    };
    expect(clampParams(wild)).toEqual({
      do_sample: true,
      temperature: 1.5,
      top_p: 0.1,
      top_k: 200,
      repetition_penalty: 1,
      max_new_tokens: 30000,
    });
  });

  it('floors the token budget at 1', () => {
    expect(clampParams({ ...paramsForPreset('photo'), max_new_tokens: 0 }).max_new_tokens).toBe(1);
  });
});

describe('badge + CLI flags', () => {
  it('summarizes greedy as just "greedy"', () => {
    expect(summaryBadge(paramsForPreset('diagram'))).toBe('greedy');
  });

  it('summarizes sampling with T/p/k/rep', () => {
    const badge = summaryBadge(paramsForPreset('photo'));
    expect(badge).toContain('sample');
    expect(badge).toContain('T=0.7');
    expect(badge).toContain('p=0.95');
    expect(badge).toContain('k=50');
    expect(badge).toContain('rep=1.05');
  });

  it('builds CLI flags carrying every parameter', () => {
    const flags = buildCliFlags({ ...paramsForPreset('diagram'), max_new_tokens: 4000 });
    expect(flags).toContain('--max_new_tokens 4000');
    expect(flags).toContain('--do_sample false');
    expect(flags).toContain('--temperature 0');
    expect(flags).toContain('--top_p 1');
    expect(flags).toContain('--top_k 0');
    expect(flags).toContain('--repetition_penalty 1');
  });
});
