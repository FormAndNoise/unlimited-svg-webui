/**
 * Preset coupling + sampling-parameter rules (ui_blueprint.md §2–3).
 *
 * - `Diagram / CAD` (default) is greedy: do_sample=false.
 * - Editing any sampling slider/switch demotes the preset to `Custom`.
 * - Changing only the token budget does NOT demote the preset (it is a
 *   run-length control, not a sampling control).
 * - With do_sample OFF, temperature/top_p/top_k are disabled in place;
 *   repetition_penalty still applies to greedy decoding.
 */

export type PresetId = 'diagram' | 'photo' | 'custom';
export type BackendKind = 'vllm' | 'hf';

export interface SamplingParams {
  do_sample: boolean;
  temperature: number;
  top_p: number;
  top_k: number;
  repetition_penalty: number;
  max_new_tokens: number;
}

export const TOKEN_QUICK_PICKS = [4000, 12000, 20000, 30000] as const;
export const MAX_TOKENS_LIMIT = 30000;
export const MIN_TOKENS = 1;

export const PRESET_DEFAULTS: Record<'diagram' | 'photo', SamplingParams> = {
  diagram: {
    do_sample: false,
    temperature: 0,
    top_p: 1,
    top_k: 0,
    repetition_penalty: 1,
    max_new_tokens: 30000,
  },
  photo: {
    do_sample: true,
    temperature: 0.7,
    top_p: 0.95,
    top_k: 50,
    repetition_penalty: 1.05,
    max_new_tokens: 30000,
  },
};

export const PRESET_LABELS: Record<PresetId, string> = {
  diagram: 'Diagram / CAD',
  photo: 'Photo / Scene',
  custom: 'Custom',
};

export const PRESET_HINTS: Record<PresetId, string> = {
  diagram: 'Greedy decoding — deterministic output for diagrams and CAD.',
  photo: 'Sampling enabled — softer strokes for photos and scenes.',
  custom: 'Your own sampling parameters.',
};

export function paramsForPreset(id: 'diagram' | 'photo'): SamplingParams {
  return { ...PRESET_DEFAULTS[id] };
}

function clampRange(value: number, lo: number, hi: number): number {
  const v = Number.isFinite(value) ? value : lo;
  return Math.min(hi, Math.max(lo, v));
}

/** Enforce the blueprint ranges: T 0–1.5, p 0.1–1, k 0–200, rep 1.0–1.5, tokens 1–30000. */
export function clampParams(p: SamplingParams): SamplingParams {
  return {
    do_sample: p.do_sample,
    temperature: clampRange(p.temperature, 0, 1.5),
    top_p: clampRange(p.top_p, 0.1, 1),
    top_k: Math.round(clampRange(p.top_k, 0, 200)),
    repetition_penalty: clampRange(p.repetition_penalty, 1, 1.5),
    max_new_tokens: Math.round(clampRange(p.max_new_tokens, MIN_TOKENS, MAX_TOKENS_LIMIT)),
  };
}

const SAMPLING_KEYS: ReadonlyArray<keyof SamplingParams> = [
  'do_sample',
  'temperature',
  'top_p',
  'top_k',
  'repetition_penalty',
];

/**
 * Apply a user edit. Any sampling-key edit switches the preset to Custom;
 * a token-budget-only edit preserves the current preset.
 */
export function applyParamPatch(
  current: SamplingParams,
  preset: PresetId,
  patch: Partial<SamplingParams>,
): { params: SamplingParams; preset: PresetId } {
  const params = clampParams({ ...current, ...patch });
  const touchesSampling = SAMPLING_KEYS.some((key) => key in patch);
  return { params, preset: touchesSampling ? 'custom' : preset };
}

export function isGreedy(p: SamplingParams): boolean {
  return !p.do_sample;
}

/** True when temperature/top_p/top_k must render disabled (greedy mode). */
export function samplingControlsDisabled(p: SamplingParams): boolean {
  return !p.do_sample;
}

export function formatParamNumber(value: number): string {
  if (Number.isInteger(value)) return String(value);
  return String(Math.round(value * 100) / 100);
}

/** Accordion summary, e.g. `greedy` or `sample · T=0.2 · p=0.9 · k=50 · rep=1.05`. */
export function summaryBadge(p: SamplingParams): string {
  if (!p.do_sample) return 'greedy';
  return `sample · T=${formatParamNumber(p.temperature)} · p=${formatParamNumber(p.top_p)} · k=${Math.round(p.top_k)} · rep=${formatParamNumber(p.repetition_penalty)}`;
}

/** One-line CLI flags for the equivalent local run. */
export function buildCliFlags(p: SamplingParams): string {
  const c = clampParams(p);
  return [
    `--max_new_tokens ${Math.round(c.max_new_tokens)}`,
    `--do_sample ${c.do_sample}`,
    `--temperature ${formatParamNumber(c.temperature)}`,
    `--top_p ${formatParamNumber(c.top_p)}`,
    `--top_k ${Math.round(c.top_k)}`,
    `--repetition_penalty ${formatParamNumber(c.repetition_penalty)}`,
  ].join(' ');
}
