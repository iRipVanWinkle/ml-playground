import { MAX_ROUNDING_ERROR } from './constants';

/**
 * Rounds to 3 significant digits (integers ≥ 1000 are kept whole) so that the
 * numbers given to the explainer are short and can be copied verbatim.
 */
export function round(value: number): number {
    if (!Number.isFinite(value)) return value;
    if (Number.isInteger(value)) return value;
    if (Math.abs(value) >= 1000) return Math.round(value);
    return Number(value.toPrecision(3));
}

export function toPercent(fraction: number): number {
    return Number((fraction * 100).toFixed(1));
}

export type NumberToken = {
    token: string;
    value: number;
    decimals: number;
    isPercent: boolean;
};

// A number not glued to letters/underscores (so "L1", "x2", "1x1", "s₀" are names, not numbers).
// An optional trailing "x"/"×" multiplier ("10x larger") is still a number.
const NUMBER_RE =
    /(?<![\p{L}\p{N}_.])([-−]?)(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?:e([-+]?\d+))?(\s?%|\s?percent\b|[x×](?![\p{L}\p{N}_]))?(?![\p{L}\p{N}_]|\.\d)/gu;

export function extractNumbers(text: string): NumberToken[] {
    const tokens: NumberToken[] = [];

    for (const match of text.matchAll(NUMBER_RE)) {
        const [token, sign, intPart, fraction = '', exponent, suffix = ''] = match;
        const percent = suffix.includes('%') || suffix.includes('percent');
        const negative = sign !== '' && isSignPosition(text, match.index ?? 0);
        const digits = `${intPart.replaceAll(',', '')}${fraction ? `.${fraction}` : ''}`;
        let value = Number(digits) * (exponent ? 10 ** Number(exponent) : 1);
        if (negative) value = -value;

        tokens.push({
            token: token.trim(),
            value,
            decimals: exponent ? Math.max(0, fraction.length - Number(exponent)) : fraction.length,
            isPercent: percent,
        });
    }

    return tokens;
}

/** A leading "-" is a sign only at a word start ("R² of -2.4"), not in "16-16". */
function isSignPosition(text: string, index: number): boolean {
    const before = text[index - 1];
    return before === undefined || /[\s(:=[]/.test(before);
}

/** Collects every number that appears in the input, including inside strings. */
export function collectNumbers(input: unknown, pool: number[] = []): number[] {
    if (typeof input === 'number') {
        if (Number.isFinite(input)) pool.push(input);
    } else if (typeof input === 'string') {
        for (const token of extractNumbers(input)) pool.push(token.value);
    } else if (Array.isArray(input)) {
        for (const item of input) collectNumbers(item, pool);
    } else if (input && typeof input === 'object') {
        for (const value of Object.values(input)) collectNumbers(value, pool);
    }
    return pool;
}

/**
 * A number in the output is traceable if it equals an input number, or is a
 * valid rounding of one (at the decimals shown) within MAX_ROUNDING_ERROR.
 * Percentages may also come from fractions (0.982 → 98.2%). Rounding to the
 * "perfect" values 0, 1 and 100 is never allowed, only exact matches.
 */
export function isTraceable(token: NumberToken, pool: number[]): boolean {
    const candidates = token.isPercent ? [...pool, ...pool.map((v) => v * 100)] : pool;
    const halfStep = 0.5 * 10 ** -token.decimals + 1e-9;
    const isBoundary = [0, 1, 100].includes(Math.abs(token.value));

    return candidates.some((candidate) => {
        if (Math.abs(candidate - token.value) < 1e-9) return true;
        if (isBoundary) return false;
        if (Math.abs(candidate - token.value) > halfStep) return false;
        const relative = Math.abs(candidate - token.value) / Math.max(Math.abs(candidate), 1e-12);
        return relative <= MAX_ROUNDING_ERROR;
    });
}
