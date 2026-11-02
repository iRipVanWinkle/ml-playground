import {
    CONTROLS,
    FORBIDDEN_RECOMMENDATIONS,
    HEADINGS,
    SECTIONS_BY_FOCUS,
    WORD_LIMITS,
    type SectionKey,
} from './constants';
import { collectNumbers, extractNumbers, isTraceable } from './numbers';
import type { ExplainerInput, ExplainOptions, ValidationError, ValidationResult } from './types';

/** Labels specific enough that mentioning one for the wrong model is a real mistake. */
const DISTINCTIVE_CONTROLS: string[] = [
    CONTROLS.learningRate,
    CONTROLS.maxIterations,
    CONTROLS.tolerance,
    CONTROLS.scheduler,
    CONTROLS.batchSize,
    CONTROLS.lambda,
    CONTROLS.classificationType,
    CONTROLS.maxDepth,
    CONTROLS.minSamplesSplit,
    CONTROLS.minSamplesLeaf,
    CONTROLS.estimators,
    CONTROLS.maxFeatures,
    CONTROLS.neighbors,
];

// The explanation must be English. Greek is allowed: λ and α are common in ML text.
const NON_LATIN_RE =
    /[\p{Script=Cyrillic}\p{Script=Arabic}\p{Script=Hebrew}\p{Script=Devanagari}\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u;

type Section = { key: SectionKey | null; heading: string; lines: string[] };

export function countWords(text: string): number {
    return text.split(/\s+/).filter((w) => /[\p{L}\p{N}]/u.test(w)).length;
}

export function controlAliases(label: string): string[] {
    const base = label
        .replace(/\s*\(.*?\)\s*/g, ' ')
        .replace(/^Enable /, '')
        .trim();
    // "Layers" also matches "layer", "Transformations" matches "transformation"
    const singular = /^\w+s$/.test(base) ? base.slice(0, -1) : base;
    return [...new Set([label, base, singular].map((s) => s.toLowerCase()))];
}

function mentions(text: string, label: string): boolean {
    const lower = text.toLowerCase();
    return controlAliases(label).some((alias) => lower.includes(alias));
}

export function validate(
    text: string,
    input: ExplainerInput,
    options: ExplainOptions,
): ValidationResult {
    const errors: ValidationError[] = [];
    const fail = (rule: string, message: string) => errors.push({ rule, message });

    const normalized = text.replace(/\r\n?/g, '\n').trim();
    const lines = normalized.split('\n');

    if (!normalized) fail('empty', 'The explanation is empty.');
    if (NON_LATIN_RE.test(normalized)) fail('english', 'The explanation must be in English.');
    if (normalized.includes('```')) fail('format', 'Code blocks are not allowed.');
    if (/\[[^\]]+\]\([^)]+\)/.test(normalized)) fail('format', 'Links are not allowed.');
    if (lines.some((l) => /^\s*\|.*\|\s*$/.test(l))) fail('format', 'Tables are not allowed.');
    if (lines.some((l) => /^\s*\d+[.)]\s/.test(l)))
        fail('format', 'Numbered lists are not allowed; use "- " bullets.');
    if (lines.some((l) => /^\s+[-*]\s/.test(l))) fail('format', 'Nested bullets are not allowed.');
    if (lines.some((l) => /^\s*\*\s/.test(l))) fail('format', 'Bullets must start with "- ".');

    // ---- sections ----
    const sections: Section[] = [];
    let preamble = '';
    for (const line of lines) {
        if (/^#/.test(line)) {
            const heading = line.trim();
            const key =
                (Object.keys(HEADINGS) as SectionKey[]).find((k) => HEADINGS[k] === heading) ??
                null;
            if (!key) fail('headings', `Unexpected heading "${heading}".`);
            sections.push({ key, heading, lines: [] });
        } else if (sections.length) {
            sections[sections.length - 1].lines.push(line);
        } else {
            preamble += line;
        }
    }
    if (preamble.trim()) fail('headings', 'Text before the first heading is not allowed.');

    const expected = SECTIONS_BY_FOCUS[options.focus];
    const actual = sections.map((s) => s.key);
    if (expected.join() !== actual.join()) {
        fail(
            'headings',
            `Expected headings ${expected.map((k) => `"${HEADINGS[k]}"`).join(', ')} in this order.`,
        );
    }

    // ---- word limits ----
    const sectionStats = sections.map((s) => ({
        heading: s.heading,
        words: countWords(s.lines.join('\n')),
    }));
    const totalWords = sectionStats.reduce((sum, s) => sum + s.words, 0);
    const limits = sectionLimits(options);

    sections.forEach((section, i) => {
        if (!section.key) return;
        const words = sectionStats[i].words;
        if (words < WORD_LIMITS.minSectionWords) {
            fail('length', `Section "${section.heading}" is too short (${words} words).`);
        }
        if (words > limits[section.key]) {
            fail(
                'length',
                `Section "${section.heading}" has ${words} words; limit is ${limits[section.key]}.`,
            );
        }
    });
    if (totalWords > limits.total) {
        fail('length', `The explanation has ${totalWords} words; limit is ${limits.total}.`);
    }

    // ---- recommendations ----
    const next = sections.find((s) => s.key === 'next');
    if (next) validateRecommendations(next, input, fail);

    // ---- numbers ----
    const pool = collectNumbers(input);
    const body = sections.flatMap((s) => s.lines).join('\n');
    const numbers = extractNumbers(body).map((n) => ({
        token: n.token,
        traceable: isTraceable(n, pool),
    }));
    const untraceable = numbers.filter((n) => !n.traceable).map((n) => n.token);
    if (untraceable.length) {
        fail('numbers', `Numbers not found in the input: ${[...new Set(untraceable)].join(', ')}.`);
    }

    return {
        ok: errors.length === 0,
        errors,
        stats: { words: totalWords, sections: sectionStats, numbers },
    };
}

function sectionLimits(options: ExplainOptions): Record<SectionKey | 'total', number> {
    if (options.focus === 'full') return WORD_LIMITS.full;
    const { section, next, total } = WORD_LIMITS.focused;
    return { dataset: section, model: section, results: section, next, total };
}

function validateRecommendations(
    section: Section,
    input: ExplainerInput,
    fail: (rule: string, message: string) => void,
) {
    const lines = section.lines.filter((l) => l.trim());
    const bullets = lines.filter((l) => l.startsWith('- '));

    if (bullets.length !== lines.length) {
        fail('recommendations', '"What to try next" must contain only "- " bullets.');
    }
    if (bullets.length < 1 || bullets.length > WORD_LIMITS.maxBullets) {
        fail('recommendations', `"What to try next" needs 1 to ${WORD_LIMITS.maxBullets} bullets.`);
    }

    const unavailable = DISTINCTIVE_CONTROLS.filter((c) => !input.controls.includes(c));

    for (const bullet of bullets) {
        const words = countWords(bullet);
        if (words > WORD_LIMITS.maxBulletWords) {
            fail(
                'recommendations',
                `Bullet has ${words} words; limit is ${WORD_LIMITS.maxBulletWords}.`,
            );
        }
        if (!input.controls.some((control) => mentions(bullet, control))) {
            fail('recommendations', `Bullet does not name a playground control: "${bullet}".`);
        }
        const wrong = unavailable.filter((control) => mentions(bullet, control));
        if (wrong.length) {
            fail(
                'recommendations',
                `Bullet names controls this model does not have: ${wrong.join(', ')}.`,
            );
        }
        const forbidden = FORBIDDEN_RECOMMENDATIONS.filter((term) =>
            bullet.toLowerCase().includes(term),
        );
        if (forbidden.length) {
            fail(
                'recommendations',
                `Bullet recommends something the playground lacks: ${forbidden.join(', ')}.`,
            );
        }
    }
}
