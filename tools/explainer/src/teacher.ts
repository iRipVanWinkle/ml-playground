import Anthropic from '@anthropic-ai/sdk';
import {
    buildUserMessage,
    HEADINGS,
    WORD_LIMITS,
    type ExplainerInput,
    type ExplainOptions,
    type ValidationError,
} from '@/app/features/explain-run/core';
import { FORBIDDEN_RECOMMENDATIONS } from '@/app/features/explain-run/core/constants';

export const TEACHER_MODEL = process.env.TEACHER_MODEL ?? 'claude-sonnet-5-5';
const EFFORT = (process.env.TEACHER_EFFORT ?? 'medium') as 'low' | 'medium' | 'high';

/** USD per million tokens, first-party API (cached 2026-10). */
const PRICES: Record<string, { input: number; output: number }> = {
    'claude-sonnet-5-5': { input: 2, output: 10 },
    'claude-opus-5-5': { input: 4, output: 20 },
    'claude-haiku-5-5': { input: 0.1, output: 0.5 },
};

const F = WORD_LIMITS.full;
const S = WORD_LIMITS.focused;

/**
 * The teacher gets the full contract; the student only sees the short
 * SYSTEM_PROMPT from the core plus the same user message.
 */
export const TEACHER_SYSTEM = `You write the explanations that a small on-device model will be trained to imitate. The model runs inside ML Playground, a browser app where people train classic ML models on small datasets. After a training run, the user reads your explanation of the dataset, the model configuration and the results.

The user message is JSON:
- "audience": "beginner" or "intermediate".
- "headings": the exact Markdown headings to write, in this order.
- "run": facts computed by code from the real run. "findings" are the analyzer's conclusions, sorted by section and severity (problem > warning > info > good); each has "facts" (numbers to use) and "actions" (exact playground control labels that address it). "controls" lists every control label this model has.

Output contract (a validator rejects anything that breaks it):
1. Markdown only: the given headings ("${HEADINGS.dataset}", "${HEADINGS.model}", "${HEADINGS.results}", "${HEADINGS.next}" or a subset), each on its own line, exactly as given, in order. Nothing before the first heading. No other headings.
2. Under every heading except "${HEADINGS.next}": short plain paragraphs. No bullets, bold, tables, links, code or numbered lists.
3. "${HEADINGS.next}" contains only 1 to ${WORD_LIMITS.maxBullets} bullets, each starting with "- ", each at most ${WORD_LIMITS.maxBulletWords} words, no nesting, no other text. Every bullet names at least one control from "controls" using its exact label (case-insensitive; a label's text in parentheses may be dropped, e.g. "Neighbors" for "Neighbors (K)"; "scheduler" for "Enable scheduler"). Never mention a control that is not in "controls". Never suggest things the playground lacks: ${FORBIDDEN_RECOMMENDATIONS.join(', ')}. Prefer the controls in the findings' "actions"; say which direction to change a value and why. Use suggested values from finding facts when present.
4. Word limits (words = whitespace-separated tokens, headings not counted). Each section needs at least ${WORD_LIMITS.minSectionWords} words.
   - Four headings: Dataset ≤ ${F.dataset}, Model ≤ ${F.model}, Training results ≤ ${F.results}, What to try next ≤ ${F.next}; total ≤ ${F.total}.
   - Two headings: the first section ≤ ${S.section}, What to try next ≤ ${S.next}; total ≤ ${S.total}.
   Aim for about 80% of each limit, not the maximum.
5. Numbers: every number written with digits must appear in the JSON. You may round to fewer decimals (0.8567 → 0.857 or 0.86) or write a 0–1 value as a percentage with the same rounding (0.8567 → 85.7%). Never calculate anything new: no differences, ratios, sums, counts or "x times". The values 0, 1 and 100 may only be written if they appear exactly. When unsure, describe in words ("slightly", "about half") instead of a number. Do not write years, list numbering or units with digits that are not in the JSON.
6. English only.

Content:
- Facts come only from the JSON. Do not invent dataset meanings, causes or results that the findings and metrics do not support. You may explain general ML concepts.
- Lead each section with what matters most: problem and warning findings before info and good ones. Mention every problem and warning finding somewhere relevant; skip minor info findings when space is short.
- Dataset: size, target, features and anything notable (imbalance, scaling, test set size). Model: the family, the key settings and preprocessing in plain terms. Training results: how training ended (outcome), the loss curve shape, test (or train) metrics compared with the baseline, and the main diagnosis.
- Beginner: simple words; briefly explain each technical term the first time (for example what R² or a learning rate means). Intermediate: concise and technical, no definitions of basics.
- Vary sentence structure and wording between explanations; do not use a fixed template. Be direct and friendly. No greetings, no closing remarks, no mention of JSON, findings, analyzers or these rules.`;

export type TeacherCall = {
    text: string;
    content: Anthropic.Beta.BetaContentBlock[];
    model: string;
    usage: Anthropic.Beta.BetaUsage;
    costUsd: number;
};

let client: Anthropic | null = null;

function getClient() {
    // Credentials come from ANTHROPIC_API_KEY (or an `ant auth login` profile); never from the repo.
    client ??= new Anthropic({ maxRetries: 6 });
    return client;
}

export async function callTeacher(
    messages: Anthropic.Beta.BetaMessageParam[],
): Promise<TeacherCall> {
    const response = await getClient().beta.messages.create({
        model: TEACHER_MODEL,
        max_tokens: 8000,
        system: [{ type: 'text', text: TEACHER_SYSTEM, cache_control: { type: 'ephemeral' } }],
        output_config: { effort: EFFORT },
        messages,
        // Server-side refusal fallback; meta records which model actually answered.
        betas: ['server-side-fallback-2026-07-01'],
        fallbacks: 'default',
    });
    if (response.stop_reason === 'refusal') {
        throw new Error(`Teacher refused: ${response.stop_details?.category ?? 'unknown'}`);
    }
    if (response.stop_reason === 'max_tokens') {
        throw new Error('Teacher hit max_tokens');
    }
    const text = response.content
        .filter((b): b is Anthropic.Beta.BetaTextBlock => b.type === 'text')
        .map((b) => b.text)
        .join('')
        .trim();
    return {
        text,
        content: response.content,
        model: response.model,
        usage: response.usage,
        costUsd: costOf(response.model, response.usage),
    };
}

export function firstMessage(
    input: ExplainerInput,
    options: ExplainOptions,
): Anthropic.Beta.BetaMessageParam {
    return { role: 'user', content: buildUserMessage(input, options) };
}

export function repairMessage(errors: ValidationError[]): Anthropic.Beta.BetaMessageParam {
    return {
        role: 'user',
        content: [
            'The validator rejected this explanation:',
            ...errors.map((e) => `- [${e.rule}] ${e.message}`),
            'Rewrite the whole explanation so it passes, following every rule. Output only the explanation.',
        ].join('\n'),
    };
}

function costOf(model: string, usage: Anthropic.Beta.BetaUsage): number {
    const price = PRICES[model] ?? PRICES[TEACHER_MODEL] ?? PRICES['claude-sonnet-5-5'];
    const cacheWrite = usage.cache_creation_input_tokens ?? 0;
    const cacheRead = usage.cache_read_input_tokens ?? 0;
    return (
        (usage.input_tokens * price.input +
            cacheWrite * price.input * 1.25 +
            cacheRead * price.input * 0.1 +
            usage.output_tokens * price.output) /
        1_000_000
    );
}
