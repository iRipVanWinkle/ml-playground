import { HEADINGS, SECTIONS_BY_FOCUS, WORD_LIMITS } from './constants';
import type { ExplainerInput, ExplainOptions } from './types';

export type ChatMessage = { role: 'system' | 'user' | 'assistant'; content: string };

/**
 * The student model's system prompt. Kept short: it is part of every
 * training example and every in-browser generation.
 */
export const SYSTEM_PROMPT = [
    'You explain a finished training run from ML Playground in plain English.',
    'The user message is JSON with the audience, the required headings and the run facts.',
    'Write Markdown using exactly the given headings, in order, and nothing before the first heading.',
    'Use only facts from the JSON. Every number you write must appear in the JSON; never calculate new numbers.',
    'Explain the most important findings first.',
    `Keep a full explanation under ${WORD_LIMITS.full.total} words and a single-topic one under ${WORD_LIMITS.focused.total} words.`,
    `"What to try next" has 1 to ${WORD_LIMITS.maxBullets} bullets starting with "- ", each naming one of the listed controls exactly.`,
    'For a beginner, explain terms in simple words. For an intermediate reader, be concise and technical.',
].join('\n');

export function buildUserMessage(input: ExplainerInput, options: ExplainOptions): string {
    return JSON.stringify({
        audience: options.audience,
        headings: SECTIONS_BY_FOCUS[options.focus].map((key) => HEADINGS[key]),
        run: input,
    });
}

export function buildMessages(input: ExplainerInput, options: ExplainOptions): ChatMessage[] {
    return [
        { role: 'system', content: SYSTEM_PROMPT },
        { role: 'user', content: buildUserMessage(input, options) },
    ];
}
