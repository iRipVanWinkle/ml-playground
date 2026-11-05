/**
 * Teacher-as-judge: scores finding coverage and faithfulness (1-5) on a seeded sample of val rows.
 *
 *   ANTHROPIC_API_KEY=... npx tsx --tsconfig tools/explainer/tsconfig.json tools/explainer/src/judge.ts \
 *       --system finetuned --in train/outputs/eval/finetuned.jsonl --out train/outputs/eval/finetuned-judge.jsonl
 *
 * Reuses the first N sampled ids (same seed) for every system so the scores are comparable.
 */
import Anthropic from '@anthropic-ai/sdk';
import { appendFileSync, existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { buildUserMessage } from '@/app/features/explain-run/core';
import type { ExplainOptions } from '@/app/features/explain-run/core';
import { DATA_DIR, readJsonl } from './files';
import { createRng } from './sample';
import { TEACHER_MODEL } from './teacher';
import type { RunResult } from './types';

const { values } = parseArgs({
    options: {
        in: { type: 'string' },
        out: { type: 'string' },
        sample: { type: 'string', default: '100' },
        seed: { type: 'string', default: '7' },
        concurrency: { type: 'string', default: '4' },
        'max-cost': { type: 'string', default: '1.5' },
    },
});
if (!values.in || !values.out) {
    console.error('usage: judge --in <predictions.jsonl> --out <judge.jsonl>');
    process.exit(2);
}

const PRICE = { input: 2, output: 10 }; // USD per million tokens, claude-sonnet-5-5
const maxCost = Number(values['max-cost']);

const JUDGE_SYSTEM = `You grade explanations written by a small model for ML Playground, a browser app where people train classic ML models.

You get the facts of one training run as JSON (the "findings" list is what code computed as the important conclusions) and the explanation to grade. Score two things from 1 to 5:

coverage: does the explanation mention the problem and warning findings, and the key good/info ones, in the sections where they belong?
 5 = every problem/warning finding is covered and the main metrics are reported; 3 = about half are covered; 1 = nearly none.
faithfulness: is every claim supported by the JSON, with no invented facts, wrong numbers, wrong diagnosis, or advice that contradicts the findings?
 5 = fully supported; 3 = one clear mistake or unsupported claim; 1 = mostly wrong or invented.

Reply with only JSON: {"coverage": <1-5>, "faithfulness": <1-5>, "note": "<one short sentence naming the biggest flaw, or 'none'>"}`;

type Prediction = { id: string; text: string };
const predictions = new Map(
    readJsonl<Prediction>(resolve(values.in)).map((row) => [row.id, row.text]),
);
const runs = new Map(
    readJsonl<RunResult>(resolve(DATA_DIR, 'runs.jsonl')).map((run) => [run.spec.id, run]),
);

// Every system is judged on the same ids: sample from the sorted, shared id list.
const ids = [...predictions.keys()].sort();
const rng = createRng(Number(values.seed));
for (let i = ids.length - 1; i > 0; i--) {
    const j = Math.floor(rng.next() * (i + 1));
    [ids[i], ids[j]] = [ids[j], ids[i]];
}
const sample = ids.slice(0, Number(values.sample));

const outPath = resolve(values.out);
const done = new Set(
    existsSync(outPath) ? readJsonl<{ id: string }>(outPath).map((row) => row.id) : [],
);
const queue = sample.filter((id) => !done.has(id));

const client = new Anthropic({ maxRetries: 6 });
let spent = 0;

async function judge(id: string) {
    const [runId, audience, focus] = id.split('|');
    const run = runs.get(runId)!;
    const options = { audience, focus } as ExplainOptions;
    const response = await client.messages.create({
        model: TEACHER_MODEL,
        max_tokens: 1500,
        system: JUDGE_SYSTEM,
        messages: [
            {
                role: 'user',
                content: `Run facts:\n${buildUserMessage(run.input, options)}\n\nExplanation to grade:\n${predictions.get(id)}`,
            },
        ],
    });
    spent +=
        (response.usage.input_tokens * PRICE.input + response.usage.output_tokens * PRICE.output) /
        1_000_000;
    const text = response.content.map((b) => (b.type === 'text' ? b.text : '')).join('');
    if (response.stop_reason !== 'end_turn')
        throw new Error(`stop_reason ${response.stop_reason}, got: ${text.slice(0, 120)}`);
    const scores = JSON.parse(text.slice(text.indexOf('{'), text.lastIndexOf('}') + 1)) as {
        coverage: number;
        faithfulness: number;
        note: string;
    };
    appendFileSync(outPath, JSON.stringify({ id, ...scores }) + '\n');
}

await Promise.all(
    Array.from({ length: Number(values.concurrency) }, async () => {
        while (queue.length && spent < maxCost) {
            const id = queue.shift()!;
            try {
                await judge(id);
            } catch (error) {
                console.error(`${id}: ${error instanceof Error ? error.message : error}`);
            }
        }
    }),
);
console.log(`judged ${sample.length - queue.length}/${sample.length}, cost $${spent.toFixed(2)}`);
