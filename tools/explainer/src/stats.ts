/**
 * Reports on generated data: distributions, duplicates and token lengths
 * with the student's tokenizer and chat template.
 *
 *   npx tsx --tsconfig tools/explainer/tsconfig.json tools/explainer/src/stats.ts [--student HuggingFaceTB/SmolLM2-360M-Instruct]
 */
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { AutoTokenizer } from '@huggingface/transformers';
import { DATA_DIR, readJsonl } from './files';
import type { ChatExample } from './types';

const { values } = parseArgs({
    options: { student: { type: 'string', default: 'HuggingFaceTB/SmolLM2-360M-Instruct' } },
});

const load = (name: string) => {
    const path = resolve(DATA_DIR, name);
    return existsSync(path) ? readJsonl<ChatExample>(path) : [];
};
const train = load('train.jsonl');
const val = load('val.jsonl');
const all = [...train, ...val];
const rejects = load('rejects.jsonl').length;

console.log(`train ${train.length}, val ${val.length}, rejects ${rejects}`);
if (!all.length) process.exit(0);

const tally = (pick: (e: ChatExample) => string | string[]) => {
    const counts = new Map<string, number>();
    for (const e of all) {
        for (const key of [pick(e)].flat()) counts.set(key, (counts.get(key) ?? 0) + 1);
    }
    return Object.fromEntries([...counts].sort((a, b) => b[1] - a[1]));
};

const breakdowns: [string, (e: ChatExample) => string | string[]][] = [
    ['findings', (e) => e.meta.findings],
    ['model families', (e) => e.meta.family],
    ['task', (e) => e.meta.taskType],
    ['focus', (e) => e.meta.focus],
    ['audience', (e) => e.meta.audience],
    ['recipe', (e) => e.meta.recipe],
    ['dataset', (e) => e.meta.dataset],
    ['repaired', (e) => String(e.meta.repaired)],
];
for (const [name, pick] of breakdowns) console.log(`\n${name}:`, tally(pick));

// Duplicates: identical prompts (same input + options) and identical outputs.
const dupes = (pick: (e: ChatExample) => string) => {
    const seen = new Map<string, number>();
    for (const e of all) seen.set(pick(e), (seen.get(pick(e)) ?? 0) + 1);
    return [...seen.values()].filter((n) => n > 1).reduce((sum, n) => sum + n - 1, 0);
};
console.log(`\nduplicate prompts: ${dupes((e) => e.messages[1].content)}`);
console.log(`duplicate outputs: ${dupes((e) => e.messages[2].content)}`);

// Token lengths, exactly as the trainer will see them.
const tokenizer = await AutoTokenizer.from_pretrained(values.student);
const countTokens = (text: string) => tokenizer.encode(text, { add_special_tokens: false }).length;
const lengths = all
    .map((e) =>
        countTokens(tokenizer.apply_chat_template(e.messages, { tokenize: false }) as string),
    )
    .sort((a, b) => a - b);
const outputLengths = all.map((e) => countTokens(e.messages[2].content)).sort((a, b) => a - b);
const pct = (xs: number[], p: number) =>
    xs[Math.min(xs.length - 1, Math.floor((p / 100) * xs.length))];

console.log(`\ntokens with ${values.student} chat template (prompt + answer):`);
console.log(
    `  min ${lengths[0]}  p50 ${pct(lengths, 50)}  p90 ${pct(lengths, 90)}  p99 ${pct(lengths, 99)}  max ${lengths.at(-1)}`,
);
console.log(
    `answer tokens: p50 ${pct(outputLengths, 50)}  p99 ${pct(outputLengths, 99)}  max ${outputLengths.at(-1)}`,
);

const bucket = 128;
const histogram = new Map<number, number>();
for (const n of lengths) {
    const start = Math.floor(n / bucket) * bucket;
    histogram.set(start, (histogram.get(start) ?? 0) + 1);
}
const widest = Math.max(...histogram.values());
for (const [start, n] of [...histogram].sort((a, b) => a[0] - b[0])) {
    const bar = '█'.repeat(Math.max(1, Math.round((n / widest) * 40)));
    console.log(
        `  ${String(start).padStart(5)}–${String(start + bucket - 1).padEnd(5)} ${bar} ${n}`,
    );
}
