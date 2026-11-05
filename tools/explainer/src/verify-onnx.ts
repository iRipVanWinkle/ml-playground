/**
 * Runs the exported ONNX model with Transformers.js in Node on val rows and compares the validator
 * pass rate with the Python model on the same rows.
 *
 *   npx tsx --tsconfig tools/explainer/tsconfig.json tools/explainer/src/verify-onnx.ts \
 *       --model tools/explainer/export/outputs/model --dtype q4 --count 10
 */
import { pipeline, env } from '@huggingface/transformers';
import { dirname, basename, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { validate } from '@/app/features/explain-run/core';
import type { ExplainOptions } from '@/app/features/explain-run/core';
import { DATA_DIR, readJsonl } from './files';
import type { ChatExample, RunResult } from './types';

const { values } = parseArgs({
    options: {
        model: { type: 'string' },
        dtype: { type: 'string', default: 'q4' },
        count: { type: 'string', default: '10' },
        python: { type: 'string', default: 'tools/explainer/train/outputs/eval/finetuned-results.jsonl' },
    },
});
if (!values.model) {
    console.error('usage: verify-onnx --model <dir> [--dtype q4|q8] [--count 10]');
    process.exit(2);
}

const modelDir = resolve(values.model);
env.allowLocalModels = true;
env.allowRemoteModels = false;
env.localModelPath = dirname(modelDir);

const runs = new Map(
    readJsonl<RunResult>(resolve(DATA_DIR, 'runs.jsonl')).map((run) => [run.spec.id, run]),
);
const pythonResults = new Map(
    readJsonl<{ id: string; ok: boolean }>(resolve(values.python)).map((row) => [row.id, row.ok]),
);

const val = readJsonl<ChatExample>(resolve(DATA_DIR, 'val.jsonl'));
const step = Math.floor(val.length / Number(values.count));
const rows = Array.from({ length: Number(values.count) }, (_, i) => val[i * step]);

const started = performance.now();
const generator = await pipeline('text-generation', basename(modelDir), {
    dtype: values.dtype as 'q4' | 'q8',
});
console.log(`loaded ${values.dtype} in ${((performance.now() - started) / 1000).toFixed(1)}s`);

let nodePass = 0;
let pythonPass = 0;
for (const row of rows) {
    const id = `${row.meta.runId}|${row.meta.audience}|${row.meta.focus}`;
    const options = { audience: row.meta.audience, focus: row.meta.focus } as ExplainOptions;
    const t0 = performance.now();
    const output = (await generator(row.messages.slice(0, -1), {
        max_new_tokens: 520,
        do_sample: false,
    })) as { generated_text: { role: string; content: string }[] }[];
    const text = output[0].generated_text.at(-1)!.content.trim();
    const result = validate(text, runs.get(row.meta.runId)!.input, options);
    const python = pythonResults.get(id) ?? false;
    if (!result.ok && process.env.SHOW_FAIL) console.log(text.slice(0, 700));
    nodePass += result.ok ? 1 : 0;
    pythonPass += python ? 1 : 0;
    console.log(
        `${id.padEnd(48)} node ${result.ok ? 'pass' : 'FAIL'} python ${python ? 'pass' : 'FAIL'} ` +
            `${((performance.now() - t0) / 1000).toFixed(1)}s ${result.errors.map((e) => e.rule).join(',')}`,
    );
}
console.log(`${values.dtype}: node ${nodePass}/${rows.length}, python ${pythonPass}/${rows.length}`);
