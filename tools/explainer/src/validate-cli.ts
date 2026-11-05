/**
 * Runs the shared validator (and the template renderer) over JSONL, so Python evaluation
 * never re-implements the rules.
 *
 *   validate  rows {id, text}  → per-row results + summary
 *   render    val.jsonl rows   → rows {id, text} from the deterministic template
 *
 *   npx tsx --tsconfig tools/explainer/tsconfig.json tools/explainer/src/validate-cli.ts \
 *       validate --in predictions.jsonl --out results.jsonl
 *   npx tsx ... render --in data/val.jsonl --out data/template-val.jsonl
 *
 * A row's id is "<runId>|<audience>|<focus>"; the run's ExplainerInput is looked up in data/runs.jsonl.
 */
import { writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { renderTemplate, validate } from '@/app/features/explain-run/core';
import type { ExplainOptions } from '@/app/features/explain-run/core';
import { DATA_DIR, readJsonl, toJsonl } from './files';
import type { ChatExample, RunResult } from './types';

const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
        in: { type: 'string' },
        out: { type: 'string' },
        runs: { type: 'string', default: 'runs.jsonl' },
    },
});

const command = positionals[0];
if (!values.in || !values.out || (command !== 'validate' && command !== 'render')) {
    console.error('usage: validate-cli <validate|render> --in <file.jsonl> --out <file.jsonl>');
    process.exit(2);
}

const runs = new Map(
    readJsonl<RunResult>(resolve(DATA_DIR, values.runs)).map((run) => [run.spec.id, run]),
);

function parseId(id: string): { run: RunResult; options: ExplainOptions } {
    const [runId, audience, focus] = id.split('|');
    const run = runs.get(runId);
    if (!run) throw new Error(`Unknown run ${runId}`);
    return { run, options: { audience, focus } as ExplainOptions };
}

if (command === 'render') {
    const rows = readJsonl<ChatExample>(resolve(values.in)).map((example) => {
        const id = `${example.meta.runId}|${example.meta.audience}|${example.meta.focus}`;
        const { run, options } = parseId(id);
        return { id, text: renderTemplate(run.input, options) };
    });
    writeFileSync(resolve(values.out), toJsonl(rows));
    console.log(`rendered ${rows.length} template explanations`);
    process.exit(0);
}

type Prediction = { id: string; text: string };
const results = readJsonl<Prediction>(resolve(values.in)).map(({ id, text }) => {
    const { run, options } = parseId(id);
    const result = validate(text, run.input, options);
    return {
        id,
        ok: result.ok,
        rules: [...new Set(result.errors.map((e) => e.rule))],
        errors: result.errors,
        words: result.stats.words,
        family: run.spec.modelSettings.type,
        focus: options.focus,
        audience: options.audience,
    };
});
writeFileSync(resolve(values.out), toJsonl(results));

function passRate(rows: typeof results) {
    return rows.length ? rows.filter((r) => r.ok).length / rows.length : 0;
}
function group(key: 'family' | 'focus' | 'audience') {
    const groups: Record<string, { n: number; passRate: number }> = {};
    for (const name of new Set(results.map((r) => r[key]))) {
        const rows = results.filter((r) => r[key] === name);
        groups[name] = { n: rows.length, passRate: passRate(rows) };
    }
    return groups;
}
const rules: Record<string, number> = {};
for (const row of results) for (const rule of row.rules) rules[rule] = (rules[rule] ?? 0) + 1;

console.log(
    JSON.stringify({
        n: results.length,
        passRate: passRate(results),
        meanWords: results.reduce((sum, r) => sum + r.words, 0) / (results.length || 1),
        byFocus: group('focus'),
        byFamily: group('family'),
        byAudience: group('audience'),
        failedRules: rules,
    }),
);
