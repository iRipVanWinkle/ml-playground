/**
 * Trains real playground models headlessly on sampled configs.
 *
 *   npx tsx --tsconfig tools/explainer/tsconfig.json tools/explainer/src/runs.ts --count 200 --seed 1
 *
 * Appends to data/runs.jsonl (spec + ExplainerInput per run) and saves each raw
 * report to data/reports/<id>.json.gz. Re-running with the same seed resumes.
 */
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { gzipSync } from 'node:zlib';
import { summarizeDataset } from '@/app/features/explain-run/core/dataset-stats';
import { DATASETS, loadDataset } from './datasets';
import { trainHeadless } from './headless';
import { initNodeEnv } from './node-env';
import { createRng, sampleSpec, type DatasetMeta } from './sample';
import { DATA_DIR, readJsonl } from './files';
import type { RunResult } from './types';

const { values } = parseArgs({
    options: {
        count: { type: 'string', default: '50' },
        seed: { type: 'string', default: '1' },
        out: { type: 'string', default: 'runs.jsonl' },
    },
});
const count = Number(values.count);
const seed = Number(values.seed);
const outPath = resolve(DATA_DIR, values.out);
const reportsDir = resolve(DATA_DIR, 'reports');

await initNodeEnv();
// Model code logs tensors and split timings meant for the browser console; keep stdout readable.
const print = (line: string) => process.stdout.write(line + '\n');
console.log = console.info = console.time = console.timeEnd = () => {};
mkdirSync(reportsDir, { recursive: true });

const done = new Set(
    existsSync(outPath) ? readJsonl<RunResult>(outPath).map((r) => r.spec.id) : [],
);
const metas = await datasetMetas();
const rng = createRng(seed);
writeFileSync(
    resolve(DATA_DIR, `runs-config-seed${seed}.json`),
    JSON.stringify({ count, seed, metas }, null, 2),
);

for (let i = 0; i < count; i++) {
    // Draw every spec even when skipping, so a resumed run samples the same sequence.
    const spec = sampleSpec(rng, metas, i, seed * 100_000 + i);
    spec.id = `s${seed}-${spec.id}`;
    if (done.has(spec.id)) continue;

    const { record, ...result } = await trainHeadless(spec);
    appendFileSync(outPath, JSON.stringify(result) + '\n');
    writeFileSync(
        resolve(reportsDir, `${spec.id}.json.gz`),
        gzipSync(JSON.stringify({ spec, report: record.report, error: record.error }, typedArrays)),
    );

    const findings = result.input.findings.map((f) => f.id).join(',');
    print(
        `${spec.id} ${spec.recipe.padEnd(20)} ${spec.modelSettings.type.padEnd(11)} ${spec.datasetPath.padEnd(48)} ` +
            `${String(result.ms).padStart(6)}ms ${result.input.training.outcome.padEnd(14)} ${findings}` +
            (result.error ? ` ERROR: ${result.error}` : ''),
    );
}

async function datasetMetas(): Promise<DatasetMeta[]> {
    const cachePath = resolve(DATA_DIR, 'dataset-meta.json');
    if (existsSync(cachePath)) return JSON.parse(readFileSync(cachePath, 'utf8')) as DatasetMeta[];

    const metas: DatasetMeta[] = [];
    for (const entry of DATASETS) {
        const dataset = await loadDataset({
            path: entry.path,
            taskType: entry.taskType,
            trainTestSplit: 100,
            shuffleData: false,
            seed: 0,
        });
        const summary = summarizeDataset(dataset, entry.taskType, entry.label);
        const values = [...dataset.trainInputFeatures.flat(), ...dataset.trainTargetLabels.flat()];
        metas.push({
            path: entry.path,
            taskType: entry.taskType,
            rows: summary.rows.train + summary.rows.test,
            features: summary.features,
            classes: summary.classes?.length ?? 0,
            featureScale: summary.featureScale?.ratio ?? 1,
            allPositive: values.every((v) => v > 0),
        });
    }
    writeFileSync(cachePath, JSON.stringify(metas, null, 2));
    return metas;
}

function typedArrays(_key: string, value: unknown) {
    return ArrayBuffer.isView(value) ? Array.from(value as unknown as ArrayLike<number>) : value;
}
