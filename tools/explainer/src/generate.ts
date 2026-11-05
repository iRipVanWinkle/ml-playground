/**
 * Turns headless runs into chat-format training data with the teacher model.
 *
 *   ANTHROPIC_API_KEY=... npx tsx --tsconfig tools/explainer/tsconfig.json \
 *     tools/explainer/src/generate.ts --limit 50 --max-cost 3
 *
 * run → ExplainerInput → teacher → validate → (one repair) → train/val/rejects.jsonl.
 * Resumable: examples already written are skipped. Stops before exceeding --max-cost.
 */
import { appendFileSync, existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { parseArgs } from 'node:util';
import {
    buildMessages,
    validate,
    type ExplainOptions,
    type Focus,
    type Audience,
    type ValidationError,
} from '@/app/features/explain-run/core';
import { DATA_DIR, readJsonl } from './files';
import { createRng } from './sample';
import { callTeacher, firstMessage, repairMessage, TEACHER_MODEL, TEACHER_SYSTEM } from './teacher';
import type { ChatExample, RunResult } from './types';

const { values } = parseArgs({
    options: {
        runs: { type: 'string', default: 'runs.jsonl' },
        limit: { type: 'string', default: '50' },
        'per-run': { type: 'string', default: '1' },
        seed: { type: 'string', default: '1' },
        concurrency: { type: 'string', default: '4' },
        'max-cost': { type: 'string', default: '3' },
        'val-share': { type: 'string', default: '0.1' },
        'dry-run': { type: 'boolean', default: false },
    },
});

const limit = Number(values.limit);
const perRun = Number(values['per-run']);
const maxCost = Number(values['max-cost']);
const valShare = Number(values['val-share']);
const rng = createRng(Number(values.seed));

const FOCUS_WEIGHTS = [
    ['full', 4],
    ['dataset', 2],
    ['model', 2],
    ['metrics', 2],
] as const;
const paths = {
    train: resolve(DATA_DIR, 'train.jsonl'),
    val: resolve(DATA_DIR, 'val.jsonl'),
    rejects: resolve(DATA_DIR, 'rejects.jsonl'),
    log: resolve(DATA_DIR, 'generate-log.jsonl'),
};

type Reject = {
    meta: ChatExample['meta'];
    attempts: { text: string; errors: ValidationError[] }[];
    error?: string;
};

const keyOf = (runId: string, o: ExplainOptions) => `${runId}|${o.audience}|${o.focus}`;
const done = new Set<string>();
for (const path of [paths.train, paths.val, paths.rejects]) {
    if (!existsSync(path)) continue;
    for (const row of readJsonl<{ meta: ChatExample['meta'] }>(path))
        done.add(keyOf(row.meta.runId, row.meta));
}

// ---- plan the jobs ----
const runs = readJsonl<RunResult>(resolve(DATA_DIR, values.runs));
shuffle(runs);
const jobs: { run: RunResult; options: ExplainOptions }[] = [];
for (const run of runs) {
    const used = new Set<string>();
    for (let i = 0; i < perRun && jobs.length < limit; i++) {
        let options: ExplainOptions;
        do {
            options = {
                audience: rng.pick(['beginner', 'intermediate'] as Audience[]),
                focus: rng.weighted(FOCUS_WEIGHTS) as Focus,
            };
        } while (used.has(keyOf('', options)) && used.size < 8);
        used.add(keyOf('', options));
        if (!done.has(keyOf(run.spec.id, options))) jobs.push({ run, options });
    }
    if (jobs.length >= limit) break;
}

if (values['dry-run']) {
    const { run, options } = jobs[0];
    const user = firstMessage(run.input, options).content as string;
    console.log(
        `${TEACHER_SYSTEM}\n\n----- user (${run.spec.id}, ${options.audience}/${options.focus}) -----\n${user}`,
    );
    console.log(
        `\nteacher system ≈ ${Math.round(TEACHER_SYSTEM.length / 4)} tokens, user ≈ ${Math.round(user.length / 4)} tokens; ${jobs.length} jobs planned`,
    );
    process.exit(0);
}

// ---- generate ----
let spent = 0;
let stopped = false;
const stats = { kept: 0, repaired: 0, rejected: 0, failed: 0 };
const reasons = new Map<string, number>();

async function processJob({ run, options }: (typeof jobs)[number]) {
    const meta: ChatExample['meta'] = {
        runId: run.spec.id,
        recipe: run.spec.recipe,
        family: run.spec.modelSettings.type,
        taskType: run.spec.taskType,
        dataset: run.input.dataset.name,
        findings: run.input.findings.map((f) => f.id),
        teacher: TEACHER_MODEL,
        repaired: false,
        ...options,
    };
    const attempts: Reject['attempts'] = [];
    const messages = [firstMessage(run.input, options)];

    try {
        for (let attempt = 0; attempt < 2; attempt++) {
            const call = await callTeacher(messages);
            spent += call.costUsd;
            meta.teacher = call.model;
            const result = validate(call.text, run.input, options);
            appendFileSync(
                paths.log,
                JSON.stringify({
                    runId: run.spec.id,
                    attempt,
                    model: call.model,
                    usage: call.usage,
                    costUsd: call.costUsd,
                    errors: result.errors,
                }) + '\n',
            );

            attempts.push({ text: call.text, errors: result.errors });
            if (result.ok) {
                meta.repaired = attempt > 0;
                const example: ChatExample = {
                    messages: [
                        ...buildMessages(run.input, options),
                        { role: 'assistant', content: call.text },
                    ],
                    meta,
                };
                appendFileSync(
                    isVal(run.spec.id) ? paths.val : paths.train,
                    JSON.stringify(example) + '\n',
                );
                stats.kept++;
                if (meta.repaired) stats.repaired++;
                return;
            }
            // Pass the assistant turn back unchanged (thinking blocks included), then ask for a fix.
            messages.push(
                { role: 'assistant', content: call.content },
                repairMessage(result.errors),
            );
        }
        stats.rejected++;
        for (const e of attempts.at(-1)!.errors) {
            reasons.set(e.rule, (reasons.get(e.rule) ?? 0) + 1);
        }
        appendFileSync(paths.rejects, JSON.stringify({ meta, attempts } satisfies Reject) + '\n');
    } catch (error) {
        stats.failed++;
        const message = error instanceof Error ? error.message : String(error);
        console.error(`${run.spec.id}: ${message}`);
        appendFileSync(
            paths.rejects,
            JSON.stringify({ meta, attempts, error: message } satisfies Reject) + '\n',
        );
    }
}

const queue = [...jobs];
await Promise.all(
    Array.from({ length: Number(values.concurrency) }, async () => {
        while (queue.length && !stopped) {
            if (spent >= maxCost) {
                stopped = true;
                break;
            }
            await processJob(queue.shift()!);
            const total = stats.kept + stats.rejected + stats.failed;
            process.stdout.write(
                `\r${total}/${jobs.length} kept ${stats.kept} (repaired ${stats.repaired}) rejected ${stats.rejected} failed ${stats.failed} $${spent.toFixed(2)}   `,
            );
        }
    }),
);

const total = stats.kept + stats.rejected + stats.failed;
console.log(
    `\n\nteacher ${TEACHER_MODEL}; ${total} examples, cost $${spent.toFixed(2)}${stopped ? ` (stopped at --max-cost ${maxCost})` : ''}`,
);
console.log(
    `kept ${stats.kept} (${stats.repaired} after repair), rejected ${stats.rejected}, API failures ${stats.failed}; reject rate ${total ? (((stats.rejected + stats.failed) / total) * 100).toFixed(1) : 0}%`,
);
if (reasons.size)
    console.log(
        'final-attempt reject reasons:',
        Object.fromEntries([...reasons].sort((a, b) => b[1] - a[1])),
    );

function isVal(runId: string): boolean {
    // Split by run, so no run appears in both train and val.
    let h = 2166136261;
    for (const c of runId) h = Math.imul(h ^ c.charCodeAt(0), 16777619);
    return ((h >>> 0) % 1000) / 1000 < valShare;
}

function shuffle<T>(items: T[]) {
    for (let i = items.length - 1; i > 0; i--) {
        const j = Math.floor(rng.next() * (i + 1));
        [items[i], items[j]] = [items[j], items[i]];
    }
}
