import type { ModelSettings } from '@/app/models/types';
import type { TransformationSettings } from '@/app/shared/types';
import type { ExplainerInput, ExplainOptions } from '@/app/features/explain-run/core';

export type ExplainableTask = 'regression' | 'classification';

/** Everything needed to reproduce one headless run. Saved next to its results. */
export type RunSpec = {
    id: string;
    /** The sampler recipe that produced this config, e.g. "high-lr". */
    recipe: string;
    seed: number;
    datasetPath: string;
    taskType: ExplainableTask;
    trainTestSplit: number;
    shuffleData: boolean;
    modelSettings: ModelSettings;
    dataSettings: TransformationSettings;
    /** Simulates the Stop button: stop after this many training callbacks. */
    stopAfterCallbacks?: number;
};

export type RunResult = {
    spec: RunSpec;
    ms: number;
    callbacks: number;
    error?: string;
    input: ExplainerInput;
};

export type ExampleMeta = {
    runId: string;
    recipe: string;
    family: ModelSettings['type'];
    taskType: ExplainableTask;
    dataset: string;
    findings: string[];
    teacher: string;
    repaired: boolean;
} & ExplainOptions;

export type ChatExample = {
    messages: { role: 'system' | 'user' | 'assistant'; content: string }[];
    meta: ExampleMeta;
};
