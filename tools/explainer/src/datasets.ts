import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import {
    PREPARED_CLASSIFICATION_DATASETS,
    PREPARED_REGRESSION_DATASETS,
} from '@/app/features/load-dataset/constants/datasets';
import { extractFeatures } from '@/app/features/load-dataset/libs/extract-features';
import type { Dataset } from '@/app/shared/types';
import type { ExplainableTask } from './types';

export const REPO_ROOT = resolve(import.meta.dirname, '../../..');

export type DatasetEntry = {
    path: string;
    label: string;
    taskType: ExplainableTask;
};

/** The built-in datasets the explainer covers. Image sets are out of scope for v1. */
export const DATASETS: DatasetEntry[] = [
    ...PREPARED_REGRESSION_DATASETS.map((d) => ({
        path: d.value,
        label: d.label,
        taskType: 'regression' as const,
    })),
    ...PREPARED_CLASSIFICATION_DATASETS.filter((d) => !d.isImage).map((d) => ({
        path: d.value,
        label: d.label,
        taskType: 'classification' as const,
    })),
];

export type LoadOptions = {
    path: string;
    taskType: ExplainableTask;
    trainTestSplit: number;
    shuffleData: boolean;
    seed: number;
};

/** Loads a built-in dataset exactly as the DataLoader component does. */
export async function loadDataset(options: LoadOptions): Promise<Dataset> {
    const entry = DATASETS.find((d) => d.path === options.path);
    if (!entry) throw new Error(`Unknown dataset ${options.path}`);

    const text = await readFile(resolve(REPO_ROOT, 'public', options.path), 'utf8');
    const data = await extractFeatures({
        file: new File([text], 'dataset.csv'),
        shuffleData: options.shuffleData,
        trainTestSplit: options.trainTestSplit,
        taskType: options.taskType,
        seed: options.seed,
    });

    // The prediction grid only feeds decision-boundary plots; skipping it keeps runs fast.
    const { predictionInputFeatures: _grid, ...rest } = data;
    void _grid;
    return { ...rest, id: options.path, name: entry.label };
}
