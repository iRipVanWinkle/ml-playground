import { DEFAULT_OPTIMIZER } from '@/app/models/defaults';
import type { ModelSettings } from '@/app/models/types';
import type { OptimizerConfig, RegularizationConfig } from '@/ml/factories';
import type { AnyTransformation, NormalizationMethod } from '@/app/shared/types';
import type { ExplainableTask, RunSpec } from './types';

/** Seeded PRNG (mulberry32): the same seed always yields the same configs. */
export function createRng(seed: number) {
    let a = seed >>> 0;
    const next = () => {
        a = (a + 0x6d2b79f5) >>> 0;
        let t = a;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    return {
        next,
        int: (min: number, max: number) => min + Math.floor(next() * (max - min + 1)),
        pick: <T>(items: readonly T[]): T => items[Math.floor(next() * items.length)],
        chance: (p: number) => next() < p,
        weighted: <T>(items: readonly (readonly [T, number])[]): T => {
            const total = items.reduce((sum, [, w]) => sum + w, 0);
            let r = next() * total;
            for (const [item, w] of items) {
                if ((r -= w) < 0) return item;
            }
            return items[items.length - 1][0];
        },
    };
}

export type Rng = ReturnType<typeof createRng>;

/** What the sampler needs to know about a dataset to build valid configs. */
export type DatasetMeta = {
    path: string;
    taskType: ExplainableTask;
    rows: number;
    features: number;
    classes: number;
    /** max(feature range) / min(feature range), like DatasetSummary.featureScale. */
    featureScale: number;
    /** Every feature and target value is positive, so a log transform works. */
    allPositive: boolean;
};

type Family = 'linear' | 'logistic' | 'neural' | 'tree' | 'knn' | 'naive-bayes';
type Draft = Omit<RunSpec, 'id' | 'seed' | 'recipe' | 'datasetPath' | 'taskType'>;

const GRADIENT: Family[] = ['linear', 'logistic', 'neural'];
const FAMILIES: Record<ExplainableTask, Family[]> = {
    regression: ['linear', 'neural', 'tree', 'knn'],
    classification: ['logistic', 'neural', 'tree', 'knn', 'naive-bayes'],
};

// KNN predicts by scanning the whole training set: 20k rows take ~45 s per run.
// A depth-2 forest of 10 trees on 20k rows did not finish in 250 s on the CPU backend.
const SLOW_ROWS = 5000;
// Iterative models on the largest datasets take 5–50 s per run, so sample them half as often.
const BIG_ROWS = 1500;

type Recipe = {
    name: string;
    weight: number;
    families: Family[];
    /** Datasets this recipe makes sense on. */
    datasetFilter?: (meta: DatasetMeta) => boolean;
    apply: (draft: Draft, rng: Rng, meta: DatasetMeta) => void;
};

const RECIPES: Recipe[] = [
    {
        name: 'sensible',
        weight: 22,
        families: [...GRADIENT, 'tree', 'knn', 'naive-bayes'],
        apply: () => {},
    },
    {
        name: 'app-defaults',
        weight: 6,
        families: [...GRADIENT, 'tree', 'knn', 'naive-bayes'],
        // The app starts with no normalization and the default optimizer.
        apply: (d, rng) => {
            d.dataSettings.normalization = 'none';
            if ('optimizer' in d.modelSettings)
                d.modelSettings.optimizer = { ...DEFAULT_OPTIMIZER };
            d.trainTestSplit = rng.pick([80, 80, 70]);
        },
    },
    {
        name: 'high-lr',
        weight: 8,
        families: GRADIENT,
        apply: (d, rng) => setOptimizer(d, { learningRate: rng.pick([0.5, 1, 2, 5, 10, 50]) }),
    },
    {
        name: 'no-normalization',
        weight: 9,
        families: [...GRADIENT, 'knn'],
        datasetFilter: (m) => m.featureScale >= 10,
        apply: (d) => {
            d.dataSettings.normalization = 'none';
        },
    },
    {
        name: 'few-iterations',
        weight: 8,
        families: GRADIENT,
        apply: (d, rng) =>
            setOptimizer(d, {
                maxIterations: rng.pick([5, 10, 20, 30]),
                learningRate: rng.pick([0.001, 0.003, 0.01]),
            }),
    },
    {
        name: 'heavy-regularization',
        weight: 6,
        families: GRADIENT,
        apply: (d, rng) => {
            const lambda = rng.pick([0.5, 1, 5, 10, 50]);
            const type = rng.pick(['l1', 'l2', 'elasticnet'] as const);
            setRegularization(
                d,
                type === 'elasticnet'
                    ? { type, lambda, alpha: rng.pick([0.2, 0.5, 0.8]) }
                    : { type, lambda },
            );
        },
    },
    {
        name: 'polynomial',
        weight: 7,
        families: ['linear', 'logistic', 'neural', 'knn'],
        datasetFilter: (m) => m.features <= 12,
        apply: (d, rng) => {
            const transformations: AnyTransformation[] = [
                { type: 'polynomial', degree: rng.int(2, 6) },
            ];
            if (rng.chance(0.25))
                transformations.push({
                    type: rng.pick(['sinusoid', 'cosinusoid', 'fourier'] as const),
                    degree: rng.int(1, 3),
                });
            d.dataSettings.transformations = transformations;
        },
    },
    {
        name: 'unlimited-tree',
        weight: 7,
        families: ['tree'],
        apply: (d, rng) =>
            setTree(d, {
                maxDepth: undefined,
                minSamplesSplit: 2,
                minSamplesLeaf: 1,
                modelVariant: rng.pick([
                    'decision',
                    'decision',
                    'bagging',
                    'forest',
                    'extra',
                ] as const),
            }),
    },
    {
        name: 'shallow-tree',
        weight: 4,
        families: ['tree'],
        apply: (d, rng) => setTree(d, { maxDepth: rng.pick([1, 2]) }),
    },
    {
        name: 'knn-k1',
        weight: 5,
        families: ['knn'],
        apply: (d) => setKnn(d, 1),
    },
    {
        name: 'knn-large-k',
        weight: 2,
        families: ['knn'],
        apply: (d, rng) => setKnn(d, rng.pick([25, 50, 75])),
    },
    {
        name: 'scheduler',
        weight: 5,
        families: GRADIENT,
        apply: (d, rng) =>
            setOptimizer(d, {
                scheduler: true,
                schedulerConfig: { s0: rng.pick([0.5, 1, 5, 20]), p: rng.pick([0.5, 1]) },
            }),
    },
    {
        name: 'split-extremes',
        weight: 5,
        families: [...GRADIENT, 'tree', 'knn', 'naive-bayes'],
        apply: (d, rng) => {
            d.trainTestSplit = rng.pick([50, 60, 95, 98, 100, 100]);
        },
    },
    {
        name: 'user-stop',
        weight: 4,
        families: GRADIENT,
        apply: (d, rng) => {
            if (!('optimizer' in d.modelSettings)) return;
            const iterations = d.modelSettings.optimizer.maxIterations;
            d.stopAfterCallbacks = Math.max(2, Math.round(iterations * rng.pick([0.1, 0.25, 0.5])));
        },
    },
    {
        name: 'tolerance-stop',
        weight: 4,
        families: GRADIENT,
        apply: (d, rng) => setOptimizer(d, { tolerance: rng.pick([0.01, 0.05, 0.1, 0.3]) }),
    },
    {
        name: 'log-transform',
        weight: 2,
        families: [...GRADIENT, 'knn'],
        apply: (d) => {
            d.dataSettings.normalization = 'log';
        },
    },
];

export function sampleSpec(rng: Rng, metas: DatasetMeta[], index: number, seed: number): RunSpec {
    const recipe = rng.weighted(RECIPES.map((r) => [r, r.weight] as const));
    const candidates = metas.filter(
        (m) => (recipe.datasetFilter?.(m) ?? true) && recipe.families.some((f) => familyFits(f, m)),
    );
    const meta = rng.weighted(candidates.map((m) => [m, m.rows > BIG_ROWS ? 0.5 : 1] as const));
    const family = rng.pick(recipe.families.filter((f) => familyFits(f, meta)));

    const draft: Draft = {
        trainTestSplit: rng.weighted([
            [80, 6],
            [70, 2],
            [90, 1],
        ] as const),
        shuffleData: true,
        modelSettings: sensibleModel(family, rng, meta),
        dataSettings: {
            normalization: rng.weighted([
                ['zscore', 6],
                ['linear', 3],
            ] as const) as NormalizationMethod,
            transformations: [],
        },
    };
    recipe.apply(draft, rng, meta);

    return {
        id: `run-${String(index).padStart(5, '0')}`,
        recipe: recipe.name,
        seed,
        datasetPath: meta.path,
        taskType: meta.taskType,
        ...draft,
    };
}

function familyFits(family: Family, meta: DatasetMeta): boolean {
    if (!FAMILIES[meta.taskType].includes(family)) return false;
    if ((family === 'knn' || family === 'tree') && meta.rows > SLOW_ROWS) return false;
    return true;
}

function sensibleModel(family: Family, rng: Rng, meta: DatasetMeta): ModelSettings {
    const regression = meta.taskType === 'regression';
    const binary = meta.classes <= 2;

    switch (family) {
        case 'linear':
            return {
                type: 'linear',
                lossFunction: rng.weighted([
                    [{ type: 'mse' }, 6],
                    [{ type: 'mae' }, 1],
                    [{ type: 'huber', delta: 1 }, 1],
                    [{ type: 'logcosh' }, 1],
                ] as const),
                optimizer: sensibleOptimizer(rng),
                regularization: sensibleRegularization(rng),
                thetaInitialization: { type: 'zeros' },
            };
        case 'logistic': {
            const classificationType = binary ? 'binary' : rng.pick(['ovr', 'softmax'] as const);
            return {
                type: 'logistic',
                classificationType,
                lossFunction: {
                    type:
                        classificationType === 'softmax'
                            ? 'categoricalCrossentropy'
                            : 'binaryCrossentropy',
                },
                optimizer: sensibleOptimizer(rng),
                regularization: sensibleRegularization(rng),
                thetaInitialization: { type: 'zeros' },
            };
        }
        case 'neural': {
            const hidden = Array.from(
                {
                    length: rng.weighted([
                        [0, 1],
                        [1, 4],
                        [2, 4],
                        [3, 1],
                    ] as const),
                },
                () => ({
                    units: rng.pick([4, 8, 16, 32]),
                    activation: rng.weighted([
                        ['relu', 4],
                        ['tanh', 2],
                        ['sigmoid', 1],
                    ] as const) as string,
                }),
            );
            const output = regression
                ? { units: 1, activation: 'linear' }
                : binary
                  ? { units: 1, activation: 'sigmoid' }
                  : { units: meta.classes, activation: 'softmax' };
            return {
                type: 'neural',
                lossFunction: {
                    type: regression
                        ? 'mse'
                        : binary
                          ? 'binaryCrossentropy'
                          : 'categoricalCrossentropy',
                },
                optimizer: sensibleOptimizer(rng, true),
                regularization: sensibleRegularization(rng),
                thetaInitialization: {
                    type: rng.pick(['xavierNormal', 'xavierUniform', 'heNormal'] as const),
                },
                layers: [...hidden, output],
            };
        }
        case 'tree': {
            const modelVariant = rng.weighted([
                ['decision', 5],
                ['forest', 2],
                ['bagging', 1],
                ['extra', 1],
            ] as const);
            return {
                type: 'tree',
                modelVariant,
                criterion: regression
                    ? { type: 'mse' }
                    : { type: rng.pick(['gini', 'entropy'] as const) },
                maxDepth: rng.pick([3, 4, 5, 6, 8]),
                minSamplesSplit: rng.pick([2, 2, 5, 10]),
                minSamplesLeaf: rng.pick([1, 1, 2, 5]),
                // Ensembles on big datasets are slow headless; keep them small there.
                estimators: meta.rows > 2000 ? rng.pick([5, 10]) : rng.pick([5, 10, 20]),
                maxFeatures: Math.max(1, rng.int(1, Math.min(meta.features, 4))),
                numRandomThresholds: rng.pick([1, 3, 5]),
            };
        }
        case 'knn':
            return {
                type: 'knn',
                k: rng.pick([3, 5, 5, 7, 9, 15]),
                weights: rng.pick(['uniform', 'distance'] as const),
                distance: {
                    type: rng.weighted([
                        ['euclidean', 4],
                        ['manhattan', 2],
                        ['cosine', 1],
                    ] as const),
                },
            };
        case 'naive-bayes':
            return { type: 'naive-bayes', variant: rng.pick(['gaussian', 'quadratic'] as const) };
    }
}

function sensibleOptimizer(rng: Rng, neural = false): OptimizerConfig {
    const base = {
        maxIterations: rng.pick([100, 200, 300, 500]),
        tolerance: rng.weighted([
            [DEFAULT_OPTIMIZER.tolerance, 4],
            [undefined, 1],
        ] as const),
        scheduler: false,
        schedulerConfig: { ...DEFAULT_OPTIMIZER.schedulerConfig },
    };
    const type = rng.weighted([
        ['batch', neural ? 2 : 4],
        ['sgd', 2],
        ['momentum', 2],
        ['adam', neural ? 4 : 2],
    ] as const);
    switch (type) {
        case 'batch':
            return { ...base, type, learningRate: rng.pick([0.01, 0.03, 0.1, 0.3]) };
        case 'sgd':
            return {
                ...base,
                type,
                learningRate: rng.pick([0.005, 0.01, 0.03, 0.1]),
                batchSize: rng.pick([16, 32, 64]),
            };
        case 'momentum':
            return { ...base, type, learningRate: rng.pick([0.005, 0.01, 0.03]), beta: 0.9 };
        case 'adam':
            return {
                ...base,
                type,
                learningRate: rng.pick([0.001, 0.003, 0.01, 0.03]),
                beta1: 0.9,
                beta2: 0.999,
            };
    }
}

function sensibleRegularization(rng: Rng): RegularizationConfig {
    return rng.weighted([
        [{ type: 'none' }, 6],
        [{ type: 'l2', lambda: rng.pick([0.001, 0.01, 0.05]) }, 2],
        [{ type: 'l1', lambda: rng.pick([0.001, 0.01]) }, 1],
    ] as const);
}

function setOptimizer(d: Draft, patch: Partial<OptimizerConfig>) {
    if ('optimizer' in d.modelSettings) {
        d.modelSettings.optimizer = { ...d.modelSettings.optimizer, ...patch } as OptimizerConfig;
    }
}

function setRegularization(d: Draft, regularization: RegularizationConfig) {
    if ('regularization' in d.modelSettings) d.modelSettings.regularization = regularization;
}

function setTree(d: Draft, patch: Partial<Extract<ModelSettings, { type: 'tree' }>>) {
    if (d.modelSettings.type === 'tree') Object.assign(d.modelSettings, patch);
}

function setKnn(d: Draft, k: number) {
    if (d.modelSettings.type === 'knn') d.modelSettings.k = k;
}
