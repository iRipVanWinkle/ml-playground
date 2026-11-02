/**
 * Builders for realistic RunRecords used by the core's unit tests.
 * Shapes follow the real TrainingReport types; values are hand-picked.
 */
import type { ModelSettings, TrainingReport } from '@/app/models/types';
import type { Dataset, TaskType, TransformationSettings } from '@/app/shared/types';
import type { TreeNode } from '@/ml/types';
import type { RunRecord } from './types';

type Matrix = { array: Float32Array; shape: [number, number] };
const emptyMatrix = (): Matrix => ({ array: new Float32Array(), shape: [0, 0] });

export type DatasetOptions = {
    task: 'regression' | 'classification';
    train?: number;
    test?: number;
    features?: number;
    /** Train rows per class (classification). */
    classCounts?: number[];
    /** Value range per feature; defaults to 1 for all. */
    ranges?: number[];
    isImage?: boolean;
};

export function makeDataset(options: DatasetOptions): Dataset {
    const { task, train = 120, test = 30, features = 2, isImage = false } = options;
    const ranges = options.ranges ?? Array(features).fill(1);
    const row = (i: number) =>
        Array.from({ length: features }, (_, j) => (((i * 31 + j * 17) % 97) / 96) * ranges[j]);

    const classCounts = options.classCounts ?? [train / 2, train / 2];
    const trainLabels =
        task === 'classification'
            ? classCounts.flatMap((count, label) => Array(count).fill(label))
            : Array.from({ length: train }, (_, i) => row(i).reduce((a, b) => a + b, 0) + (i % 3));
    const testLabels =
        task === 'classification'
            ? Array.from({ length: test }, (_, i) => labelForShare(i / test, classCounts))
            : Array.from({ length: test }, (_, i) => row(train + i).reduce((a, b) => a + b, 0));

    return {
        id: './data/fixture.csv',
        trainInputFeatures: Array.from({ length: trainLabels.length }, (_, i) => row(i)),
        trainTargetLabels: trainLabels.map((y) => [y]),
        testInputFeatures: Array.from({ length: test }, (_, i) => row(train + i)),
        testTargetLabels: testLabels.map((y) => [y]),
        xMin: Array(features).fill(0),
        xMax: ranges,
        headers: ['target', ...Array.from({ length: features }, (_, j) => `x${j + 1}`)],
        categories:
            task === 'classification'
                ? classCounts.map((_, i) => `class ${String.fromCharCode(65 + i)}`)
                : undefined,
        isImage,
    };
}

function labelForShare(share: number, counts: number[]): number {
    const total = counts.reduce((a, b) => a + b, 0);
    let acc = 0;
    for (let label = 0; label < counts.length; label++) {
        acc += counts[label] / total;
        if (share < acc) return label;
    }
    return counts.length - 1;
}

/* ---------------- curves ---------------- */

export function decaying(n: number, from: number, to: number, rate = 5): number[] {
    return Array.from({ length: n }, (_, i) => to + (from - to) * Math.exp((-rate * i) / n));
}

export function zigzag(n: number, base: number): number[] {
    return Array.from({ length: n }, (_, i) => base * (1 + (i % 2 ? 0.4 : 0) - i / (4 * n)));
}

/* ---------------- metrics ---------------- */

export function confusion(matrix: number[][]) {
    const k = matrix.length;
    const total = matrix.flat().reduce((a, b) => a + b, 0);
    const trace = matrix.reduce((a, row, i) => a + row[i], 0);
    const rows = matrix.map((r) => r.reduce((a, b) => a + b, 0));
    const cols = matrix[0].map((_, j) => matrix.reduce((a, r) => a + r[j], 0));
    const f1s = matrix.map((_, i) => {
        const p = cols[i] ? matrix[i][i] / cols[i] : 0;
        const r = rows[i] ? matrix[i][i] / rows[i] : 0;
        return p + r ? (2 * p * r) / (p + r) : 0;
    });
    const sumPT = rows.reduce((a, t, i) => a + t * cols[i], 0);
    const mcc =
        (trace * total - sumPT) /
        Math.sqrt(
            (total ** 2 - cols.reduce((a, p) => a + p * p, 0)) *
                (total ** 2 - rows.reduce((a, t) => a + t * t, 0)),
        );
    const accuracy = trace / total;
    const macroF1 = f1s.reduce((a, b) => a + b, 0) / k;

    return {
        matrix,
        metrics:
            k === 2
                ? {
                      type: 'binary' as const,
                      accuracy,
                      mcc,
                      cohensKappa: mcc,
                      precision: 0,
                      recall: 0,
                      f1: f1s[1],
                  }
                : {
                      type: 'multiclass' as const,
                      accuracy,
                      mcc,
                      cohensKappa: mcc,
                      macroPrecision: 0,
                      macroRecall: 0,
                      macroF1,
                      weightedPrecision: 0,
                      weightedRecall: 0,
                      weightedF1: macroF1,
                  },
    };
}

const roc = (auc: number) => ({
    type: 'binary' as const,
    auc,
    fpr: new Float32Array(),
    tpr: new Float32Array(),
    thresholds: new Float32Array(),
    youdenOptimalIndex: null,
    closestToCornerIndex: null,
});

type RegressionScores = { r2: number; rmse: number; mae: number; mse?: number };

export function regressionReport(
    type: 'linear' | 'neural' | 'tree' | 'knn',
    train: RegressionScores | null,
    test: RegressionScores | null,
    extra: Record<string, unknown> = {},
): TrainingReport {
    const scores = (s: RegressionScores | null) =>
        s ? { mse: s.rmse ** 2, ...s } : { mae: null, mse: null, rmse: null, r2: null };
    return {
        type,
        taskType: 'regression',
        trainPredictedLabels: emptyMatrix(),
        theta: emptyMatrix(),
        trainMetrics: scores(train),
        testMetrics: test ? scores(test) : undefined,
        trainResiduals: emptyMatrix(),
        ...extra,
    } as unknown as TrainingReport;
}

export function classificationReport(
    type: 'logistic' | 'neural' | 'tree' | 'knn' | 'naive-bayes',
    train: number[][],
    test: number[][] | null,
    extra: Record<string, unknown> = {},
): TrainingReport {
    return {
        type,
        taskType: 'classification',
        trainPredictedLabels: emptyMatrix(),
        theta: emptyMatrix(),
        trainConfusionMatrix: confusion(train),
        testConfusionMatrix: test ? confusion(test) : undefined,
        trainRocCurve: roc(0.9),
        testRocCurve: test ? roc(0.85) : undefined,
        ...extra,
    } as unknown as TrainingReport;
}

/* ---------------- settings ---------------- */

export const optimizer = (overrides: Record<string, unknown> = {}) => ({
    type: 'batch' as const,
    maxIterations: 100,
    tolerance: 0.0001,
    learningRate: 0.01,
    scheduler: false,
    schedulerConfig: { s0: 1, p: 0.5 },
    ...overrides,
});

export const linearSettings = (overrides: Record<string, unknown> = {}): ModelSettings =>
    ({
        type: 'linear',
        lossFunction: { type: 'mse' },
        optimizer: optimizer(),
        regularization: { type: 'none' },
        thetaInitialization: { type: 'zeros' },
        ...overrides,
    }) as ModelSettings;

export const logisticSettings = (overrides: Record<string, unknown> = {}): ModelSettings =>
    ({
        type: 'logistic',
        classificationType: 'binary',
        lossFunction: { type: 'binaryCrossentropy' },
        optimizer: optimizer(),
        regularization: { type: 'none' },
        thetaInitialization: { type: 'zeros' },
        ...overrides,
    }) as ModelSettings;

export const neuralSettings = (overrides: Record<string, unknown> = {}): ModelSettings =>
    ({
        type: 'neural',
        lossFunction: { type: 'binaryCrossentropy' },
        optimizer: optimizer({ type: 'adam', beta1: 0.9, beta2: 0.999 }),
        regularization: { type: 'none' },
        thetaInitialization: { type: 'xavierNormal' },
        layers: [
            { units: 8, activation: 'relu' },
            { units: 1, activation: 'sigmoid' },
        ],
        ...overrides,
    }) as ModelSettings;

export const treeSettings = (overrides: Record<string, unknown> = {}): ModelSettings =>
    ({
        type: 'tree',
        modelVariant: 'decision',
        criterion: { type: 'gini' },
        maxDepth: 5,
        minSamplesSplit: 2,
        minSamplesLeaf: 1,
        estimators: 10,
        maxFeatures: 1,
        numRandomThresholds: 1,
        ...overrides,
    }) as ModelSettings;

export const knnSettings = (k = 5): ModelSettings => ({
    type: 'knn',
    k,
    weights: 'uniform',
    distance: { type: 'euclidean' },
});

export const naiveBayesSettings = (): ModelSettings => ({
    type: 'naive-bayes',
    variant: 'gaussian',
});

export function tree(depth: number): TreeNode {
    if (depth === 0)
        return { leftChild: null, rightChild: null, featureIndex: null, threshold: null, value: 0 };
    return {
        leftChild: tree(depth - 1),
        rightChild: tree(depth - 1),
        featureIndex: 0,
        threshold: 0.5,
        value: 0,
    };
}

/* ---------------- runs ---------------- */

export function makeRun(options: {
    task?: TaskType;
    model: ModelSettings;
    dataset: Dataset;
    report: TrainingReport;
    data?: Partial<TransformationSettings>;
    stoppedByUser?: boolean;
    error?: string;
}): RunRecord {
    return {
        settings: {
            taskType: options.task ?? options.report.taskType,
            modelSettings: options.model,
            systemSettings: { backend: 'cpu', randomSeed: 42 },
            dataSettings: { normalization: 'zscore', transformations: [], ...options.data },
            dataset: options.dataset,
        },
        report: options.report,
        datasetName: 'Fixture data',
        stoppedByUser: options.stoppedByUser,
        error: options.error,
    };
}

/* ---------------- scenarios ---------------- */

const withNaN = (curve: number[]) => [...curve, Number.NaN];

/** Runs that together trigger every finding. */
export const SCENARIOS: Record<string, () => RunRecord> = {
    linearGood: () =>
        makeRun({
            model: linearSettings(),
            dataset: makeDataset({ task: 'regression', train: 400, test: 100 }),
            report: regressionReport(
                'linear',
                { r2: 0.851, rmse: 1.2, mae: 0.9 },
                { r2: 0.832, rmse: 1.3, mae: 1.0 },
                {
                    trainLossHistory: [decaying(100, 10, 1, 40)],
                    iteration: 100,
                    optimizerLoss: 1,
                    trainLoss: 1,
                },
            ),
        }),
    /** Mirrors a real run: happiness dataset, default linear settings, 100 iterations. */
    linearHappinessUnderfit: () =>
        makeRun({
            model: linearSettings(),
            data: { normalization: 'none' },
            dataset: makeDataset({ task: 'regression', train: 124, test: 31, features: 1 }),
            report: regressionReport(
                'linear',
                { r2: 0.249, rmse: 0.97, mae: 0.8 },
                { r2: -0.0352, rmse: 1.14, mae: 0.95 },
                {
                    trainLossHistory: [decaying(100, 27.9, 0, 3.4)],
                    iteration: 100,
                    optimizerLoss: 0.937,
                    trainLoss: 0.937,
                },
            ),
        }),
    linearStillImprovingUnscaled: () =>
        makeRun({
            model: linearSettings(),
            data: { normalization: 'none' },
            dataset: makeDataset({ task: 'regression', train: 124, test: 31, ranges: [1, 1000] }),
            report: regressionReport(
                'linear',
                { r2: -2.41, rmse: 2.06, mae: 1.93 },
                { r2: -3.26, rmse: 2.3, mae: 2.18 },
                {
                    trainLossHistory: [decaying(100, 30, 1, 1)],
                    iteration: 100,
                    optimizerLoss: 4,
                    trainLoss: 4,
                },
            ),
        }),
    linearDiverged: () =>
        makeRun({
            model: linearSettings({ optimizer: optimizer({ learningRate: 5 }) }),
            data: { normalization: 'none' },
            dataset: makeDataset({ task: 'regression', train: 124, test: 31, ranges: [1, 200] }),
            report: regressionReport('linear', null, null, {
                trainLossHistory: [withNaN(Array.from({ length: 61 }, (_, i) => 2 ** i))],
                iteration: 62,
                optimizerLoss: Number.NaN,
            }),
            error: '[0] Loss is NaN at iteration 61. Stopping optimization.',
        }),
    linearPolyOverfit: () =>
        makeRun({
            model: linearSettings({ optimizer: optimizer({ maxIterations: 500 }) }),
            data: { transformations: [{ type: 'polynomial', degree: 5 }] },
            dataset: makeDataset({ task: 'regression', train: 40, test: 10, features: 4 }),
            report: regressionReport(
                'linear',
                { r2: 0.953, rmse: 0.4, mae: 0.3 },
                { r2: 0.548, rmse: 1.9, mae: 1.4 },
                {
                    trainLossHistory: [decaying(500, 5, 0.2, 30)],
                    iteration: 500,
                    optimizerLoss: 0.2,
                    trainLoss: 0.2,
                },
            ),
        }),
    linearTolerance: () =>
        makeRun({
            model: linearSettings(),
            dataset: makeDataset({ task: 'regression', train: 80, test: 20 }),
            report: regressionReport(
                'linear',
                { r2: 0.999, rmse: 0.01, mae: 0.01 },
                { r2: 0.998, rmse: 0.01, mae: 0.01 },
                {
                    trainLossHistory: [decaying(40, 1, 0.00005, 12)],
                    iteration: 40,
                    optimizerLoss: 0.00005,
                    trainLoss: 0.00005,
                },
            ),
        }),
    linearRegularized: () =>
        makeRun({
            model: linearSettings({ regularization: { type: 'l2', lambda: 10 } }),
            dataset: makeDataset({ task: 'regression', train: 300, test: 75 }),
            report: regressionReport(
                'linear',
                { r2: 0.412, rmse: 3.1, mae: 2.4 },
                { r2: 0.398, rmse: 3.2, mae: 2.5 },
                {
                    trainLossHistory: [decaying(100, 20, 5, 40)],
                    iteration: 100,
                    optimizerLoss: 5,
                    trainLoss: 1,
                },
            ),
        }),
    logisticOvrImbalanced: () =>
        makeRun({
            model: logisticSettings({
                classificationType: 'ovr',
                optimizer: optimizer({ maxIterations: 200, scheduler: true }),
            }),
            dataset: makeDataset({
                task: 'classification',
                classCounts: [80, 30, 10],
                test: 40,
                features: 4,
            }),
            report: classificationReport(
                'logistic',
                [
                    [78, 2, 0],
                    [4, 25, 1],
                    [2, 3, 5],
                ],
                [
                    [26, 1, 0],
                    [2, 7, 1],
                    [1, 2, 1],
                ],
                {
                    trainLossHistory: [
                        decaying(200, 0.7, 0.2, 2),
                        decaying(200, 0.7, 0.3, 2),
                        decaying(200, 0.7, 0.4, 2),
                    ],
                    iterations: [200, 200, 200],
                },
            ),
        }),
    logisticUnstableSgd: () =>
        makeRun({
            model: logisticSettings({
                optimizer: optimizer({ type: 'sgd', batchSize: 8, learningRate: 0.5 }),
            }),
            dataset: makeDataset({ task: 'classification', train: 400, test: 100 }),
            report: classificationReport(
                'logistic',
                [
                    [170, 30],
                    [40, 160],
                ],
                [
                    [40, 10],
                    [12, 38],
                ],
                { trainLossHistory: [zigzag(100, 0.6)], iterations: [100] },
            ),
        }),
    neuralStopped: () =>
        makeRun({
            model: neuralSettings({
                optimizer: optimizer({
                    type: 'adam',
                    beta1: 0.9,
                    beta2: 0.999,
                    maxIterations: 300,
                }),
            }),
            dataset: makeDataset({ task: 'classification', train: 160, test: 40 }),
            report: classificationReport(
                'neural',
                [
                    [70, 10],
                    [12, 68],
                ],
                [
                    [17, 3],
                    [4, 16],
                ],
                { trainLossHistory: [decaying(37, 0.7, 0.4, 3)], iteration: 37 },
            ),
            stoppedByUser: true,
        }),
    treeUnlimitedOverfit: () =>
        makeRun({
            model: treeSettings({ maxDepth: undefined }),
            dataset: makeDataset({ task: 'classification', train: 400, test: 100 }),
            report: classificationReport(
                'tree',
                [
                    [200, 0],
                    [0, 200],
                ],
                [
                    [36, 14],
                    [16, 34],
                ],
                { params: [tree(9)] },
            ),
        }),
    forestRegression: () =>
        makeRun({
            model: treeSettings({
                modelVariant: 'forest',
                criterion: { type: 'mse' },
                estimators: 3,
                maxFeatures: 1,
            }),
            data: { normalization: 'none' },
            dataset: makeDataset({ task: 'regression', train: 400, test: 100, features: 3 }),
            report: regressionReport(
                'tree',
                { r2: 0.903, rmse: 0.5, mae: 0.4 },
                { r2: 0.871, rmse: 0.6, mae: 0.45 },
                { params: [tree(4), tree(4), tree(3)] },
            ),
        }),
    knnK1Unscaled: () =>
        makeRun({
            model: knnSettings(1),
            data: { normalization: 'none' },
            dataset: makeDataset({ task: 'classification', train: 120, test: 30, ranges: [1, 50] }),
            report: classificationReport(
                'knn',
                [
                    [60, 0],
                    [0, 60],
                ],
                [
                    [13, 2],
                    [1, 14],
                ],
            ),
        }),
    naiveBayesBaseline: () =>
        makeRun({
            model: naiveBayesSettings(),
            dataset: makeDataset({ task: 'classification', train: 120, test: 60 }),
            report: classificationReport(
                'naive-bayes',
                [
                    [34, 26],
                    [28, 32],
                ],
                [
                    [16, 14],
                    [15, 15],
                ],
                { iteration: 2 },
            ),
        }),
    imageNoTest: () =>
        makeRun({
            model: logisticSettings({
                optimizer: optimizer({ maxIterations: 50, learningRate: 0.1 }),
            }),
            dataset: makeDataset({
                task: 'classification',
                train: 200,
                test: 0,
                features: 150,
                isImage: true,
            }),
            report: classificationReport(
                'logistic',
                [
                    [98, 2],
                    [1, 99],
                ],
                null,
                { trainLossHistory: [decaying(50, 0.7, 0.05, 6)], iterations: [50] },
            ),
        }),
    failedLog: () =>
        makeRun({
            model: logisticSettings(),
            data: { normalization: 'log' },
            dataset: makeDataset({ task: 'classification', train: 100, test: 20 }),
            report: {
                ...classificationReport('logistic', [[1]], null, {
                    trainLossHistory: [],
                    iterations: [],
                }),
                trainConfusionMatrix: {
                    matrix: [],
                    metrics: confusion([
                        [1, 0],
                        [0, 1],
                    ]).metrics,
                },
            } as TrainingReport,
            error: 'Training failed: Log scaling requires all values to be positive. Found minimum value: -3',
        }),
    neuralRegressionUnderfit: () =>
        makeRun({
            model: neuralSettings({
                lossFunction: { type: 'mse' },
                layers: [{ units: 1, activation: 'linear' }],
                optimizer: optimizer({
                    type: 'adam',
                    beta1: 0.9,
                    beta2: 0.999,
                    maxIterations: 200,
                }),
            }),
            dataset: makeDataset({ task: 'regression', train: 250, test: 60, ranges: [1, 0] }),
            report: regressionReport(
                'neural',
                { r2: 0.31, rmse: 4.1, mae: 3.2 },
                { r2: 0.29, rmse: 4.2, mae: 3.3 },
                {
                    trainLossHistory: [decaying(200, 30, 16, 25)],
                    iteration: 200,
                    optimizerLoss: 16,
                    trainLoss: 16,
                },
            ),
        }),
};
