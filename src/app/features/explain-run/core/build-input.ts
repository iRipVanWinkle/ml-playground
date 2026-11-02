import type { ModelSettings, TrainingReport } from '@/app/models/types';
import type { BaseClassificationReport, BaseRegressionReport, Dataset } from '@/app/shared/types';
import type { TreeNode } from '@/ml/types';
import { calculateOutputFeatures } from '../../../shared/helpers/features/calculateOutputFeatures';
import { CONTROLS, CONTROLS_BY_FAMILY, MODEL_NAMES, THRESHOLDS, optionLabel } from './constants';
import { className, countClasses, summarizeDataset } from './dataset-stats';
import { analyze } from './analyze';
import { round } from './numbers';
import type {
    ClassificationMetrics,
    ClassificationScores,
    ExplainerInput,
    LossSummary,
    MetricsSummary,
    ModelFamily,
    ModelSummary,
    PerClassScores,
    PreprocessingSummary,
    RegressionScores,
    RunOutcome,
    RunRecord,
    SupervisedTask,
    TrainingSummary,
} from './types';

/** Mirrors DEFAULT_TOLERANCE in src/ml/constants.ts: the optimizer's fallback when the UI switch is off. */
const OPTIMIZER_DEFAULT_TOLERANCE = 1e-6;

const SUPPORTED_FAMILIES: ModelFamily[] = [
    'linear',
    'logistic',
    'neural',
    'tree',
    'knn',
    'naive-bayes',
];

export function isExplainable(run: Pick<RunRecord, 'settings'>): boolean {
    const { taskType, modelSettings } = run.settings;
    return (
        (taskType === 'regression' || taskType === 'classification') &&
        SUPPORTED_FAMILIES.includes(modelSettings.type as ModelFamily)
    );
}

export function buildExplainerInput(run: RunRecord): ExplainerInput {
    if (!isExplainable(run)) {
        throw new Error(
            `Unsupported run: ${run.settings.taskType} / ${run.settings.modelSettings.type}`,
        );
    }

    const task = run.settings.taskType as SupervisedTask;
    const { dataset, modelSettings } = run.settings;

    const preprocessing = summarizePreprocessing(run);
    const numClasses = dataset.categories?.length ?? countClasses(dataset.trainTargetLabels).size;

    const input: Omit<ExplainerInput, 'findings'> = {
        task,
        dataset: summarizeDataset(dataset, task, run.datasetName),
        preprocessing,
        model: summarizeModel(modelSettings, preprocessing.featuresAfter, numClasses),
        training: summarizeTraining(run),
        metrics: summarizeMetrics(run.report, dataset, task),
        controls: controlsFor(modelSettings),
    };

    return { ...input, findings: analyze(input) };
}

/* ---------------- preprocessing ---------------- */

function summarizePreprocessing(run: RunRecord): PreprocessingSummary {
    const { dataSettings, dataset } = run.settings;
    const featuresBefore = dataset.trainInputFeatures[0]?.length ?? 0;
    const transformations = dataSettings.transformations.flatMap((t) =>
        t.type === '' ? [] : [{ type: optionLabel(t.type), degree: t.degree, kind: t.type }],
    );

    // Each transformation is applied to the original features and appends its columns
    const added = transformations.reduce(
        (sum, t) => sum + calculateOutputFeatures(t.kind, t.degree, featuresBefore),
        0,
    );

    return {
        normalization: optionLabel(dataSettings.normalization),
        transformations: transformations.map(({ type, degree }) => ({ type, degree })),
        featuresBefore,
        featuresAfter: featuresBefore + added,
    };
}

/* ---------------- model ---------------- */

function summarizeModel(
    settings: ModelSettings,
    features: number,
    numClasses: number,
): ModelSummary {
    const family = settings.type as ModelFamily;
    const values: ModelSummary['settings'] = {};
    let parameters: number | undefined;

    if (settings.type === 'linear' || settings.type === 'logistic' || settings.type === 'neural') {
        const { optimizer, regularization } = settings;
        if (settings.type === 'logistic') {
            values[CONTROLS.classificationType] = optionLabel(settings.classificationType);
        }
        if (settings.type === 'neural') {
            values[CONTROLS.layers] = settings.layers
                .map((l) => `${l.units} ${l.activation ?? 'linear'}`)
                .join(', ');
        }
        values[CONTROLS.lossFunction] = optionLabel(settings.lossFunction.type);
        values[CONTROLS.optimizer] = optionLabel(optimizer.type);
        values[CONTROLS.learningRate] = optimizer.learningRate;
        values[CONTROLS.maxIterations] = optimizer.maxIterations;
        values[CONTROLS.tolerance] = optimizer.tolerance ?? 'off';
        values[CONTROLS.scheduler] = optimizer.scheduler ? 'on' : 'off';
        if (optimizer.type === 'sgd') values[CONTROLS.batchSize] = optimizer.batchSize;
        values[CONTROLS.regularization] = optionLabel(regularization.type);
        if (regularization.type !== 'none') values[CONTROLS.lambda] = regularization.lambda;

        if (settings.type === 'neural') {
            parameters = 0;
            let inputs = features;
            for (const layer of settings.layers) {
                parameters += (inputs + 1) * layer.units;
                inputs = layer.units;
            }
        } else {
            const outputs =
                settings.type === 'logistic' && settings.classificationType !== 'binary'
                    ? numClasses
                    : 1;
            parameters = (features + 1) * outputs;
        }
    } else if (settings.type === 'tree') {
        values[CONTROLS.modelVariant] = optionLabel(settings.modelVariant);
        values[CONTROLS.criterion] = optionLabel(settings.criterion.type);
        values[CONTROLS.maxDepth] = settings.maxDepth ?? 'unlimited';
        values[CONTROLS.minSamplesSplit] = settings.minSamplesSplit ?? 2;
        values[CONTROLS.minSamplesLeaf] = settings.minSamplesLeaf ?? 1;
        if (settings.modelVariant !== 'decision') {
            values[CONTROLS.estimators] = settings.estimators ?? 1;
        }
        if (settings.modelVariant === 'forest' || settings.modelVariant === 'extra') {
            values[CONTROLS.maxFeatures] = settings.maxFeatures ?? 1;
        }
    } else if (settings.type === 'knn') {
        values[CONTROLS.neighbors] = settings.k;
        values[CONTROLS.weights] = optionLabel(settings.weights);
        values[CONTROLS.distance] = optionLabel(settings.distance.type);
    } else if (settings.type === 'naive-bayes') {
        values[CONTROLS.variant] = optionLabel(settings.variant);
    }

    return { family, name: MODEL_NAMES[family], settings: values, parameters };
}

function controlsFor(settings: ModelSettings): string[] {
    const controls = [...CONTROLS_BY_FAMILY[settings.type as ModelFamily]];
    if (
        (settings.type === 'linear' ||
            settings.type === 'logistic' ||
            settings.type === 'neural') &&
        settings.optimizer.type === 'sgd'
    ) {
        controls.push(CONTROLS.batchSize);
    }
    return controls;
}

/* ---------------- training ---------------- */

function summarizeTraining(run: RunRecord): TrainingSummary {
    const { report, settings } = run;
    const modelSettings = settings.modelSettings;

    if (
        modelSettings.type === 'linear' ||
        modelSettings.type === 'logistic' ||
        modelSettings.type === 'neural'
    ) {
        const history = 'trainLossHistory' in report ? report.trainLossHistory : [];
        const curve = averageCurves(history);
        const done =
            'iterations' in report
                ? Math.max(0, ...report.iterations)
                : 'iteration' in report
                  ? report.iteration
                  : curve.length;
        const { optimizer } = modelSettings;
        const divergedAt = curve.findIndex((v) => !Number.isFinite(v));
        const finite = divergedAt === -1 ? curve : curve.slice(0, divergedAt);

        const summary: TrainingSummary = {
            kind: 'iterative',
            outcome: iterativeOutcome(
                run,
                done,
                optimizer.maxIterations,
                curve,
                optimizer.tolerance,
            ),
            iterations: { done, max: optimizer.maxIterations },
            learningRate: {
                initial: optimizer.learningRate,
                final: round(finalLearningRate(optimizer, done)),
                scheduler: optimizer.scheduler,
            },
        };
        if (finite.length) summary.loss = summarizeLoss(finite);
        if (divergedAt === -1) {
            const share = regularizationShare(run, finite.at(-1));
            if (share !== undefined) summary.regularizationShare = share;
        }
        if (run.error && summary.outcome === 'failed') summary.error = run.error;
        return summary;
    }

    const summary: TrainingSummary = {
        kind: modelSettings.type === 'tree' ? 'tree-growth' : 'one-shot',
        outcome: run.error ? 'failed' : run.stoppedByUser ? 'stopped' : 'completed',
    };

    if (modelSettings.type === 'tree' && 'params' in report && Array.isArray(report.params)) {
        const trees = report.params as readonly TreeNode[];
        if (trees.length) {
            const stats = trees.map(treeStats);
            summary.trees = {
                count: trees.length,
                maxDepthReached: Math.max(...stats.map((s) => s.depth)),
                avgLeaves: round(stats.reduce((sum, s) => sum + s.leaves, 0) / stats.length),
            };
        }
    }
    if (run.error) summary.error = run.error;

    return summary;
}

function iterativeOutcome(
    run: RunRecord,
    done: number,
    maxIterations: number,
    curve: number[],
    tolerance: number | undefined,
): RunOutcome {
    if (curve.some((v) => !Number.isFinite(v)) || (run.error && /nan/i.test(run.error))) {
        return 'diverged';
    }
    if (run.error) return 'failed';
    if (done >= maxIterations) return 'max-iterations';
    if (run.stoppedByUser) return 'stopped';

    const last = curve.at(-1);
    const effectiveTolerance = tolerance ?? OPTIMIZER_DEFAULT_TOLERANCE;
    return last !== undefined && last <= effectiveTolerance ? 'tolerance' : 'stopped';
}

/** One-vs-rest trains a curve per class; explain their mean. */
function averageCurves(history: number[][]): number[] {
    const curves = history.filter((h) => h.length);
    if (curves.length <= 1) return curves[0] ?? [];

    const length = Math.max(...curves.map((c) => c.length));
    return Array.from({ length }, (_, i) => {
        const values = curves.map((c) => c[Math.min(i, c.length - 1)]);
        return values.reduce((a, b) => a + b, 0) / values.length;
    });
}

function summarizeLoss(curve: number[]): LossSummary {
    let minAt = 0;
    curve.forEach((v, i) => {
        if (v < curve[minAt]) minAt = i;
    });

    const points = Math.min(THRESHOLDS.curvePoints, curve.length);
    const indices = new Set(
        Array.from({ length: points }, (_, i) =>
            Math.round((i * (curve.length - 1)) / Math.max(points - 1, 1)),
        ),
    );

    let increases = 0;
    for (let i = 1; i < curve.length; i++) if (curve[i] > curve[i - 1]) increases++;

    const tailStart = curve[Math.max(0, Math.floor(curve.length * 0.9) - 1)];
    const tailDrop = tailStart - curve[curve.length - 1];

    return {
        first: round(curve[0]),
        last: round(curve[curve.length - 1]),
        min: round(curve[minAt]),
        minAt: minAt + 1,
        curve: [...indices].map((i) => ({ at: i + 1, loss: round(curve[i]) })),
        increaseShare: curve.length > 1 ? round(increases / (curve.length - 1)) : 0,
        tailImprovement: tailStart > 0 ? round(Math.max(0, tailDrop) / tailStart) : 0,
    };
}

/**
 * Share of the last optimizer loss that comes from the regularization penalty.
 * Regression reports carry both the optimizer loss and the plain train loss;
 * for logistic regression the penalty is recomputed from theta exactly like
 * src/ml/regularization does (bias row excluded).
 */
function regularizationShare(run: RunRecord, lastLoss: number | undefined): number | undefined {
    const { report, settings } = run;
    const modelSettings = settings.modelSettings;
    if (!('regularization' in modelSettings) || modelSettings.regularization.type === 'none') {
        return undefined;
    }
    if (lastLoss === undefined || !(lastLoss > 0)) return undefined;

    if ('optimizerLoss' in report && typeof report.trainLoss === 'number') {
        const penalty = report.optimizerLoss - report.trainLoss;
        return round(Math.min(1, Math.max(0, penalty / report.optimizerLoss)));
    }

    if (report.type === 'logistic' && report.theta.array.length) {
        const [rows, cols] = report.theta.shape;
        let l1 = 0;
        let l2 = 0;
        for (let i = cols; i < rows * cols; i++) {
            const w = report.theta.array[i];
            l1 += Math.abs(w);
            l2 += w * w;
        }
        const reg = modelSettings.regularization;
        const l1Term = reg.lambda * l1;
        const l2Term = 0.5 * reg.lambda * l2;
        const penalty =
            reg.type === 'elasticnet'
                ? reg.alpha * l1Term + (1 - reg.alpha) * l2Term
                : reg.type === 'l1'
                  ? l1Term
                  : l2Term;
        // one-vs-rest averages per-class losses, each with its own penalty
        const perCurve =
            modelSettings.type === 'logistic' && modelSettings.classificationType === 'ovr'
                ? penalty / cols
                : penalty;
        return round(Math.min(1, Math.max(0, perCurve / lastLoss)));
    }

    return undefined;
}

function finalLearningRate(
    optimizer: {
        learningRate: number;
        scheduler: boolean;
        schedulerConfig: { s0?: number; p?: number };
    },
    done: number,
): number {
    if (!optimizer.scheduler) return optimizer.learningRate;
    // Same formula as src/ml/LearningRate.ts
    const s0 = optimizer.schedulerConfig.s0 ?? 1;
    const p = optimizer.schedulerConfig.p ?? 0.5;
    const iteration = Math.max(done - 1, 0);
    return optimizer.learningRate * Math.pow(s0 / (s0 + iteration), p);
}

function treeStats(node: TreeNode): { depth: number; leaves: number } {
    if (!node.leftChild && !node.rightChild) return { depth: 0, leaves: 1 };
    const left = node.leftChild ? treeStats(node.leftChild) : { depth: 0, leaves: 0 };
    const right = node.rightChild ? treeStats(node.rightChild) : { depth: 0, leaves: 0 };
    return { depth: 1 + Math.max(left.depth, right.depth), leaves: left.leaves + right.leaves };
}

/* ---------------- metrics ---------------- */

function summarizeMetrics(
    report: TrainingReport,
    dataset: Dataset,
    task: SupervisedTask,
): MetricsSummary | null {
    if (task === 'regression' && report.taskType === 'regression') {
        return regressionMetrics(report);
    }
    if (task === 'classification' && report.taskType === 'classification') {
        return classificationMetrics(report, dataset);
    }
    return null;
}

function regressionScores(
    metrics: BaseRegressionReport['trainMetrics'] | undefined,
): RegressionScores | undefined {
    if (!metrics) return undefined;
    const { r2, rmse, mae } = metrics;
    if (![r2, rmse, mae].every((v) => typeof v === 'number' && Number.isFinite(v))) {
        return undefined;
    }
    return { r2: round(r2), rmse: round(rmse), mae: round(mae) };
}

function regressionMetrics(report: BaseRegressionReport): MetricsSummary | null {
    const train = regressionScores(report.trainMetrics);
    if (!train) return null;
    const test = regressionScores(report.testMetrics);
    return { task: 'regression', train, ...(test && { test }), baseline: { r2: 0 } };
}

function classificationScores(
    matrix: BaseClassificationReport['trainConfusionMatrix'] | undefined,
    roc: BaseClassificationReport['trainRocCurve'] | undefined,
): ClassificationScores | undefined {
    if (!matrix?.matrix.length) return undefined;
    const { metrics } = matrix;
    const f1 = metrics.type === 'binary' ? metrics.f1 : metrics.macroF1;
    if (![metrics.accuracy, f1, metrics.mcc].every(Number.isFinite)) return undefined;

    const scores: ClassificationScores = {
        accuracy: round(metrics.accuracy),
        f1: round(f1),
        mcc: round(metrics.mcc),
    };
    const auc = roc ? (roc.type === 'binary' ? roc.auc : roc.macroAuc) : undefined;
    if (auc !== undefined && Number.isFinite(auc) && auc > 0) scores.auc = round(auc);
    return scores;
}

function classificationMetrics(
    report: BaseClassificationReport,
    dataset: Dataset,
): ClassificationMetrics | null {
    const train = classificationScores(report.trainConfusionMatrix, report.trainRocCurve);
    if (!train) return null;
    const test = dataset.testInputFeatures.length
        ? classificationScores(report.testConfusionMatrix, report.testRocCurve)
        : undefined;

    const trainCounts = countClasses(dataset.trainTargetLabels);
    const majority = [...trainCounts.entries()].sort(([la, a], [lb, b]) => b - a || la - lb)[0][0];
    const evalLabels = test ? dataset.testTargetLabels : dataset.trainTargetLabels;
    const baselineAccuracy = (countClasses(evalLabels).get(majority) ?? 0) / evalLabels.length;

    const evalMatrix = (test ? report.testConfusionMatrix : report.trainConfusionMatrix)?.matrix;

    return {
        task: 'classification',
        train,
        ...(test && { test }),
        baseline: {
            accuracy: round(baselineAccuracy),
            majorityClass: className(dataset, majority),
        },
        perClass: evalMatrix ? perClassScores(evalMatrix, dataset) : undefined,
    };
}

function perClassScores(matrix: number[][], dataset: Dataset): PerClassScores[] {
    // rows = actual class, columns = predicted class
    return matrix
        .map((row, i) => {
            const actual = row.reduce((a, b) => a + b, 0);
            const predicted = matrix.reduce((a, r) => a + (r[i] ?? 0), 0);
            return {
                name: className(dataset, i),
                recall: actual ? round(row[i] / actual) : 0,
                precision: predicted ? round(row[i] / predicted) : 0,
                support: actual,
            };
        })
        .filter((c) => c.support > 0)
        .slice(0, THRESHOLDS.maxClasses)
        .map(({ name, recall, precision }) => ({ name, recall, precision }));
}
