import { CONTROLS, THRESHOLDS } from './constants';
import { round, toPercent } from './numbers';
import type {
    ExplainerInput,
    Finding,
    FindingId,
    FindingSection,
    FindingSeverity,
    ModelFamily,
} from './types';

type AnalyzerInput = Omit<ExplainerInput, 'findings'>;

const T = THRESHOLDS;
const C = CONTROLS;

const SEVERITY_ORDER: Record<FindingSeverity, number> = {
    problem: 0,
    warning: 1,
    info: 2,
    good: 3,
};
const SECTION_ORDER: Record<FindingSection, number> = { dataset: 0, model: 1, results: 2 };

const GRADIENT_FAMILIES: ModelFamily[] = ['linear', 'logistic', 'neural'];

/** Controls that make each model family simpler (less overfitting). */
const SIMPLER: Record<ModelFamily, string[]> = {
    linear: [C.regularization, C.transformations],
    logistic: [C.regularization, C.transformations],
    neural: [C.layers, C.regularization],
    tree: [C.maxDepth, C.minSamplesLeaf],
    knn: [C.neighbors],
    'naive-bayes': [C.variant],
};

/** Controls that make each model family more flexible (less underfitting). */
const RICHER: Record<ModelFamily, string[]> = {
    linear: [C.transformations],
    logistic: [C.transformations],
    neural: [C.layers],
    tree: [C.maxDepth, C.modelVariant],
    knn: [C.neighbors],
    'naive-bayes': [C.variant, C.modelType],
};

export function analyze(input: AnalyzerInput): Finding[] {
    const findings: Finding[] = [];
    const add = (
        id: FindingId,
        severity: FindingSeverity,
        section: FindingSection,
        facts: Finding['facts'],
        actions: string[] = [],
    ) => findings.push({ id, severity, section, facts, actions: [...new Set(actions)] });

    analyzeDataset(input, add);
    analyzeModel(input, add);
    analyzeResults(input, add);

    return findings.sort(
        (a, b) =>
            SECTION_ORDER[a.section] - SECTION_ORDER[b.section] ||
            SEVERITY_ORDER[a.severity] - SEVERITY_ORDER[b.severity],
    );
}

type Add = (
    id: FindingId,
    severity: FindingSeverity,
    section: FindingSection,
    facts: Finding['facts'],
    actions?: string[],
) => void;

function analyzeDataset({ dataset, task }: AnalyzerInput, add: Add) {
    const classes = dataset.classes ?? [];
    if (task === 'classification' && classes.length >= 2) {
        const majority = classes[0];
        const minority = classes[classes.length - 1];
        const ratio = majority.train / Math.max(minority.train, 1);
        if (ratio >= T.imbalanceRatio) {
            add('class_imbalance', 'warning', 'dataset', {
                majorityClass: majority.name,
                majorityShare: majority.share,
                minorityClass: minority.name,
                minorityShare: minority.share,
                ratio: round(ratio),
            });
        }
    }

    if (dataset.rows.test === 0) {
        add('no_test_set', 'warning', 'dataset', { trainRows: dataset.rows.train }, [C.split]);
    } else if (dataset.rows.test < T.smallTestRows) {
        add(
            'small_test_set',
            'info',
            'dataset',
            { testRows: dataset.rows.test, onePredictionShare: toPercent(1 / dataset.rows.test) },
            [C.split],
        );
    }

    if (dataset.features >= T.highDimensionalFeatures) {
        add('high_dimensional', 'info', 'dataset', {
            features: dataset.features,
            trainRows: dataset.rows.train,
        });
    }

    if (dataset.constantFeatures) {
        add('constant_features', 'info', 'dataset', { constantFeatures: dataset.constantFeatures });
    }

    const strongest = dataset.strongestFeature;
    if (strongest && Math.abs(strongest.correlation) >= T.strongCorrelation) {
        add('strong_single_feature', 'good', 'dataset', {
            feature: strongest.name,
            correlation: strongest.correlation,
        });
    }
}

function analyzeModel({ dataset, preprocessing, model, training }: AnalyzerInput, add: Add) {
    const family = model.family;
    const unnormalized = preprocessing.normalization === 'None';
    const scale = dataset.featureScale;

    if (
        unnormalized &&
        (GRADIENT_FAMILIES.includes(family) || family === 'knn') &&
        scale &&
        scale.ratio >= T.unscaledRangeRatio
    ) {
        add(
            'unscaled_features',
            training.outcome === 'diverged' ? 'problem' : 'warning',
            'model',
            {
                widestFeature: scale.widestFeature,
                widestRange: scale.largestRange,
                narrowestFeature: scale.narrowestFeature,
                narrowestRange: scale.smallestRange,
                ratio: scale.ratio,
            },
            [C.normalization],
        );
    }

    if ((family === 'tree' || family === 'naive-bayes') && !unnormalized) {
        add('scaling_irrelevant', 'info', 'model', { normalization: preprocessing.normalization });
    }

    const polynomial = preprocessing.transformations.find((t) => t.type === 'Polynomial');
    if (
        polynomial &&
        preprocessing.featuresAfter >= T.polyBlowupFactor * preprocessing.featuresBefore &&
        preprocessing.featuresAfter >= T.polyBlowupMinFeatures
    ) {
        add(
            'poly_feature_blowup',
            'warning',
            'model',
            {
                degree: polynomial.degree,
                featuresBefore: preprocessing.featuresBefore,
                featuresAfter: preprocessing.featuresAfter,
            },
            [C.transformations],
        );
    }

    if (model.parameters && dataset.rows.train / model.parameters < T.rowsPerParameter) {
        add(
            'few_rows_for_capacity',
            'warning',
            'model',
            {
                trainRows: dataset.rows.train,
                parameters: model.parameters,
                rowsPerParameter: round(dataset.rows.train / model.parameters),
            },
            SIMPLER[family],
        );
    }

    if (family === 'knn' && model.settings[C.neighbors] === 1) {
        add('knn_k1', 'warning', 'model', { k: 1, suggestedK: 5 }, [C.neighbors]);
    }

    const maxDepth = model.settings[C.maxDepth];
    if (family === 'tree' && (maxDepth === 'unlimited' || Number(maxDepth) >= T.unlimitedDepth)) {
        add(
            'tree_unlimited_depth',
            'info',
            'model',
            {
                maxDepth: String(maxDepth),
                maxDepthReached: training.trees?.maxDepthReached ?? 'unknown',
                suggestedMaxDepth: 5,
            },
            [C.maxDepth, C.minSamplesLeaf],
        );
    }

    if (
        training.regularizationShare !== undefined &&
        training.regularizationShare >= T.regularizationShare
    ) {
        add(
            'regularization_dominates',
            'warning',
            'model',
            {
                lambda: model.settings[C.lambda] ?? 'unknown',
                penaltyShare: toPercent(training.regularizationShare),
            },
            [C.lambda, C.regularization],
        );
    }

    const lr = training.learningRate;
    if (
        lr?.scheduler &&
        lr.final / lr.initial < T.lrDecayRatio &&
        training.outcome === 'max-iterations'
    ) {
        add(
            'lr_decayed',
            'info',
            'model',
            { initialLearningRate: lr.initial, finalLearningRate: lr.final },
            [C.scheduler, C.learningRate],
        );
    }
}

function analyzeResults(input: AnalyzerInput, add: Add) {
    const { training, metrics, model, preprocessing } = input;
    const family = model.family;
    const iterations = training.iterations;
    const loss = training.loss;
    const isSgd = model.settings[C.optimizer] === 'Stochastic Gradient Descent';

    switch (training.outcome) {
        case 'failed': {
            const error = training.error ?? 'unknown error';
            // LogScaler rejects non-positive values; that is the one failure a control fixes
            add(
                'failed',
                'problem',
                'results',
                { error },
                /log scaling/i.test(error) ? [C.normalization] : [],
            );
            return;
        }
        case 'diverged': {
            const lr = training.learningRate?.initial ?? 0;
            const actions: string[] = [C.learningRate];
            if (preprocessing.normalization === 'None') actions.push(C.normalization);
            add(
                'diverged',
                'problem',
                'results',
                {
                    iteration: iterations?.done ?? 0,
                    learningRate: lr,
                    suggestedLearningRate: round(lr / 10),
                },
                actions,
            );
            return;
        }
        case 'tolerance':
            add('stopped_at_tolerance', 'info', 'results', {
                iteration: iterations?.done ?? 0,
                tolerance: model.settings[C.tolerance] ?? 'default',
            });
            break;
        case 'stopped':
            add(
                'stopped_by_user',
                'info',
                'results',
                iterations ? { iteration: iterations.done } : {},
            );
            break;
    }

    if (loss && iterations) {
        const unstableLimit = isSgd ? T.unstableIncreaseShareSgd : T.unstableIncreaseShare;
        if (loss.increaseShare >= unstableLimit) {
            add(
                'unstable_loss',
                'warning',
                'results',
                {
                    increaseShare: toPercent(loss.increaseShare),
                    learningRate: training.learningRate?.initial ?? 0,
                },
                isSgd ? [C.learningRate, C.batchSize] : [C.learningRate],
            );
        } else if (
            training.outcome === 'max-iterations' &&
            loss.tailImprovement >= T.stillImprovingShare
        ) {
            add(
                'still_improving',
                'warning',
                'results',
                {
                    iterations: iterations.done,
                    tailImprovement: toPercent(loss.tailImprovement),
                    suggestedMaxIterations: iterations.done * 3,
                },
                [C.maxIterations, C.learningRate],
            );
        } else if (training.outcome !== 'stopped' && loss.tailImprovement < T.convergedChange) {
            add('converged', 'good', 'results', {
                iterations: iterations.done,
                finalLoss: loss.last,
            });
        }
    }

    if (!metrics) return;

    const evalSet = metrics.test ? 'test' : 'train';

    if (metrics.task === 'classification') {
        const evalScore = (metrics.test ?? metrics.train).accuracy;
        const trainScore = metrics.train.accuracy;
        const baseline = metrics.baseline.accuracy;

        // A gap only means overfitting when the model fits the training data well
        const fitsTraining = trainScore >= baseline + T.underfitAccuracyLift && trainScore >= 0.7;
        if (
            metrics.test &&
            fitsTraining &&
            trainScore - metrics.test.accuracy >= T.overfitGapAccuracy
        ) {
            add(
                'overfit_gap',
                trainScore - metrics.test.accuracy >= 2 * T.overfitGapAccuracy
                    ? 'problem'
                    : 'warning',
                'results',
                {
                    trainAccuracy: trainScore,
                    testAccuracy: metrics.test.accuracy,
                    gapPoints: round((trainScore - metrics.test.accuracy) * 100),
                },
                SIMPLER[family],
            );
        }

        if (evalScore <= baseline + T.nearBaselineAccuracyLift) {
            add(
                'near_baseline',
                'problem',
                'results',
                {
                    set: evalSet,
                    accuracy: evalScore,
                    baselineAccuracy: baseline,
                    majorityClass: metrics.baseline.majorityClass,
                },
                [...RICHER[family], C.modelType],
            );
        } else if (!fitsTraining) {
            add(
                'underfit',
                'warning',
                'results',
                { trainAccuracy: trainScore, baselineAccuracy: baseline },
                underfitActions(input),
            );
        } else if (
            evalScore >= T.goodAccuracy &&
            (!metrics.test || trainScore - metrics.test.accuracy <= T.goodMaxGap)
        ) {
            add('good_fit', 'good', 'results', { set: evalSet, accuracy: evalScore });
        }

        const weakest = metrics.perClass?.reduce<(typeof metrics.perClass)[number] | undefined>(
            (worst, c) => (!worst || c.recall < worst.recall ? c : worst),
            undefined,
        );
        if (
            weakest &&
            weakest.recall < T.weakRecall &&
            (metrics.perClass?.length ?? 0) <= T.maxClasses
        ) {
            add('weak_class_recall', 'warning', 'results', {
                set: evalSet,
                className: weakest.name,
                recall: weakest.recall,
                precision: weakest.precision,
            });
        }
    } else {
        const evalScore = (metrics.test ?? metrics.train).r2;
        const trainScore = metrics.train.r2;

        // A gap only means overfitting when the model fits the training data well
        if (
            metrics.test &&
            trainScore >= T.underfitR2 &&
            trainScore - metrics.test.r2 >= T.overfitGapR2
        ) {
            add(
                'overfit_gap',
                trainScore - metrics.test.r2 >= 2 * T.overfitGapR2 ? 'problem' : 'warning',
                'results',
                {
                    trainR2: trainScore,
                    testR2: metrics.test.r2,
                    gap: round(trainScore - metrics.test.r2),
                },
                SIMPLER[family],
            );
        }

        if (evalScore <= metrics.baseline.r2) {
            add(
                'near_baseline',
                'problem',
                'results',
                { set: evalSet, r2: evalScore, baselineR2: metrics.baseline.r2 },
                underfitActions(input),
            );
        } else if (trainScore < T.underfitR2) {
            add('underfit', 'warning', 'results', { trainR2: trainScore }, underfitActions(input));
        } else if (
            evalScore >= T.goodR2 &&
            (!metrics.test || trainScore - metrics.test.r2 <= T.goodMaxGap)
        ) {
            add('good_fit', 'good', 'results', { set: evalSet, r2: evalScore });
        }
    }
}

function underfitActions({ model }: AnalyzerInput): string[] {
    return RICHER[model.family];
}
