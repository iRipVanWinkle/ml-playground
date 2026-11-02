import type { Focus, ModelFamily } from './types';

export const HEADINGS = {
    dataset: '## Dataset',
    model: '## Model',
    results: '## Training results',
    next: '## What to try next',
} as const;

export type SectionKey = keyof typeof HEADINGS;

export const SECTIONS_BY_FOCUS: Record<Focus, SectionKey[]> = {
    full: ['dataset', 'model', 'results', 'next'],
    dataset: ['dataset', 'next'],
    model: ['model', 'next'],
    metrics: ['results', 'next'],
};

/** Per-section word limits. The focused section of a single-topic answer gets more room. */
export const WORD_LIMITS = {
    full: { dataset: 70, model: 70, results: 100, next: 60, total: 280 },
    focused: { section: 140, next: 60, total: 200 },
    minSectionWords: 6,
    maxBullets: 3,
    maxBulletWords: 30,
} as const;

/** Numbers may be rounded by at most this relative error. */
export const MAX_ROUNDING_ERROR = 0.05;

export const THRESHOLDS = {
    imbalanceRatio: 3,
    smallTestRows: 50,
    highDimensionalFeatures: 100,
    strongCorrelation: 0.7,
    unscaledRangeRatio: 10,
    polyBlowupFactor: 3,
    polyBlowupMinFeatures: 20,
    rowsPerParameter: 5,
    unlimitedDepth: 20,
    regularizationShare: 0.5,
    lrDecayRatio: 0.1,
    unstableIncreaseShare: 0.3,
    unstableIncreaseShareSgd: 0.45,
    stillImprovingShare: 0.05,
    convergedChange: 0.005,
    overfitGapAccuracy: 0.1,
    overfitGapR2: 0.15,
    underfitR2: 0.5,
    underfitAccuracyLift: 0.1,
    nearBaselineAccuracyLift: 0.03,
    goodAccuracy: 0.9,
    goodR2: 0.8,
    goodMaxGap: 0.05,
    weakRecall: 0.5,
    curvePoints: 8,
    maxFeatureNames: 12,
    maxClasses: 10,
} as const;

/** Exact labels of the controls in the playground UI. */
export const CONTROLS = {
    dataset: 'Dataset',
    split: 'Train/Test Split',
    normalization: 'Normalization',
    transformations: 'Transformations',
    modelType: 'Model Type',
    lossFunction: 'Loss Function',
    optimizer: 'Optimizer',
    learningRate: 'Learning Rate',
    maxIterations: 'Max Iterations',
    tolerance: 'Tolerance',
    scheduler: 'Enable scheduler',
    batchSize: 'Batch Size',
    regularization: 'Regularization',
    lambda: 'Lambda',
    weightInit: 'Weight Initialization',
    layers: 'Layers',
    classificationType: 'Classification Type',
    modelVariant: 'Model Variant',
    criterion: 'Criterion',
    maxDepth: 'Max Depth',
    minSamplesSplit: 'Min Samples Split',
    minSamplesLeaf: 'Min Samples Leaf',
    estimators: 'Estimators',
    maxFeatures: 'Max Features',
    neighbors: 'Neighbors (K)',
    weights: 'Weights',
    distance: 'Distance',
    variant: 'Variant',
} as const;

const C = CONTROLS;
const COMMON_CONTROLS = [C.dataset, C.split, C.normalization, C.transformations, C.modelType];
const OPTIMIZER_CONTROLS = [
    C.lossFunction,
    C.optimizer,
    C.learningRate,
    C.maxIterations,
    C.tolerance,
    C.scheduler,
    C.regularization,
    C.lambda,
    C.weightInit,
];

export const CONTROLS_BY_FAMILY: Record<ModelFamily, string[]> = {
    linear: [...COMMON_CONTROLS, ...OPTIMIZER_CONTROLS],
    logistic: [...COMMON_CONTROLS, C.classificationType, ...OPTIMIZER_CONTROLS],
    neural: [...COMMON_CONTROLS, C.layers, ...OPTIMIZER_CONTROLS],
    tree: [
        ...COMMON_CONTROLS,
        C.modelVariant,
        C.criterion,
        C.maxDepth,
        C.minSamplesSplit,
        C.minSamplesLeaf,
        C.estimators,
        C.maxFeatures,
    ],
    knn: [...COMMON_CONTROLS, C.neighbors, C.weights, C.distance],
    'naive-bayes': [...COMMON_CONTROLS, C.variant],
};

/** Concepts that do not exist in the playground and must not be recommended. */
export const FORBIDDEN_RECOMMENDATIONS = [
    'dropout',
    'epoch',
    'patience',
    'cross-validation',
    'cross validation',
    'validation set',
    'validation split',
    'batch normalization',
    'batchnorm',
    'grid search',
    'augmentation',
    'collect more data',
    'gather more data',
];

export const MODEL_NAMES: Record<ModelFamily, string> = {
    linear: 'Linear Regression',
    logistic: 'Logistic Regression',
    neural: 'Neural Network',
    tree: 'Decision Tree',
    knn: 'K-Nearest Neighbors',
    'naive-bayes': 'Naive Bayes',
};

export const OPTION_LABELS: Record<string, string> = {
    // normalization
    none: 'None',
    zscore: 'Z-Score',
    linear: 'Min-Max',
    log: 'Log',
    // transformations
    sinusoid: 'Sinusoid',
    cosinusoid: 'Cosinusoid',
    fourier: 'Fourier',
    polynomial: 'Polynomial',
    // optimizers
    batch: 'Batch Gradient Descent',
    sgd: 'Stochastic Gradient Descent',
    momentum: 'Momentum',
    adam: 'Adam',
    // regularization
    l1: 'L1 (Lasso)',
    l2: 'L2 (Ridge)',
    elasticnet: 'Elastic Net',
    // tree variants
    decision: 'Single Decision Tree',
    bagging: 'Bagging',
    forest: 'Random Forest',
    extra: 'Extra Trees',
    // logistic
    binary: 'Binary Classification (Sigmoid)',
    softmax: 'Multiclass Classification (Softmax)',
    ovr: 'Multiclass Classification (One-vs-Rest)',
    // naive bayes
    gaussian: 'Gaussian',
    quadratic: 'Quadratic',
    // knn
    uniform: 'Uniform',
    distance: 'Distance',
    euclidean: 'Euclidean',
    manhattan: 'Manhattan',
    cosine: 'Cosine',
    // losses / criteria
    mse: 'MSE (Mean Squared Error)',
    mae: 'MAE (Mean Absolute Error)',
    huber: 'Huber',
    logcosh: 'Log-Cosh',
    binaryCrossentropy: 'Binary cross-entropy',
    categoricalCrossentropy: 'Categorical cross-entropy',
    logitsBasedBinaryCrossentropy: 'Binary cross-entropy (with logits)',
    logitsBasedCategoricalCrossentropy: 'Categorical cross-entropy (with logits)',
    gini: 'Gini',
    entropy: 'Entropy',
};

export function optionLabel(value: string): string {
    return OPTION_LABELS[value] ?? value;
}
