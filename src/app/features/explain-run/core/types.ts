import type { TrainingReport, TrainingSettings } from '@/app/models/types';

export type Audience = 'beginner' | 'intermediate';
export type Focus = 'full' | 'dataset' | 'model' | 'metrics';

export type ExplainOptions = {
    audience: Audience;
    focus: Focus;
};

export type SupervisedTask = 'regression' | 'classification';
export type ModelFamily = 'linear' | 'logistic' | 'neural' | 'tree' | 'knn' | 'naive-bayes';

/**
 * Everything known about a finished run. Built by the app (store) or by the
 * headless data generator; `buildExplainerInput` turns it into facts.
 */
export type RunRecord = {
    settings: TrainingSettings;
    report: TrainingReport;
    datasetName: string;
    stoppedByUser?: boolean;
    error?: string;
};

export type RunOutcome =
    | 'completed' // one-shot or tree-growth model finished normally
    | 'max-iterations'
    | 'tolerance'
    | 'diverged'
    | 'stopped'
    | 'failed';

export type TrainingKind = 'iterative' | 'tree-growth' | 'one-shot';

export type ClassShare = { name: string; train: number; share: number };

export type FeatureScale = {
    smallestRange: number;
    largestRange: number;
    ratio: number;
    narrowestFeature: string;
    widestFeature: string;
};

export type DatasetSummary = {
    name: string;
    target: string;
    features: number;
    featureNames: string[];
    isImage: boolean;
    rows: { train: number; test: number; testShare: number };
    classes?: ClassShare[];
    targetStats?: { min: number; max: number; mean: number; std: number };
    featureScale?: FeatureScale;
    constantFeatures?: number;
    strongestFeature?: { name: string; correlation: number };
};

export type PreprocessingSummary = {
    normalization: string;
    transformations: { type: string; degree: number }[];
    featuresBefore: number;
    featuresAfter: number;
};

export type ModelSummary = {
    family: ModelFamily;
    name: string;
    settings: Record<string, string | number>;
    parameters?: number;
};

export type LossSummary = {
    first: number;
    last: number;
    min: number;
    minAt: number;
    curve: { at: number; loss: number }[];
    /** Share of steps where the loss went up (0..1). */
    increaseShare: number;
    /** Relative loss drop over the last 10% of iterations (0..1); large means still learning. */
    tailImprovement: number;
};

export type TrainingSummary = {
    kind: TrainingKind;
    outcome: RunOutcome;
    iterations?: { done: number; max: number };
    learningRate?: { initial: number; final: number; scheduler: boolean };
    loss?: LossSummary;
    /** Share of the final optimizer loss that is the regularization penalty (0..1). */
    regularizationShare?: number;
    trees?: { count: number; maxDepthReached: number; avgLeaves: number };
    error?: string;
};

export type RegressionScores = { r2: number; rmse: number; mae: number };
export type ClassificationScores = { accuracy: number; f1: number; mcc: number; auc?: number };

export type PerClassScores = { name: string; recall: number; precision: number };

export type RegressionMetrics = {
    task: 'regression';
    train: RegressionScores;
    test?: RegressionScores;
    baseline: { r2: number };
};

export type ClassificationMetrics = {
    task: 'classification';
    train: ClassificationScores;
    test?: ClassificationScores;
    baseline: { accuracy: number; majorityClass: string };
    perClass?: PerClassScores[];
};

export type MetricsSummary = RegressionMetrics | ClassificationMetrics;

export type FindingSeverity = 'good' | 'info' | 'warning' | 'problem';
export type FindingSection = 'dataset' | 'model' | 'results';

export type FindingId =
    // dataset
    | 'class_imbalance'
    | 'small_test_set'
    | 'no_test_set'
    | 'high_dimensional'
    | 'constant_features'
    | 'strong_single_feature'
    // preprocessing / model
    | 'unscaled_features'
    | 'scaling_irrelevant'
    | 'poly_feature_blowup'
    | 'few_rows_for_capacity'
    | 'knn_k1'
    | 'tree_unlimited_depth'
    | 'regularization_dominates'
    | 'lr_decayed'
    // results
    | 'diverged'
    | 'failed'
    | 'unstable_loss'
    | 'still_improving'
    | 'converged'
    | 'stopped_at_tolerance'
    | 'stopped_by_user'
    | 'overfit_gap'
    | 'underfit'
    | 'near_baseline'
    | 'good_fit'
    | 'weak_class_recall';

export type Finding = {
    id: FindingId;
    severity: FindingSeverity;
    section: FindingSection;
    facts: Record<string, number | string>;
    /** UI control labels that address this finding. */
    actions: string[];
};

export type ExplainerInput = {
    task: SupervisedTask;
    dataset: DatasetSummary;
    preprocessing: PreprocessingSummary;
    model: ModelSummary;
    training: TrainingSummary;
    metrics: MetricsSummary | null;
    findings: Finding[];
    /** Labels of the UI controls a recommendation may refer to. */
    controls: string[];
};

export type ValidationError = { rule: string; message: string };

export type ValidationResult = {
    ok: boolean;
    errors: ValidationError[];
    stats: {
        words: number;
        sections: { heading: string; words: number }[];
        numbers: { token: string; traceable: boolean }[];
    };
};
