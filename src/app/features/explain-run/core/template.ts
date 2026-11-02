import { CONTROLS, HEADINGS, SECTIONS_BY_FOCUS, WORD_LIMITS, type SectionKey } from './constants';
import { toPercent } from './numbers';
import { countWords } from './validate';
import type { Audience, ExplainerInput, ExplainOptions, Finding, FindingSection } from './types';

const C = CONTROLS;

/** Formats a number exactly as it appears in the input (thousands separators only). */
function n(value: number | string): string {
    if (typeof value === 'string') return value;
    return value.toLocaleString('en-US', { maximumFractionDigits: 20 });
}

/** Formats a 0..1 fraction from the input as a percentage. */
function pct(fraction: number): string {
    return `${n(toPercent(fraction))}%`;
}

function str(value: number | string | undefined): string {
    return value === undefined ? '' : n(value);
}

function list(items: string[]): string {
    if (items.length <= 1) return items.join('');
    return `${items.slice(0, -1).join(', ')} or ${items[items.length - 1]}`;
}

/* ---------------- section bodies ---------------- */

function datasetSentences(input: ExplainerInput, audience: Audience): Part[] {
    const { dataset, task } = input;
    const parts: Part[] = [
        core(
            `The ${dataset.name} dataset has ${n(dataset.rows.train)} training rows and ${n(dataset.rows.test)} test rows.`,
        ),
        detail(
            dataset.isImage
                ? `Each example is an image with ${n(dataset.features)} pixel values, and the target is "${dataset.target}".`
                : `Each row has ${n(dataset.features)} input ${dataset.features === 1 ? 'feature' : 'features'} and the target is "${dataset.target}".`,
        ),
    ];

    const imbalanced = input.findings.some((f) => f.id === 'class_imbalance');
    if (task === 'classification' && dataset.classes?.length && !imbalanced) {
        const [first] = dataset.classes;
        const last = dataset.classes[dataset.classes.length - 1];
        parts.push(
            detail(
                dataset.classes.length === 2
                    ? `The two classes are "${first.name}" (${n(first.share)}%) and "${last.name}" (${n(last.share)}%).`
                    : `The most common class is "${first.name}" (${n(first.share)}%) and the rarest is "${last.name}" (${n(last.share)}%).`,
            ),
        );
    }
    if (task === 'regression' && dataset.targetStats) {
        const s = dataset.targetStats;
        parts.push(
            detail(
                `The target ranges from ${n(s.min)} to ${n(s.max)} with an average of ${n(s.mean)}.`,
            ),
        );
    }
    parts.push(...findingsFor(input, 'dataset', audience));
    if (audience === 'beginner') {
        parts.push(
            explain(
                'The model learns from the training rows, and the test rows show how well it handles data it has never seen.',
            ),
        );
    }
    return parts;
}

const FAMILY_INTRO: Record<ExplainerInput['model']['family'], string> = {
    linear: 'Linear Regression fits a weighted sum of the features to predict the target.',
    logistic: 'Logistic Regression turns a weighted sum of the features into class probabilities.',
    neural: 'A neural network stacks layers of simple units to learn non-linear patterns.',
    tree: 'A decision tree splits the data with yes/no questions about the features.',
    knn: 'K-Nearest Neighbors predicts from the most similar training rows instead of learning weights.',
    'naive-bayes':
        'Naive Bayes models how the features are distributed within each class and picks the most likely class.',
};

function modelSentences(input: ExplainerInput, audience: Audience): Part[] {
    const { model, preprocessing } = input;
    const s = model.settings;
    const sentences: string[] = [];

    switch (model.family) {
        case 'linear':
        case 'logistic':
        case 'neural': {
            const what =
                model.family === 'neural'
                    ? `${model.name} with layers ${str(s[C.layers])}`
                    : model.family === 'logistic'
                      ? `${model.name} (${str(s[C.classificationType])})`
                      : model.name;
            sentences.push(
                `The model is ${what}, trained with ${str(s[C.optimizer])} at a Learning Rate of ${str(s[C.learningRate])} for up to ${str(s[C.maxIterations])} iterations.`,
            );
            if (s[C.regularization] !== 'None') {
                sentences.push(
                    `It uses ${str(s[C.regularization])} regularization with Lambda ${str(s[C.lambda])}.`,
                );
            }
            break;
        }
        case 'tree': {
            const ensemble =
                s[C.estimators] !== undefined ? ` with ${str(s[C.estimators])} Estimators` : '';
            sentences.push(
                `The model is ${str(s[C.modelVariant])}${ensemble}, using the ${str(s[C.criterion])} criterion and Max Depth ${str(s[C.maxDepth])}.`,
            );
            break;
        }
        case 'knn':
            sentences.push(
                `The model is K-Nearest Neighbors with Neighbors (K) set to ${str(s[C.neighbors])}, ${str(s[C.distance])} distance and ${str(s[C.weights])} weights.`,
            );
            break;
        case 'naive-bayes':
            sentences.push(`The model is ${str(s[C.variant])} Naive Bayes.`);
            break;
    }

    sentences.push(
        preprocessing.normalization === 'None'
            ? 'The features were not normalized.'
            : `The features were scaled with ${preprocessing.normalization} normalization.`,
    );
    if (preprocessing.transformations.length) {
        const names = preprocessing.transformations.map((t) => `${t.type} (degree ${n(t.degree)})`);
        sentences.push(
            `${list(names)} expanded the ${n(preprocessing.featuresBefore)} features to ${n(preprocessing.featuresAfter)}.`,
        );
    }
    if (model.parameters) {
        sentences.push(`It has ${n(model.parameters)} trainable parameters.`);
    }

    const [first, ...rest] = sentences;
    return [
        core(first),
        ...rest.map(detail),
        ...findingsFor(input, 'model', audience),
        ...(audience === 'beginner' ? [explain(FAMILY_INTRO[model.family])] : []),
    ];
}

function trainingSentence(input: ExplainerInput): string {
    const { training, model } = input;
    const it = training.iterations;
    const loss = training.loss;

    switch (training.outcome) {
        case 'diverged':
            return `Training diverged: the loss stopped being a valid number after ${n(it?.done ?? 0)} iterations, so no reliable scores exist.`;
        case 'failed':
            return `Training failed with the error "${training.error ?? 'unknown error'}".`;
        case 'stopped':
            return it
                ? `You stopped training after ${n(it.done)} of ${n(it.max)} iterations.`
                : 'You stopped training before it finished.';
        case 'tolerance':
            return `Training stopped early after ${n(it?.done ?? 0)} iterations because the loss reached the Tolerance${loss ? ` (final loss ${n(loss.last)})` : ''}.`;
        case 'max-iterations':
            return loss
                ? `Training ran all ${n(it?.max ?? 0)} iterations and the loss fell from ${n(loss.first)} to ${n(loss.last)}.`
                : `Training ran all ${n(it?.max ?? 0)} iterations.`;
        case 'completed':
            if (training.trees) {
                const t = training.trees;
                return t.count === 1
                    ? `The tree grew to depth ${n(t.maxDepthReached)} with ${n(t.avgLeaves)} leaves.`
                    : `The ${n(t.count)} trees grew up to depth ${n(t.maxDepthReached)} with about ${n(t.avgLeaves)} leaves each.`;
            }
            return `${model.name} needs no iterative training; it was fitted in a single pass.`;
    }
}

function resultsSentences(input: ExplainerInput, audience: Audience): Part[] {
    return [
        core(trainingSentence(input)),
        ...metricsSentences(input),
        ...findingsFor(input, 'results', audience),
        ...metricsExplanations(input, audience),
    ];
}

function metricsSentences(input: ExplainerInput): Part[] {
    const { metrics } = input;
    if (!metrics) return [];

    if (metrics.task === 'regression') {
        return [
            core(
                metrics.test
                    ? `On the test set R² is ${n(metrics.test.r2)} and RMSE is ${n(metrics.test.rmse)}, compared with R² ${n(metrics.train.r2)} on the training set.`
                    : `On the training set R² is ${n(metrics.train.r2)} and RMSE is ${n(metrics.train.rmse)}.`,
            ),
        ];
    }

    return [
        core(
            metrics.test
                ? `Accuracy is ${pct(metrics.test.accuracy)} on the test set and ${pct(metrics.train.accuracy)} on the training set.`
                : `Accuracy on the training set is ${pct(metrics.train.accuracy)}.`,
        ),
        detail(
            `Always guessing "${metrics.baseline.majorityClass}" would score ${pct(metrics.baseline.accuracy)}.`,
        ),
    ];
}

function metricsExplanations(input: ExplainerInput, audience: Audience): Part[] {
    const { metrics } = input;
    if (!metrics) return [];
    if (metrics.task === 'regression') {
        return audience === 'beginner'
            ? [
                  explain(
                      'R² close to one means near-perfect predictions, while zero means no better than always predicting the average.',
                  ),
              ]
            : [];
    }
    const scores = metrics.test ?? metrics.train;
    return audience === 'intermediate'
        ? [explain(`F1 is ${n(scores.f1)} and MCC is ${n(scores.mcc)}.`)]
        : [];
}

/* ---------------- findings ---------------- */

function describe(finding: Finding, audience: Audience): string {
    const f = finding.facts;
    const beginner = audience === 'beginner';

    switch (finding.id) {
        case 'class_imbalance':
            return `The classes are imbalanced: "${str(f.majorityClass)}" makes up ${str(f.majorityShare)}% of training rows but "${str(f.minorityClass)}" only ${str(f.minorityShare)}%, so accuracy can hide mistakes on the rare class.`;
        case 'small_test_set':
            return `The test set is small (${str(f.testRows)} rows): each row is ${str(f.onePredictionShare)}% of it, so test scores are noisy.`;
        case 'no_test_set':
            return 'There is no test set, so all scores come from data the model trained on.';
        case 'high_dimensional':
            return `With ${str(f.features)} features and ${str(f.trainRows)} training rows, the model has many inputs to weigh.`;
        case 'constant_features':
            return `${str(f.constantFeatures)} features never change in the training data and carry no information.`;
        case 'strong_single_feature':
            return `"${str(f.feature)}" alone is strongly related to the target (correlation ${str(f.correlation)}).`;
        case 'unscaled_features':
            return beginner
                ? `The features have very different ranges ("${str(f.widestFeature)}" spans ${str(f.widestRange)}, "${str(f.narrowestFeature)}" only ${str(f.narrowestRange)}), and without normalization the large one dominates.`
                : `Feature ranges differ by a factor of ${str(f.ratio)} ("${str(f.widestFeature)}" vs "${str(f.narrowestFeature)}"), which hurts this model without normalization.`;
        case 'scaling_irrelevant':
            return `${str(f.normalization)} normalization has little effect on this model, which does not depend on feature scale.`;
        case 'poly_feature_blowup':
            return `The degree ${str(f.degree)} Polynomial transformation grew ${str(f.featuresBefore)} features into ${str(f.featuresAfter)}, which makes overfitting easier.`;
        case 'few_rows_for_capacity':
            return `There are only ${str(f.rowsPerParameter)} training rows per parameter (${str(f.trainRows)} rows, ${str(f.parameters)} parameters), so the model can memorize the data.`;
        case 'knn_k1':
            return beginner
                ? 'With Neighbors (K) at 1, each training row is its own nearest neighbor, so the training score is always perfect and says nothing.'
                : 'With K = 1 the training score is trivially perfect and predictions follow every noisy point.';
        case 'tree_unlimited_depth':
            return `Max Depth is ${str(f.maxDepth)}, so the tree can keep splitting until it memorizes the training rows.`;
        case 'regularization_dominates':
            return `The regularization penalty is ${str(f.penaltyShare)}% of the final loss, so it pushes the weights toward zero more than the data pulls them.`;
        case 'lr_decayed':
            return `The scheduler shrank the Learning Rate from ${str(f.initialLearningRate)} to ${str(f.finalLearningRate)}, so late updates were tiny.`;
        case 'diverged':
            return beginner
                ? `The steps were too large at a Learning Rate of ${str(f.learningRate)}, so the weights grew out of control.`
                : `A Learning Rate of ${str(f.learningRate)} made the updates overshoot until the loss blew up.`;
        case 'failed':
            return 'No model was trained, so there are no scores to report.';
        case 'unstable_loss':
            return `The loss went up in ${str(f.increaseShare)}% of the steps, a sign the Learning Rate of ${str(f.learningRate)} is too high.`;
        case 'still_improving':
            return `The loss was still falling at the end (down another ${str(f.tailImprovement)}% in the last tenth of training), so more iterations would help.`;
        case 'converged':
            return `The loss had flattened out by the end, so more iterations would change little.`;
        case 'stopped_at_tolerance':
            return 'The run reached its target loss, so it ended before using all iterations.';
        case 'stopped_by_user':
            return 'The scores describe the model at the moment training was stopped.';
        case 'overfit_gap':
            return f.gapPoints !== undefined
                ? `Training accuracy is ${str(f.gapPoints)} points higher than test accuracy, which means the model is overfitting.`
                : `R² drops from ${str(f.trainR2)} on training data to ${str(f.testR2)} on test data, which means the model is overfitting.`;
        case 'underfit':
            return f.trainAccuracy !== undefined
                ? `Even on the training data accuracy is only ${pct(Number(f.trainAccuracy))}, so the model is too simple for this data.`
                : `Even on the training data R² is only ${str(f.trainR2)}, so the model is too simple for this data.`;
        case 'near_baseline':
            return f.accuracy !== undefined
                ? `The ${str(f.set)} accuracy of ${pct(Number(f.accuracy))} is no better than always guessing "${str(f.majorityClass)}".`
                : `The ${str(f.set)} R² of ${str(f.r2)} means the model does no better than predicting the average.`;
        case 'good_fit':
            return f.accuracy !== undefined
                ? `A ${str(f.set)} accuracy of ${pct(Number(f.accuracy))} with a small train/test gap is a good result.`
                : `A ${str(f.set)} R² of ${str(f.r2)} with a small train/test gap is a good result.`;
        case 'weak_class_recall':
            return `Class "${str(f.className)}" is often missed: only ${pct(Number(f.recall))} of its ${str(f.set)} rows are recognized.`;
    }
}

function recommend(finding: Finding): string | null {
    const f = finding.facts;
    const actions = finding.actions;

    switch (finding.id) {
        case 'unscaled_features':
            return `Set ${C.normalization} to Z-Score so all features share a similar scale.`;
        case 'failed':
            return actions.length
                ? `Set ${C.normalization} to Z-Score, because Log normalization needs every value to be positive.`
                : null;
        case 'poly_feature_blowup':
            return `Lower the Polynomial degree in ${C.transformations} to keep the feature count small.`;
        case 'knn_k1':
            return `Raise ${C.neighbors} to ${str(f.suggestedK)} so each prediction averages several nearby rows.`;
        case 'tree_unlimited_depth':
            return `Set ${C.maxDepth} to ${str(f.suggestedMaxDepth)} or raise ${C.minSamplesLeaf} so the tree stops memorizing rows.`;
        case 'regularization_dominates':
            return `Lower ${C.lambda} so the penalty stops overwhelming the data.`;
        case 'lr_decayed':
            return `Turn off the scheduler (${C.scheduler}) or raise the ${C.learningRate} so late steps still make progress.`;
        case 'diverged':
            return actions.includes(C.normalization)
                ? `Lower the ${C.learningRate} to ${str(f.suggestedLearningRate)} and set ${C.normalization} to Z-Score.`
                : `Lower the ${C.learningRate} to ${str(f.suggestedLearningRate)} to keep the updates stable.`;
        case 'unstable_loss':
            return actions.includes(C.batchSize)
                ? `Lower the ${C.learningRate} or raise the ${C.batchSize} to smooth the loss curve.`
                : `Lower the ${C.learningRate} to smooth the loss curve.`;
        case 'still_improving':
            return `Raise ${C.maxIterations} to ${str(f.suggestedMaxIterations)} so the loss can keep falling.`;
        case 'small_test_set':
        case 'no_test_set':
            return `Lower the ${C.split} percentage so more rows are held out for testing.`;
        case 'overfit_gap':
            return actions.length
                ? `Make the model simpler with ${list(actions.slice(0, 2))} to narrow the gap between training and test scores.`
                : null;
        case 'few_rows_for_capacity':
            return `Make the model smaller with ${list(actions.slice(0, 2))}, since there are only ${str(f.rowsPerParameter)} rows per parameter.`;
        case 'underfit':
        case 'near_baseline':
            return actions.length
                ? `Give the model more flexibility through ${list(actions.slice(0, 2))} so it can capture the pattern.`
                : null;
        default:
            return null;
    }
}

/**
 * Causes before symptoms: fixing divergence, scaling or too few iterations
 * usually also fixes a score near the baseline, so those come first.
 */
const RECOMMENDATION_PRIORITY: Finding['id'][] = [
    'failed',
    'diverged',
    'unscaled_features',
    'still_improving',
    'unstable_loss',
    'lr_decayed',
    'regularization_dominates',
    'knn_k1',
    'tree_unlimited_depth',
    'poly_feature_blowup',
    'overfit_gap',
    'few_rows_for_capacity',
    'near_baseline',
    'underfit',
    'no_test_set',
    'small_test_set',
];

const TRAINING_ISSUES: Finding['id'][] = [
    'diverged',
    'unstable_loss',
    'still_improving',
    'unscaled_features',
    'lr_decayed',
];

function recommendationRank(finding: Finding): number {
    const rank = RECOMMENDATION_PRIORITY.indexOf(finding.id);
    return rank === -1 ? RECOMMENDATION_PRIORITY.length : rank;
}

const DEFAULT_RECOMMENDATIONS: Record<ExplainerInput['model']['family'], string> = {
    linear: `Add a Polynomial transformation in ${C.transformations} to let the model fit curved patterns.`,
    logistic: `Add a Polynomial transformation in ${C.transformations} to allow curved decision boundaries.`,
    neural: `Change the ${C.layers} to see how a smaller or larger network behaves.`,
    tree: `Change ${C.maxDepth} to see how tree size trades training fit for test accuracy.`,
    knn: `Change ${C.neighbors} to see how smoothing affects the test score.`,
    'naive-bayes': `Switch the ${C.variant} to compare Gaussian and Quadratic class models.`,
};

/* ---------------- assembly ---------------- */

/** Lower rank = kept first when a section runs out of words. */
type Part = { text: string; rank: number };

const core = (text: string): Part => ({ text, rank: 0 });
const detail = (text: string): Part => ({ text, rank: 3 });
const explain = (text: string): Part => ({ text, rank: 4 });

function findingsFor(input: ExplainerInput, section: FindingSection, audience: Audience): Part[] {
    return input.findings
        .filter((f) => f.section === section)
        .map((f) => ({
            text: describe(f, audience),
            rank: f.severity === 'problem' || f.severity === 'warning' ? 1 : 2,
        }));
}

/** Picks parts by rank until the word limit, then prints them in their natural order. */
function fit(parts: Part[], limit: number): string {
    const order = parts.map((part, index) => ({ ...part, index })).sort((a, b) => a.rank - b.rank);
    const kept = new Set<number>();
    let words = 0;
    for (const part of order) {
        const w = countWords(part.text);
        if (kept.size && words + w > limit) continue;
        kept.add(part.index);
        words += w;
    }
    return parts
        .filter((_, index) => kept.has(index))
        .map((p) => p.text)
        .join(' ');
}

const FOCUS_SECTION: Record<ExplainOptions['focus'], FindingSection | null> = {
    full: null,
    dataset: 'dataset',
    model: 'model',
    metrics: 'results',
};

function recommendations(
    input: ExplainerInput,
    focus: ExplainOptions['focus'],
    limit: number,
): string {
    const focusSection = FOCUS_SECTION[focus];
    const ranked = [...input.findings].sort(
        (a, b) =>
            Number(a.section !== focusSection && focusSection !== null) -
                Number(b.section !== focusSection && focusSection !== null) ||
            recommendationRank(a) - recommendationRank(b),
    );

    // While training itself is broken or unfinished, more model capacity is premature advice
    const trainingIssue = input.findings.some((f) => TRAINING_ISSUES.includes(f.id));

    const bullets: string[] = [];
    const covered = new Set<string>();
    let words = 0;
    for (const finding of ranked) {
        if (trainingIssue && (finding.id === 'underfit' || finding.id === 'near_baseline'))
            continue;
        const text = recommend(finding);
        if (!text || bullets.length >= WORD_LIMITS.maxBullets) continue;
        // skip advice whose controls an earlier bullet already covers
        if (finding.actions.length && finding.actions.every((a) => covered.has(a))) continue;
        const w = countWords(text);
        if (bullets.length && words + w > limit) continue;
        bullets.push(`- ${text}`);
        finding.actions.forEach((a) => covered.add(a));
        words += w;
    }
    if (!bullets.length) bullets.push(`- ${DEFAULT_RECOMMENDATIONS[input.model.family]}`);
    return bullets.join('\n');
}

export function renderTemplate(input: ExplainerInput, options: ExplainOptions): string {
    const { audience, focus } = options;
    const limits =
        focus === 'full'
            ? WORD_LIMITS.full
            : {
                  dataset: WORD_LIMITS.focused.section,
                  model: WORD_LIMITS.focused.section,
                  results: WORD_LIMITS.focused.section,
                  next: WORD_LIMITS.focused.next,
              };

    const bodies: Record<SectionKey, () => string> = {
        dataset: () => fit(datasetSentences(input, audience), limits.dataset),
        model: () => fit(modelSentences(input, audience), limits.model),
        results: () => fit(resultsSentences(input, audience), limits.results),
        next: () => recommendations(input, focus, limits.next),
    };

    return SECTIONS_BY_FOCUS[focus].map((key) => `${HEADINGS[key]}\n${bodies[key]()}`).join('\n\n');
}
