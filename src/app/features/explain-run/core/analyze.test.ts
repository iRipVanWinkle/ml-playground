import { describe, expect, it } from 'vitest';
import { buildExplainerInput } from './build-input';
import { SCENARIOS } from './test-fixtures';
import type { FindingId } from './types';

const ids = (scenario: keyof typeof SCENARIOS) =>
    buildExplainerInput(SCENARIOS[scenario]()).findings.map((f) => f.id);

const EXPECTED: Record<keyof typeof SCENARIOS, { has: FindingId[]; not?: FindingId[] }> = {
    linearGood: { has: ['converged', 'good_fit'], not: ['still_improving', 'overfit_gap'] },
    linearHappinessUnderfit: {
        has: ['still_improving', 'near_baseline', 'small_test_set'],
        not: ['overfit_gap', 'converged'],
    },
    linearStillImprovingUnscaled: {
        has: ['still_improving', 'unscaled_features', 'near_baseline', 'small_test_set'],
        not: ['good_fit'],
    },
    linearDiverged: { has: ['diverged', 'unscaled_features'], not: ['near_baseline', 'converged'] },
    linearPolyOverfit: {
        has: ['poly_feature_blowup', 'overfit_gap', 'few_rows_for_capacity', 'small_test_set'],
    },
    linearTolerance: { has: ['stopped_at_tolerance'], not: ['still_improving'] },
    linearRegularized: { has: ['regularization_dominates', 'underfit'] },
    logisticOvrImbalanced: { has: ['class_imbalance', 'lr_decayed', 'weak_class_recall'] },
    logisticUnstableSgd: { has: ['unstable_loss'], not: ['converged', 'still_improving'] },
    neuralStopped: { has: ['stopped_by_user'], not: ['converged', 'still_improving'] },
    treeUnlimitedOverfit: { has: ['tree_unlimited_depth', 'overfit_gap', 'scaling_irrelevant'] },
    forestRegression: { has: ['good_fit'], not: ['scaling_irrelevant', 'tree_unlimited_depth'] },
    knnK1Unscaled: { has: ['knn_k1', 'unscaled_features', 'small_test_set'] },
    naiveBayesBaseline: { has: ['near_baseline', 'scaling_irrelevant'], not: ['good_fit'] },
    imageNoTest: { has: ['no_test_set', 'high_dimensional', 'few_rows_for_capacity'] },
    failedLog: { has: ['failed'] },
    neuralRegressionUnderfit: { has: ['underfit', 'constant_features'] },
};

describe('analyze', () => {
    it.each(Object.entries(EXPECTED))('%s', (name, { has, not = [] }) => {
        const found = ids(name as keyof typeof SCENARIOS);
        for (const id of has) expect(found, `expected ${id}`).toContain(id);
        for (const id of not) expect(found, `did not expect ${id}`).not.toContain(id);
    });

    it('covers every finding the catalogue defines, except data-dependent ones', () => {
        const all = new Set(
            Object.keys(SCENARIOS).flatMap((s) => ids(s as keyof typeof SCENARIOS)),
        );
        const catalogue: FindingId[] = [
            'class_imbalance',
            'small_test_set',
            'no_test_set',
            'high_dimensional',
            'constant_features',
            'unscaled_features',
            'scaling_irrelevant',
            'poly_feature_blowup',
            'few_rows_for_capacity',
            'knn_k1',
            'tree_unlimited_depth',
            'regularization_dominates',
            'lr_decayed',
            'diverged',
            'failed',
            'unstable_loss',
            'still_improving',
            'converged',
            'stopped_at_tolerance',
            'stopped_by_user',
            'overfit_gap',
            'underfit',
            'near_baseline',
            'good_fit',
            'weak_class_recall',
        ];
        expect(catalogue.filter((id) => !all.has(id))).toEqual([]);
    });

    it('marks overfitting with a large gap as a problem and attaches family-specific actions', () => {
        const finding = buildExplainerInput(SCENARIOS.treeUnlimitedOverfit()).findings.find(
            (f) => f.id === 'overfit_gap',
        )!;
        expect(finding.severity).toBe('problem');
        expect(finding.facts).toMatchObject({ trainAccuracy: 1, testAccuracy: 0.7, gapPoints: 30 });
        expect(finding.actions).toEqual(['Max Depth', 'Min Samples Leaf']);
    });

    it('orders findings by section, then severity', () => {
        const findings = buildExplainerInput(SCENARIOS.linearStillImprovingUnscaled()).findings;
        const sections = findings.map((f) => f.section);
        expect(sections).toEqual(
            [...sections].sort(
                (a, b) =>
                    ['dataset', 'model', 'results'].indexOf(a) -
                    ['dataset', 'model', 'results'].indexOf(b),
            ),
        );
        const results = findings.filter((f) => f.section === 'results');
        expect(results[0].severity).toBe('problem');
    });
});
