import { describe, expect, it } from 'vitest';
import { buildExplainerInput, isExplainable } from './build-input';
import { SCENARIOS, makeDataset, makeRun, regressionReport } from './test-fixtures';

describe('buildExplainerInput', () => {
    it('summarizes the dataset', () => {
        const input = buildExplainerInput(SCENARIOS.logisticOvrImbalanced());
        expect(input.dataset.rows).toEqual({ train: 120, test: 40, testShare: 25 });
        expect(input.dataset.classes).toEqual([
            { name: 'class A', train: 80, share: 66.7 },
            { name: 'class B', train: 30, share: 25 },
            { name: 'class C', train: 10, share: 8.3 },
        ]);
        expect(input.dataset.featureNames).toEqual(['x1', 'x2', 'x3', 'x4']);
    });

    it('measures feature scales and correlation for regression', () => {
        const input = buildExplainerInput(SCENARIOS.linearStillImprovingUnscaled());
        expect(input.dataset.featureScale).toMatchObject({
            widestFeature: 'x2',
            narrowestFeature: 'x1',
            ratio: 1000,
        });
        expect(input.dataset.targetStats).toBeDefined();
        expect(input.dataset.strongestFeature?.name).toBe('x2');
    });

    it('strips a byte-order mark from the target name and hides pixel names', () => {
        const dataset = makeDataset({ task: 'regression' });
        dataset.headers[0] = '﻿Happiness.Score';
        const run = makeRun({
            model: SCENARIOS.linearGood().settings.modelSettings,
            dataset,
            report: SCENARIOS.linearGood().report,
        });
        expect(buildExplainerInput(run).dataset.target).toBe('Happiness.Score');
        expect(buildExplainerInput(SCENARIOS.imageNoTest()).dataset.featureNames).toEqual([]);
    });

    it('counts features added by transformations', () => {
        const input = buildExplainerInput(SCENARIOS.linearPolyOverfit());
        // 4 originals + monomials of degree 2..5 in 4 variables (10 + 20 + 35 + 56)
        expect(input.preprocessing).toMatchObject({ featuresBefore: 4, featuresAfter: 125 });
        expect(input.model.parameters).toBe(126);
    });

    it('counts neural network parameters layer by layer', () => {
        const input = buildExplainerInput(SCENARIOS.neuralStopped());
        // 2 inputs → 8 relu → 1 sigmoid
        expect(input.model.parameters).toBe(3 * 8 + 9 * 1);
        expect(input.model.settings.Layers).toBe('8 relu, 1 sigmoid');
    });

    it.each([
        ['linearGood', 'max-iterations'],
        ['linearTolerance', 'tolerance'],
        ['linearDiverged', 'diverged'],
        ['neuralStopped', 'stopped'],
        ['treeUnlimitedOverfit', 'completed'],
        ['failedLog', 'failed'],
    ] as const)('detects the outcome of %s as %s', (scenario, outcome) => {
        expect(buildExplainerInput(SCENARIOS[scenario]()).training.outcome).toBe(outcome);
    });

    it('drops metrics and keeps the finite loss for a diverged run', () => {
        const input = buildExplainerInput(SCENARIOS.linearDiverged());
        expect(input.metrics).toBeNull();
        expect(input.training.loss?.curve.every((p) => Number.isFinite(p.loss))).toBe(true);
        expect(input.training.iterations).toEqual({ done: 62, max: 100 });
    });

    it('averages one-vs-rest curves and applies the learning rate schedule', () => {
        const { training } = buildExplainerInput(SCENARIOS.logisticOvrImbalanced());
        expect(training.iterations).toEqual({ done: 200, max: 200 });
        expect(training.loss?.first).toBe(0.7);
        expect(training.loss?.curve).toHaveLength(8);
        // 0.01 * (1 / (1 + 199)) ^ 0.5
        expect(training.learningRate).toEqual({ initial: 0.01, final: 0.000707, scheduler: true });
    });

    it('measures the regularization share of the loss', () => {
        expect(
            buildExplainerInput(SCENARIOS.linearRegularized()).training.regularizationShare,
        ).toBe(0.8);
    });

    it('summarizes tree ensembles', () => {
        expect(buildExplainerInput(SCENARIOS.forestRegression()).training.trees).toEqual({
            count: 3,
            maxDepthReached: 4,
            avgLeaves: 13.3,
        });
    });

    it('computes the majority baseline and per-class recall on the test set', () => {
        const metrics = buildExplainerInput(SCENARIOS.logisticOvrImbalanced()).metrics;
        expect(metrics?.task).toBe('classification');
        if (metrics?.task !== 'classification') return;
        expect(metrics.baseline.majorityClass).toBe('class A');
        expect(metrics.test?.accuracy).toBe(0.829); // 34 / 41
        expect(metrics.perClass?.find((c) => c.name === 'class C')).toEqual({
            name: 'class C',
            recall: 0.25,
            precision: 0.5,
        });
    });

    it('uses training scores and no test metrics when there is no test set', () => {
        const metrics = buildExplainerInput(SCENARIOS.imageNoTest()).metrics;
        expect(metrics?.test).toBeUndefined();
        expect(metrics?.train).toBeDefined();
    });

    it('only accepts supervised runs of v1 model families', () => {
        const run = makeRun({
            model: { type: 'k-means' } as never,
            task: 'clustering',
            dataset: makeDataset({ task: 'regression' }),
            report: regressionReport('linear', null, null),
        });
        expect(isExplainable(run)).toBe(false);
        expect(() => buildExplainerInput(run)).toThrow('Unsupported run');
        expect(isExplainable(SCENARIOS.knnK1Unscaled())).toBe(true);
    });

    it('lists the controls of the model family', () => {
        const { controls } = buildExplainerInput(SCENARIOS.knnK1Unscaled());
        expect(controls).toContain('Neighbors (K)');
        expect(controls).not.toContain('Learning Rate');
        expect(buildExplainerInput(SCENARIOS.logisticUnstableSgd()).controls).toContain(
            'Batch Size',
        );
    });
});
