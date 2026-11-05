import { EventEmitter } from '@/ml/events/EventEmitter';
import { TrainingController } from '@/ml/controllers/TrainingController';
import { Randomizer } from '@/ml/random/Randomizer';
import { DatasetManager } from '@/app/shared/workers/DatasetManager';
import { getWorkerRegistry } from '@/app/models/worker-registry';
import { createPreprocessingPipeline } from '@/app/features/control-training/helpers';
import type { TrainingReport, TrainingSettings } from '@/app/models/types';
import { buildExplainerInput, type RunRecord } from '@/app/features/explain-run/core';
import * as linear from '@/app/models/linear/defaults';
import * as logistic from '@/app/models/logistic/defaults';
import * as neural from '@/app/models/neural/defaults';
import * as tree from '@/app/models/tree/defaults';
import * as knn from '@/app/models/knn/defaults';
import * as naiveBayes from '@/app/models/naive-bayes/defaults';
import { loadDataset } from './datasets';
import type { RunResult, RunSpec } from './types';

/**
 * Trains one real playground model in Node, mirroring TrainingOrchestrator
 * (worker registry, preprocessing pipeline, live metrics) minus the browser parts.
 */
export async function trainHeadless(spec: RunSpec): Promise<{ record: RunRecord } & RunResult> {
    const dataset = await loadDataset({
        path: spec.datasetPath,
        taskType: spec.taskType,
        trainTestSplit: spec.trainTestSplit,
        shuffleData: spec.shuffleData,
        seed: spec.seed,
    });
    const settings: TrainingSettings = {
        taskType: spec.taskType,
        modelSettings: spec.modelSettings,
        systemSettings: { backend: 'cpu', randomSeed: spec.seed },
        dataSettings: spec.dataSettings,
        dataset,
    };

    const worker = getWorkerRegistry().get(spec.modelSettings.type);
    const emitter = new EventEmitter();
    const controller = new TrainingController(emitter);
    const datasetManager = new DatasetManager(dataset);
    Randomizer.setSeed(spec.seed);

    const errors: string[] = [];
    let callbacks = 0;
    let stoppedByUser = false;
    let report: TrainingReport | null = null;
    const start = performance.now();

    try {
        const model = createPreprocessingPipeline(
            worker.modelFactory(settings, emitter, controller),
            spec.dataSettings,
            emitter,
        );
        const liveMetrics = worker.liveMetricsFactory(model, datasetManager, settings);
        // Trees emit one callback per node expansion; the UI only keeps the final
        // report, so compute metrics once per tree after training instead.
        const isTree = spec.modelSettings.type === 'tree';
        const lastTreeCallback = new Map<number, unknown>();
        const pending: Promise<void>[] = [];

        emitter.on('error', (message: string) => {
            errors.push(message);
            controller.stop();
        });
        emitter.on('state', (state: string) => {
            if (state !== 'transforming') return;
            // A throw here escapes the emitter as an unhandled rejection and kills the whole batch.
            try {
                const train = datasetManager.getTrainingData();
                const test = datasetManager.getTestData();
                model.prepareFeatures(train.X, true);
                model.prepareLabels(train.y);
                if (test) {
                    model.prepareFeatures(test.X);
                    model.prepareLabels(test.y);
                }
            } catch (error) {
                errors.push(error instanceof Error ? error.message : String(error));
                controller.stop();
            }
        });
        emitter.on('callback', (params: { threadId?: number }) => {
            callbacks++;
            if (isTree) {
                lastTreeCallback.set(params.threadId ?? 0, params);
            } else {
                pending.push(
                    liveMetrics.calculateMetrics(params as never).then((r) => {
                        report = r as TrainingReport;
                    }),
                );
            }
            if (spec.stopAfterCallbacks !== undefined && callbacks >= spec.stopAfterCallbacks) {
                stoppedByUser = true;
                controller.stop();
            }
        });

        const train = datasetManager.getTrainingData();
        const theta = await model.train(train.X, train.y);
        await Promise.all(pending);
        for (const params of lastTreeCallback.values()) {
            report = (await liveMetrics.calculateMetrics(params as never)) as TrainingReport;
        }

        if (theta && typeof (theta as { dispose?: () => void }).dispose === 'function') {
            (theta as { dispose: () => void }).dispose();
        }
        model.dispose(true);
        liveMetrics.dispose?.();
    } catch (error) {
        errors.push(error instanceof Error ? error.message : String(error));
    } finally {
        datasetManager.dispose();
    }

    const ms = Math.round(performance.now() - start);
    const error = errors[0];
    if (!report) {
        // The app keeps the model's empty default report when a run fails before its first callback.
        report = defaultReport(settings);
    }

    const record: RunRecord = {
        settings,
        report,
        datasetName: dataset.name ?? spec.datasetPath,
        stoppedByUser: stoppedByUser && !error,
        error,
    };
    return { record, spec, ms, callbacks, error, input: buildExplainerInput(record) };
}

/** Mirrors each model definition's defaultReport(), without importing the UI registry. */
function defaultReport({ modelSettings, taskType }: TrainingSettings): TrainingReport {
    const regression = taskType === 'regression';
    switch (modelSettings.type) {
        case 'linear':
            return linear.DEFAULT_REPORT;
        case 'logistic':
            return logistic.DEFAULT_REPORT;
        case 'neural':
            return regression
                ? neural.DEFAULT_REGRESSION_REPORT
                : neural.DEFAULT_CLASSIFICATION_REPORT;
        case 'tree':
            return regression ? tree.DEFAULT_REGRESSION_REPORT : tree.DEFAULT_CLASSIFICATION_REPORT;
        case 'knn':
            return regression ? knn.DEFAULT_REGRESSION_REPORT : knn.DEFAULT_CLASSIFICATION_REPORT;
        case 'naive-bayes':
            return naiveBayes.DEFAULT_REPORT;
        default:
            throw new Error(`${modelSettings.type} is out of scope for the explainer`);
    }
}
