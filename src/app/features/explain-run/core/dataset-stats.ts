import type { Dataset } from '@/app/shared/types';
import { THRESHOLDS } from './constants';
import { round, toPercent } from './numbers';
import type { ClassShare, DatasetSummary, FeatureScale, SupervisedTask } from './types';

export function summarizeDataset(
    dataset: Dataset,
    task: SupervisedTask,
    name: string,
): DatasetSummary {
    const trainRows = dataset.trainInputFeatures.length;
    const testRows = dataset.testInputFeatures.length;
    const features = dataset.trainInputFeatures[0]?.length ?? 0;
    const featureNames = dataset.headers.slice(1);
    const isImage = Boolean(dataset.isImage);

    const summary: DatasetSummary = {
        name,
        target: (dataset.headers[0] ?? 'target').replace(/^\uFEFF/, ''),
        features,
        featureNames: isImage ? [] : featureNames.slice(0, THRESHOLDS.maxFeatureNames),
        isImage,
        rows: {
            train: trainRows,
            test: testRows,
            testShare: trainRows + testRows ? toPercent(testRows / (trainRows + testRows)) : 0,
        },
    };

    if (task === 'classification') {
        summary.classes = classShares(dataset);
    } else {
        summary.targetStats = targetStats(dataset.trainTargetLabels.map((row) => row[0]));
    }

    if (!isImage && features > 0) {
        const ranges = featureRanges(dataset.trainInputFeatures);
        summary.featureScale = featureScale(ranges, featureNames);
        summary.constantFeatures = ranges.filter((r) => r === 0).length;

        if (task === 'regression' && features <= 50) {
            summary.strongestFeature = strongestFeature(dataset, featureNames);
        }
    }

    return summary;
}

export function countClasses(labels: number[][]): Map<number, number> {
    const counts = new Map<number, number>();
    for (const [label] of labels) counts.set(label, (counts.get(label) ?? 0) + 1);
    return counts;
}

export function className(dataset: Dataset, label: number): string {
    return dataset.categories?.[label] ?? String(label);
}

function classShares(dataset: Dataset): ClassShare[] {
    const counts = countClasses(dataset.trainTargetLabels);
    const total = dataset.trainTargetLabels.length;

    return [...counts.entries()]
        .sort(([la, a], [lb, b]) => b - a || la - lb)
        .slice(0, THRESHOLDS.maxClasses)
        .map(([label, count]) => ({
            name: className(dataset, label),
            train: count,
            share: toPercent(count / total),
        }));
}

function targetStats(values: number[]) {
    const mean = values.reduce((a, b) => a + b, 0) / values.length;
    const variance = values.reduce((a, v) => a + (v - mean) ** 2, 0) / values.length;
    return {
        min: round(Math.min(...values)),
        max: round(Math.max(...values)),
        mean: round(mean),
        std: round(Math.sqrt(variance)),
    };
}

function featureRanges(rows: number[][]): number[] {
    const n = rows[0].length;
    const min = Array<number>(n).fill(Infinity);
    const max = Array<number>(n).fill(-Infinity);
    for (const row of rows) {
        for (let j = 0; j < n; j++) {
            if (row[j] < min[j]) min[j] = row[j];
            if (row[j] > max[j]) max[j] = row[j];
        }
    }
    return max.map((m, j) => m - min[j]);
}

function featureScale(ranges: number[], names: string[]): FeatureScale | undefined {
    const usable = ranges.map((range, index) => ({ range, index })).filter((r) => r.range > 0);
    if (usable.length < 2) return undefined;

    const narrow = usable.reduce((a, b) => (b.range < a.range ? b : a));
    const wide = usable.reduce((a, b) => (b.range > a.range ? b : a));

    return {
        smallestRange: round(narrow.range),
        largestRange: round(wide.range),
        ratio: round(wide.range / narrow.range),
        narrowestFeature: names[narrow.index] ?? `feature ${narrow.index + 1}`,
        widestFeature: names[wide.index] ?? `feature ${wide.index + 1}`,
    };
}

function strongestFeature(dataset: Dataset, names: string[]) {
    const X = dataset.trainInputFeatures;
    const y = dataset.trainTargetLabels.map((row) => row[0]);
    let best: { name: string; correlation: number } | undefined;

    for (let j = 0; j < X[0].length; j++) {
        const r = pearson(
            X.map((row) => row[j]),
            y,
        );
        if (Number.isFinite(r) && (!best || Math.abs(r) > Math.abs(best.correlation))) {
            best = { name: names[j] ?? `feature ${j + 1}`, correlation: round(r) };
        }
    }

    return best;
}

function pearson(a: number[], b: number[]): number {
    const n = a.length;
    const meanA = a.reduce((s, v) => s + v, 0) / n;
    const meanB = b.reduce((s, v) => s + v, 0) / n;
    let cov = 0;
    let varA = 0;
    let varB = 0;
    for (let i = 0; i < n; i++) {
        const da = a[i] - meanA;
        const db = b[i] - meanB;
        cov += da * db;
        varA += da * da;
        varB += db * db;
    }
    return cov / Math.sqrt(varA * varB);
}
