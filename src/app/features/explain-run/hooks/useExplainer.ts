import { useEffect, useRef, useState } from 'react';
import { WorkerManager } from '@/app/shared/workers/manager';
import type { TrainingReport } from '@/app/models/types';
import type { RunMeta } from '@/app/store';
import {
    buildExplainerInput,
    buildMessages,
    renderTemplate,
    validate,
    type ExplainerInput,
    type ExplainOptions,
    type ValidationResult,
} from '../core';
import { EXPLAINER_DTYPE, MAX_NEW_TOKENS, explainerModelUrl } from '../config';
import type { ExplanationSource } from '../lib/feedback';
import type {
    ExplainerBackend,
    ExplainerDone,
    ExplainerFailure,
    ExplainerLoaded,
    ExplainerToken,
    UIToExplainerMessage,
} from '../workers/types';

import ExplainerWorker from '../workers/explainer.worker.ts?worker';

export type Explanation = {
    run: RunMeta;
    options: ExplainOptions;
    input: ExplainerInput;
    /** The text shown to the user: the model's if it passed validation, else the template. */
    output: string;
    source: ExplanationSource;
    /** Raw model text, kept for debugging even when it was rejected. */
    modelText?: string;
    validation: ValidationResult;
    backend?: ExplainerBackend;
    loadMs?: number;
    tokensPerSecond?: number;
    fallbackReason?: string;
};

export type ExplainerStatus = 'idle' | 'loading' | 'generating' | 'done';

const FAILURE_REASON: Record<ExplainerFailure['kind'], string> = {
    missing: 'model not found',
    load: 'model failed to load',
    generate: 'generation failed',
};

export function useExplainer() {
    const workerRef = useRef<WorkerManager<UIToExplainerMessage, unknown> | null>(null);
    const [status, setStatus] = useState<ExplainerStatus>('idle');
    const [streamed, setStreamed] = useState('');
    const [explanation, setExplanation] = useState<Explanation | null>(null);
    const [buildError, setBuildError] = useState<string | null>(null);

    useEffect(() => {
        return () => {
            workerRef.current?.terminate();
            workerRef.current = null;
        };
    }, []);

    const explain = (run: RunMeta, report: TrainingReport, options: ExplainOptions) => {
        let input: ExplainerInput;
        let template: string;
        try {
            input = buildExplainerInput({
                settings: run.settings,
                report,
                datasetName: run.settings.dataset.name ?? 'custom',
                stoppedByUser: run.stoppedByUser,
                error: run.error,
            });
            template = renderTemplate(input, options);
        } catch (error) {
            setBuildError(error instanceof Error ? error.message : String(error));
            return;
        }
        setBuildError(null);

        const finish = (result: Omit<Explanation, 'run' | 'options' | 'input'>) => {
            setExplanation({ run, options, input, ...result });
            setStatus('done');
            unsubscribe.forEach((off) => off());
        };

        const fallBackToTemplate = (fallbackReason: string, extra: Partial<Explanation> = {}) =>
            finish({
                output: template,
                source: 'template',
                validation: validate(template, input, options),
                fallbackReason,
                ...extra,
            });

        workerRef.current ??= new WorkerManager<UIToExplainerMessage, unknown>(
            () => new ExplainerWorker(),
        );
        const worker = workerRef.current;

        let text = '';
        let loadedInfo: ExplainerLoaded | undefined;
        const unsubscribe = [
            worker.on<ExplainerLoaded>('loaded', (info) => {
                loadedInfo = info;
                setStatus('generating');
            }),
            worker.on<ExplainerToken>('token', ({ text: piece }) => {
                text += piece;
                setStreamed(text);
            }),
            worker.on<ExplainerDone>('done', (done) => {
                const modelText = done.text.trim();
                const validation = validate(modelText, input, options);
                const meta = {
                    modelText,
                    backend: done.backend,
                    loadMs: done.loadMs,
                    tokensPerSecond: done.tokensPerSecond,
                };
                if (validation.ok) {
                    finish({ output: modelText, source: 'model', validation, ...meta });
                } else {
                    fallBackToTemplate(
                        `model output failed validation (${validation.errors[0].rule})`,
                        meta,
                    );
                }
            }),
            worker.on<ExplainerFailure>('failed', (failure) => {
                fallBackToTemplate(`${FAILURE_REASON[failure.kind]}: ${failure.message}`, {
                    backend: loadedInfo?.backend,
                    loadMs: loadedInfo?.loadMs,
                });
            }),
            worker.on<Error>('error', (error) => {
                fallBackToTemplate(`worker error: ${error.message}`);
            }),
        ];

        setStreamed('');
        setExplanation(null);
        setStatus('loading');

        worker.postMessage({
            type: 'generate',
            payload: {
                modelUrl: explainerModelUrl(),
                dtype: EXPLAINER_DTYPE,
                messages: buildMessages(input, options),
                maxNewTokens: MAX_NEW_TOKENS,
            },
        });
    };

    return { status, streamed, explanation, buildError, explain };
}
