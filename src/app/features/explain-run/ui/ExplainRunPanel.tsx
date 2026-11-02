import { useState } from 'react';
import { Sparkles } from 'lucide-react';
import { Button, Field, Select } from '@/app/shared/ui';
import { useLastRun, useTrainingReport, useTrainingState } from '@/app/store';
import { isExplainable, type Audience, type Focus } from '../core';
import { useExplainer } from '../hooks/useExplainer';
import { ExplanationText } from './ExplanationText';
import { ExplainerBadge } from './ExplainerBadge';
import { DebugDisclosure } from './DebugDisclosure';

const AUDIENCES: { value: Audience; label: string }[] = [
    { value: 'beginner', label: 'Beginner' },
    { value: 'intermediate', label: 'Intermediate' },
];

const FOCUSES: { value: Focus; label: string }[] = [
    { value: 'full', label: 'Full run' },
    { value: 'dataset', label: 'Dataset' },
    { value: 'model', label: 'Model' },
    { value: 'metrics', label: 'Results' },
];

const STATUS_TEXT = {
    loading: 'Loading the explainer…',
    generating: 'Writing the explanation…',
} as const;

export default function ExplainRunPanel() {
    const run = useLastRun();
    const report = useTrainingReport();
    const trainingState = useTrainingState();
    const { status, streamed, explanation, buildError, explain } = useExplainer();
    const [audience, setAudience] = useState<Audience>('beginner');
    const [focus, setFocus] = useState<Focus>('full');

    const finished = trainingState === 'completed' || trainingState === 'error';
    if (!run || !finished || !isExplainable(run)) return null;

    const busy = status === 'loading' || status === 'generating';
    // An explanation of an earlier run is stale once a new run starts
    const current = explanation?.run === run ? explanation : null;

    return (
        <div className="flex flex-col gap-3 rounded-lg border p-4" data-testid="explain-run-panel">
            <div className="flex flex-wrap items-end gap-3">
                <Field label="Audience" htmlFor="explainerAudience">
                    <Select value={audience} onValueChange={(v) => setAudience(v as Audience)}>
                        <Select.Trigger id="explainerAudience" className="w-40">
                            <Select.Value />
                        </Select.Trigger>
                        <Select.Content>
                            {AUDIENCES.map((option) => (
                                <Select.Item key={option.value} value={option.value}>
                                    {option.label}
                                </Select.Item>
                            ))}
                        </Select.Content>
                    </Select>
                </Field>
                <Field label="Focus" htmlFor="explainerFocus">
                    <Select value={focus} onValueChange={(v) => setFocus(v as Focus)}>
                        <Select.Trigger id="explainerFocus" className="w-40">
                            <Select.Value />
                        </Select.Trigger>
                        <Select.Content>
                            {FOCUSES.map((option) => (
                                <Select.Item key={option.value} value={option.value}>
                                    {option.label}
                                </Select.Item>
                            ))}
                        </Select.Content>
                    </Select>
                </Field>
                <Button
                    onClick={() => explain(run, report, { audience, focus })}
                    disabled={busy}
                    data-testid="explain-run-button"
                >
                    <Sparkles />
                    Explain this run
                </Button>
            </div>

            {busy && <p className="text-xs text-muted-foreground">{STATUS_TEXT[status]}</p>}
            {buildError && (
                <p className="text-xs text-destructive">Could not explain this run: {buildError}</p>
            )}

            {busy && streamed && <ExplanationText text={streamed} />}
            {!busy && current && (
                <>
                    <ExplanationText text={current.output} />
                    <ExplainerBadge explanation={current} />
                    <DebugDisclosure
                        key={`${current.output}|${current.options.focus}|${current.options.audience}`}
                        explanation={current}
                    />
                </>
            )}
        </div>
    );
}
