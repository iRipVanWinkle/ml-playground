import { useState } from 'react';
import { ChevronDown, ThumbsDown, ThumbsUp } from 'lucide-react';
import { Button, Collapsible, Textarea } from '@/app/shared/ui';
import type { Explanation } from '../hooks/useExplainer';
import { downloadFeedback, loadFeedback, saveFeedback, type Verdict } from '../lib/feedback';

function Section({ title, children }: { title: string; children: React.ReactNode }) {
    return (
        <div className="flex flex-col gap-1">
            <p className="text-xs font-medium">{title}</p>
            {children}
        </div>
    );
}

function Json({ value }: { value: unknown }) {
    return (
        <pre className="max-h-72 overflow-auto rounded-md bg-muted p-2 text-xs">
            {JSON.stringify(value, null, 2)}
        </pre>
    );
}

export function DebugDisclosure({ explanation }: { explanation: Explanation }) {
    const [note, setNote] = useState('');
    const [saved, setSaved] = useState<Verdict | null>(null);
    const [savedCount, setSavedCount] = useState(() => loadFeedback().length);
    const [storageFailed, setStorageFailed] = useState(false);
    const { input, validation, modelText, source } = explanation;

    const rate = (verdict: Verdict) => {
        const ok = saveFeedback({
            input,
            options: explanation.options,
            output: explanation.output,
            source,
            verdict,
            note: note.trim() || undefined,
            createdAt: new Date().toISOString(),
        });
        setStorageFailed(!ok);
        if (ok) {
            setSaved(verdict);
            setSavedCount((count) => count + 1);
        }
    };

    return (
        <Collapsible className="rounded-md border">
            <Collapsible.Trigger className="group flex w-full items-center justify-between px-3 py-2 text-xs font-medium">
                Debug
                <ChevronDown className="size-4 transition-transform group-data-[state=open]:rotate-180" />
            </Collapsible.Trigger>
            <Collapsible.Content
                className="flex flex-col gap-3 border-t p-3"
                data-testid="explainer-debug"
            >
                <Section
                    title={`Validator: ${validation.ok ? 'passed' : 'failed'} · ${validation.stats.words} words`}
                >
                    {validation.errors.length > 0 && (
                        <ul className="list-disc pl-5 text-xs text-destructive">
                            {validation.errors.map((error, i) => (
                                <li key={i}>
                                    [{error.rule}] {error.message}
                                </li>
                            ))}
                        </ul>
                    )}
                </Section>

                {modelText !== undefined && source === 'template' && (
                    <Section title="Rejected model output">
                        <pre className="max-h-72 overflow-auto whitespace-pre-wrap rounded-md bg-muted p-2 text-xs">
                            {modelText}
                        </pre>
                    </Section>
                )}

                <Section title={`Findings (${input.findings.length})`}>
                    <Json value={input.findings} />
                </Section>

                <Section title="Input JSON">
                    <Json value={input} />
                </Section>

                <Section title="Feedback">
                    <Textarea
                        value={note}
                        onChange={(e) => setNote(e.target.value)}
                        placeholder="Optional note"
                        aria-label="Feedback note"
                    />
                    <div className="flex flex-wrap items-center gap-2">
                        <Button
                            size="sm"
                            variant={saved === 'up' ? 'default' : 'outline'}
                            onClick={() => rate('up')}
                            aria-label="Good explanation"
                        >
                            <ThumbsUp />
                        </Button>
                        <Button
                            size="sm"
                            variant={saved === 'down' ? 'default' : 'outline'}
                            onClick={() => rate('down')}
                            aria-label="Bad explanation"
                        >
                            <ThumbsDown />
                        </Button>
                        <Button
                            size="sm"
                            variant="ghost"
                            disabled={savedCount === 0}
                            onClick={() => downloadFeedback(loadFeedback())}
                        >
                            Export feedback ({savedCount})
                        </Button>
                        {saved && <span className="text-xs text-muted-foreground">Saved</span>}
                        {storageFailed && (
                            <span className="text-xs text-destructive">
                                Browser storage is unavailable
                            </span>
                        )}
                    </div>
                </Section>
            </Collapsible.Content>
        </Collapsible>
    );
}
