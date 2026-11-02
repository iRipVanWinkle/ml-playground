import type { ExplainerInput, ExplainOptions } from '../core';

export type ExplanationSource = 'model' | 'template';
export type Verdict = 'up' | 'down';

export type FeedbackEntry = {
    input: ExplainerInput;
    options: ExplainOptions;
    output: string;
    source: ExplanationSource;
    verdict: Verdict;
    note?: string;
    createdAt: string;
};

const STORAGE_KEY = 'ml-playground.explainer.feedback';

export function loadFeedback(): FeedbackEntry[] {
    try {
        const raw = localStorage.getItem(STORAGE_KEY);
        return raw ? (JSON.parse(raw) as FeedbackEntry[]) : [];
    } catch {
        return [];
    }
}

/** Returns false when the browser refuses storage (private mode, quota). */
export function saveFeedback(entry: FeedbackEntry): boolean {
    try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify([...loadFeedback(), entry]));
        return true;
    } catch {
        return false;
    }
}

export function toJsonl(entries: FeedbackEntry[]): string {
    return entries.map((entry) => JSON.stringify(entry)).join('\n') + (entries.length ? '\n' : '');
}

export function downloadFeedback(entries: FeedbackEntry[]): void {
    const blob = new Blob([toJsonl(entries)], { type: 'application/jsonl' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `explainer-feedback-${new Date().toISOString().slice(0, 10)}.jsonl`;
    link.click();
    URL.revokeObjectURL(url);
}
