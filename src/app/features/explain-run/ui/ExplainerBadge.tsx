import type { Explanation } from '../hooks/useExplainer';

function Chip({ children }: { children: React.ReactNode }) {
    return (
        <span className="inline-flex items-center rounded-md border px-2 py-0.5 text-xs text-muted-foreground">
            {children}
        </span>
    );
}

export function ExplainerBadge({ explanation }: { explanation: Explanation }) {
    const { source, backend, loadMs, tokensPerSecond, fallbackReason } = explanation;

    return (
        <div className="flex flex-wrap items-center gap-1.5" data-testid="explainer-badge">
            <Chip>{source === 'model' ? 'Model' : 'Template'}</Chip>
            {backend && <Chip>{backend}</Chip>}
            {loadMs !== undefined && <Chip>load {(loadMs / 1000).toFixed(1)} s</Chip>}
            {tokensPerSecond !== undefined && <Chip>{tokensPerSecond.toFixed(1)} tok/s</Chip>}
            {fallbackReason && (
                <span
                    className="text-xs text-muted-foreground"
                    data-testid="explainer-fallback-reason"
                >
                    {fallbackReason}
                </span>
            )}
        </div>
    );
}
