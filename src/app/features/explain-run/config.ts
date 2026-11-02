/** The explainer is off unless VITE_EXPLAINER=1 or the page URL has ?explainer. */
export function isExplainerEnabled(): boolean {
    if (import.meta.env.VITE_EXPLAINER === '1') return true;
    try {
        return new URLSearchParams(window.location.search).has('explainer');
    } catch {
        return false;
    }
}

/** Absolute URL of the model directory; defaults to public/models/run-explainer/ under the Vite base path. */
export function explainerModelUrl(): string {
    const configured =
        import.meta.env.VITE_EXPLAINER_MODEL_URL ||
        `${import.meta.env.BASE_URL}models/run-explainer/`;
    const url = new URL(configured, window.location.href).href;
    return url.endsWith('/') ? url : `${url}/`;
}

export const EXPLAINER_DTYPE = import.meta.env.VITE_EXPLAINER_MODEL_DTYPE || 'q4';

export const MAX_NEW_TOKENS = 512;
