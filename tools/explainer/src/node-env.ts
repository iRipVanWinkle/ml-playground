import { ready, setBackend } from '@tensorflow/tfjs';

/**
 * The app reads CSV files through FileReader, which Node lacks. A minimal
 * text-only stand-in lets the tools reuse the app's own dataset loader.
 */
class NodeFileReader {
    result: string | null = null;
    onload: (() => void) | null = null;
    onerror: ((error: unknown) => void) | null = null;

    readAsText(blob: Blob) {
        blob.text().then(
            (text) => {
                this.result = text;
                this.onload?.();
            },
            (error) => this.onerror?.(error),
        );
    }
}

let initialized = false;

export async function initNodeEnv() {
    if (initialized) return;
    initialized = true;
    if (!('FileReader' in globalThis)) {
        Object.assign(globalThis, { FileReader: NodeFileReader });
    }
    // Pure-JS CPU backend: deterministic and needs no native bindings.
    await setBackend('cpu');
    await ready();
}
