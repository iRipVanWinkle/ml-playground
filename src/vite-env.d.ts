/// <reference types="vite/client" />

declare module '*?worker' {
    const workerConstructor: {
        new (): Worker;
    };
    export default workerConstructor;
}

interface ImportMetaEnv {
    /** "1" enables the run explainer panel. */
    readonly VITE_EXPLAINER?: string;
    /** Overrides the explainer model directory (default: <base>/models/run-explainer/). */
    readonly VITE_EXPLAINER_MODEL_URL?: string;
    /** ONNX weights variant to load, e.g. "q4" or "q8" (default: q4). */
    readonly VITE_EXPLAINER_MODEL_DTYPE?: string;
}
