import type { ChatMessage } from '../core';

export type ExplainerBackend = 'webgpu' | 'wasm';

export type GenerateMessage = {
    type: 'generate';
    payload: {
        /** Absolute URL of the model directory (ends with "/"). */
        modelUrl: string;
        dtype: string;
        messages: ChatMessage[];
        maxNewTokens: number;
    };
    requestId?: string;
};

export type UIToExplainerMessage = GenerateMessage & { sentAt?: number };

export type ExplainerLoaded = { backend: ExplainerBackend; loadMs: number };
export type ExplainerToken = { text: string };
export type ExplainerDone = {
    text: string;
    backend: ExplainerBackend;
    loadMs: number;
    tokens: number;
    tokensPerSecond: number;
};

/** Why the model could not produce text; `missing` means no model was found at the URL. */
export type ExplainerFailure = { kind: 'missing' | 'load' | 'generate'; message: string };
