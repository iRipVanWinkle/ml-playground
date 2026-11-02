import {
    env,
    pipeline,
    TextStreamer,
    type TextGenerationPipeline,
} from '@huggingface/transformers';
import type {
    ExplainerBackend,
    ExplainerDone,
    ExplainerFailure,
    ExplainerLoaded,
    GenerateMessage,
    UIToExplainerMessage,
} from './types';

type PipelineOptions = NonNullable<Parameters<typeof pipeline>[2]>;

// Models are served as plain static files (public/ or VITE_EXPLAINER_MODEL_URL), never from the Hub.
env.allowLocalModels = false;
env.allowRemoteModels = true;
// Weights change while iterating on training; always fetch the current files.
env.useBrowserCache = false;

let loaded: {
    key: string;
    generator: TextGenerationPipeline;
    backend: ExplainerBackend;
    loadMs: number;
} | null = null;

self.onmessage = async (event: MessageEvent<UIToExplainerMessage>) => {
    const { type, payload, requestId } = event.data;
    if (type !== 'generate') return;

    try {
        await generate(payload, requestId);
    } catch (error) {
        const failure =
            error instanceof ExplainerError
                ? error.failure
                : { kind: 'generate' as const, message: messageOf(error) };
        send('failed', requestId, failure);
    }
};

async function generate(payload: GenerateMessage['payload'], requestId?: string) {
    const model = await load(payload.modelUrl, payload.dtype);
    send('loaded', requestId, {
        backend: model.backend,
        loadMs: model.loadMs,
    } satisfies ExplainerLoaded);

    let tokens = 0;
    let text = '';
    const streamer = new TextStreamer(model.generator.tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: (piece: string) => {
            text += piece;
            send('token', requestId, { text: piece });
        },
        token_callback_function: () => {
            tokens++;
        },
    });

    const start = performance.now();
    await model.generator(payload.messages, {
        max_new_tokens: payload.maxNewTokens,
        do_sample: false,
        streamer,
    });
    const seconds = (performance.now() - start) / 1000;

    send('done', requestId, {
        text,
        backend: model.backend,
        loadMs: model.loadMs,
        tokens,
        tokensPerSecond: seconds > 0 ? tokens / seconds : 0,
    } satisfies ExplainerDone);
}

async function load(modelUrl: string, dtype: string) {
    const key = `${modelUrl}|${dtype}`;
    if (loaded?.key === key) return loaded;

    await assertModelExists(modelUrl);

    // Transformers.js only accepts Hub-style ids, so serve "<parent>/<id>/<file>" via the remote host.
    const url = new URL(modelUrl);
    const segments = url.pathname.replace(/\/+$/, '').split('/');
    const modelId = segments.pop()!;
    env.remoteHost = `${url.origin}${segments.join('/')}/`;
    env.remotePathTemplate = '{model}/';

    const start = performance.now();
    const backends: ExplainerBackend[] = (await hasWebGPU()) ? ['webgpu', 'wasm'] : ['wasm'];
    const errors: string[] = [];

    for (const backend of backends) {
        try {
            const generator = (await pipeline('text-generation', modelId, {
                device: backend,
                dtype: dtype as PipelineOptions['dtype'],
            })) as TextGenerationPipeline;
            loaded = { key, generator, backend, loadMs: performance.now() - start };
            return loaded;
        } catch (error) {
            errors.push(`${backend}: ${messageOf(error)}`);
        }
    }

    throw new ExplainerError({ kind: 'load', message: errors.join('; ') });
}

/**
 * A missing file under Vite's dev server returns index.html with status 200,
 * so check that config.json really is JSON before handing over to Transformers.js.
 */
async function assertModelExists(modelUrl: string) {
    let response: Response;
    try {
        response = await fetch(new URL('config.json', modelUrl), { cache: 'no-store' });
    } catch (error) {
        throw new ExplainerError({ kind: 'missing', message: messageOf(error) });
    }
    try {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        JSON.parse(await response.text());
    } catch {
        throw new ExplainerError({ kind: 'missing', message: `No model at ${modelUrl}` });
    }
}

async function hasWebGPU(): Promise<boolean> {
    const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
    if (!gpu) return false;
    try {
        return (await gpu.requestAdapter()) !== null;
    } catch {
        return false;
    }
}

class ExplainerError extends Error {
    readonly failure: ExplainerFailure;

    constructor(failure: ExplainerFailure) {
        super(failure.message);
        this.failure = failure;
    }
}

function messageOf(error: unknown): string {
    return error instanceof Error ? error.message : String(error);
}

function send(type: string, requestId: string | undefined, payload: object) {
    self.postMessage({ type, payload, requestId });
}
