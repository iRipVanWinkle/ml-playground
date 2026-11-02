# Task: add a distilled "run explainer" LLM to ML Playground

You are working in the **ml-playground** repo (React + TypeScript + Vite, TF.js, feature-sliced architecture, training in a Web Worker). Goal: after a training run, a small on-device LM explains the dataset, the model configuration and the results in plain **English**. The model is trained separately, offline. Then I run the existing UI locally and manually test what it produces.

Work on a new branch `feat/run-explainer`. Work in phases. **Stop and report at every ⏸** and wait for my go-ahead. Never spend Anthropic API money beyond a pilot without confirmation.

## Read first

1. `AGENTS.md`, `README.md`, `package.json` scripts. Follow the repo conventions; they override anything generic in this prompt. In particular: `src/ml/` is pure and uses only relative imports; `npm run check` must stay green.
2. `tools/explainer/reference/`: a prototype I made outside this repo. `src/types.ts`, `analyze.ts`, `sample.ts`, `prompts.ts`, `validate.ts`, `generate.ts`. Reuse its ideas and code where they fit. **Its schema was written without seeing this repo** (it assumes epochs, a validation split and only neural nets). The playground has iterations, a train/test split, many model families, preprocessing and richer metrics, so adapt the schema to reality and don't force reality into the prototype.
3. Notion design docs may be stale. The code is the source of truth.

## Core principles (non-negotiable)

1. **Facts come from code, words from the model.** Deterministic analyzers turn a run into structured findings; the LM only verbalizes them.
2. **One validator** (prototype `validate.ts`, adapted) defines correct output: fixed headings, length limits, and every number in the text must be traceable to the input. Never loosen it to make data pass; argue at a checkpoint if a rule is wrong.
3. **The same pure core** (input builder + analyzers + validator + templates) is used by data generation, evaluation and the app. No React in it.
4. **Training-only code never ships in the app bundle.** Data generation, training and export live in `tools/explainer/`.
5. **The feature is off by default** behind a flag, so the existing UI is unchanged unless I enable it.
6. No secrets in git. `ANTHROPIC_API_KEY` comes from the environment. Generated data and model weights are gitignored.

## Phase 0: Recon ⏸

Report on each of these:

- **Run data actually available.** The shape of the training report the worker streams and what the stores keep after training ends: per-iteration loss? test metrics only at the end or also live? confusion matrix? LR schedule? early-stopping reason? dataset metadata and preprocessing choices? Point to exact files and types.
- **Model families** and which are iterative (curves) vs one-shot (final metrics only).
- **Headless feasibility.** Can `src/ml` training (`TrainingController` or equivalent) run in Node with the TF.js CPU backend on the built-in datasets? Measure how long a typical run takes.
- **Proposal:**
  - an `ExplainerInput` schema grounded in the real report;
  - a findings catalogue for v1;
  - where the shared core lives, respecting the layer rules;
  - how the UI entry point will look.

**v1 scope:** regression and classification, all their model families. Clustering and anomaly detection are out of scope; mention what v2 would need.

**Findings to consider** (keep only what the available data supports, add playground-specific ones):

- **Loss curve:** divergence, oscillation (LR too high), plateau, still improving at max iterations, stopped early by patience.
- **Generalization:** train/test gap, with model-specific causes such as an unlimited tree depth with train accuracy 1.0, or KNN with k=1.
- **Baselines:** performance vs a trivial baseline (majority class; R² = 0).
- **Class balance:** class imbalance, and weak minority recall from the confusion matrix.
- **Data size:** few rows relative to model capacity.
- **Preprocessing:**
  - a gradient-based model or KNN trained on unnormalized features with very different ranges;
  - a polynomial transform that inflates the feature count;
  - a log transform on non-positive data, if detectable.
- **Hyperparameters:** a regularization strength that dominates the loss, and LR scheduler effects.

## Phase 1: Core + UI with template fallback ⏸

Build the manual-testing loop **before** any model exists:

- **Shared pure core**, unit-tested with Vitest:
  - `buildExplainerInput(report, opts)` from the real stores/report;
  - `analyze()`;
  - `validate()`;
  - `renderTemplate()`: a deterministic English explanation for every finding, always passing the validator.
- **Fixed output contract (English only).**
  - **Inputs:** `audience` (`beginner` | `intermediate`) and `focus` (`full` | `dataset` | `model` | `metrics`).
  - **Headings:** `## Dataset`, `## Model`, `## Training results`, `## What to try next`.
  - **Word limits:** carry them over from the prototype.
  - **Recommendations:** only actions that exist in the playground UI (its real hyperparameter and preprocessing names).
- **UI behind a flag** (`VITE_EXPLAINER=1` and/or `?explainer` URL param). After a run finishes, show an "Explain this run" panel near the training results. Keep presentation simple, using existing components:
  - audience/focus selectors;
  - streamed text with minimal rendering of headings and `- ` bullets;
  - a badge: model or template, backend, load time, tokens/s.
- **Debug disclosure for manual testing:**
  - the exact JSON input;
  - the findings;
  - the validator result;
  - 👍/👎 buttons plus an optional note, stored in localStorage;
  - "Export feedback" that downloads JSONL of `{input, output, source, verdict, note}`. I will feed this back into the eval set.
- **Inference runs in a dedicated Web Worker** (Transformers.js), following the repo's worker patterns (typed messages, `WorkerManager` style). Lazy-load on first click. WebGPU with WASM fallback. If the model is missing, fails to load, or produces text that fails validation, show the template and say why in the badge.
- **Model location** is configurable: default `public/models/run-explainer/` (gitignored) for local dev, overridable via `VITE_EXPLAINER_MODEL_URL`. Check this works with the Vite base path. GitHub Pages deploy is out of scope (GitHub's file size limits make weights a later hosting decision).

## Phase 2: Training data ⏸ pilot, ⏸ full run

All under `tools/explainer/`.

- **Preferred source: real runs.** If Phase 0 showed headless training is feasible, write a seeded runner that trains real playground models in Node.
  - Use the built-in datasets × sampled configs, deliberately including bad ones (high LR, no normalization, unlimited tree depth, k=1, too few iterations, heavy regularization), so every finding appears often enough.
  - Save raw reports.
  - Add a synthetic-perturbation layer (prototype `sample.ts` approach) only for findings real runs can't produce.
- **Generation:** report → `buildExplainerInput` → teacher (Anthropic API; model from `TEACHER_MODEL`, default `claude-sonnet-5-5`) → `validate` → one repair attempt → `data/train.jsonl`, `data/val.jsonl`, `data/rejects.jsonl` in chat `messages` format with `meta`.
- **Pilot: 50 examples.** Report the reject rate and top reasons, plus 3 kept examples and 2 rejects.
- **Full run: about 3000 examples** (ask first). Then report:
  - the distribution of findings, model families, focus and audience;
  - duplicates;
  - a token-length histogram with the student's tokenizer and chat template.

## Phase 3: Fine-tune ⏸

- Python project in `tools/explainer/train/` (venv or `uv`). Pin the versions actually installed.
- **Student:** `HuggingFaceTB/SmolLM2-360M-Instruct` by default (English-only task). Make it configurable; also try `SmolLM2-135M-Instruct` if eval in Phase 4 suggests size headroom.
- **Training setup:**
  - transformers + TRL `SFTTrainer` + PEFT LoRA, loss on assistant tokens only;
  - start with r=16, alpha=32, dropout 0.05 on all linear projections;
  - lr 2e-4 cosine, 2–3 epochs, `max_seq_length` from Phase 2;
  - keep the best checkpoint on val, then merge.
- **Check the installed TRL/PEFT signatures** in source or docs instead of relying on memory; these APIs change.
- **No CUDA/MPS:** produce an equivalent Colab notebook and stop.

## Phase 4: Evaluate ⏸

- Expose the shared validator to Python via a small Node CLI (JSONL in, per-row results and a summary out). Do not re-implement it in Python.
- **Compare on `val.jsonl` with greedy decoding:**
  - the base student;
  - the fine-tuned student;
  - the template renderer as a floor.
- **Metrics:**
  - validator pass rate overall and per focus and per model family;
  - finding coverage and faithfulness, judged by the teacher on a 100-row sample with a 1–5 rubric;
  - mean length.
- **Deliver** a comparison table plus 3 side-by-side examples, including a failure.

## Phase 5: Export and wire into the UI ⏸

- Use the **current** Transformers.js docs for the recommended ONNX export path for decoder-only text-generation models (v4 changed it). Prefer the official tooling.
- Produce q4 and q8 variants and report their sizes.
- Verify in Node with `@huggingface/transformers` on 10 val rows: validator pass rate vs the Python model.
- Install into `public/models/run-explainer/` and confirm the Phase 1 panel uses it. Give me exact steps to run the UI and test: commands, flag, a few dataset/config combos that trigger different findings.

## Phase 6: Next ideas (short doc)

Write `tools/explainer/NEXT_IDEAS.md`. Assess each idea against the actual codebase: data availability, what is reusable from this pipeline, rough effort, and whether a small on-device model is enough or a larger one is needed.

- **Pre-run config advisor.** Lint the config and dataset before Start and explain likely problems.
- **Dataset insights narrative** for the planned Data Preview modal, suggesting the playground's own transforms.
- **Single-prediction explanation** in Test Example. Verbalize linear/logistic weight contributions or a tree decision path.
- **Run comparison.** Two runs in, what changed and what it did out.
- **Build-time generated tooltips and glossary** for every hyperparameter. Teacher only, zero runtime cost.
- **Natural-language → config** ("show me overfitting on Iris") via constrained JSON output.

## Engineering rules

- TypeScript strict, no unexplained `any`; Python with type hints.
- Fixed seeds; save configs next to artifacts.
- Small commits per phase with clear messages; `npm run check` green at every commit.
- When something fails, show the real error and your diagnosis before changing approach. Don't silently swap libraries, models or scope.
