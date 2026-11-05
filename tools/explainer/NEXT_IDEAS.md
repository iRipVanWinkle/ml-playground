# Next ideas for the run explainer

Each idea is judged against the code as it is today and against what the first pipeline taught us.

## What the first pipeline taught us

- **A 360M student copies the format and the facts only partly.** On 309 held-out rows the fine-tuned SmolLM2-360M passes the validator 86.7% of the time, but the teacher scored its faithfulness 2.32 of 5, against 3.72 for the deterministic template and 4.46 for the training data itself. Typical failures: advice in the wrong direction ("lower Max Iterations" when the finding says raise it), wrong ranges, misused terms.
- **The validator checks form, not truth.** Numbers are traceable and controls exist, but a wrong diagnosis passes. Any new idea that needs correct reasoning needs either a stricter check or a deterministic core.
- **Quantization costs quality.** On 40 rows the q4 build passed 26, the fp32 export 33. Always evaluate the shipped format, not the Python checkpoint.
- **Toolchain version skew is silent.** optimum-onnx pins transformers 4.x, which ignores `rope_parameters` written by transformers 5 and falls back to a wrong RoPE base without any error. Run a long-prompt logit comparison (`tools/explainer/export/check_logits.py`) after every export.
- **The reusable parts** are `buildExplainerInput`, `analyze`, `validate`, `renderTemplate`, the teacher and judge scripts, the headless runner and the export scripts.

## Summary

| Idea | Data in the code today | Reuse | Effort | Model |
| --- | --- | --- | --- | --- |
| Pre-run config advisor | Yes: dataset and settings are in the store before Start | analyzers, templates, validator, control labels | 3–5 days | None needed; templates suffice |
| Dataset insights narrative | Partly: stats exist, the preview modal does not (see below) | dataset-stats, teacher, pipeline | 1–2 weeks | Small model feasible after template-first |
| Single-prediction explanation | Yes for linear, logistic, tree; the prediction worker returns only the number and probabilities | template approach | 1 week (linear/logistic), 2+ weeks (trees) | Deterministic text; LM optional |
| Run comparison | No: the store keeps one run | analyzers, validator | 1–2 weeks (needs run history) | Deterministic diff plus template |
| Generated tooltips and glossary | Yes: 41 hand-written `*_INFO` strings | teacher, validator | 2–3 days | Teacher only, zero runtime cost |
| Natural language to config | Settings types exist; needs a schema | `CONTROLS`, defaults | 2–3 weeks | Larger model; 360M is not enough |

## 1. Pre-run config advisor

Lint the config and dataset before Start and explain likely problems.

- **Data.** Everything is known before training: dataset, split, normalization, transformations, model settings. `summarizeDataset` already gives feature ranges, class balance and row counts. Many of the analyzer's findings are decidable before the run: unscaled features, unlimited tree depth, KNN with k = 1, a polynomial transform that inflates the feature count, a small test set, class imbalance.
- **Evidence it is worth it.** In our 996 headless runs, 17 failed outright because log normalization met non-positive values (the app throws "Log scaling requires all values to be positive"). A deterministic pre-run check would have prevented all of them.
- **Reuse.** The finding catalogue, `renderTemplate`, control labels and the validator carry over. New work is a `analyzeConfig()` that works without a training report, plus a panel before Start.
- **Model.** None required. Rules plus templates are exact, instant and work offline. Add the LM later only for tone.
- **Effort.** 3–5 days.

## 2. Dataset insights narrative

Explain the dataset in the planned Data Preview modal and suggest the playground's own transforms.

- **Data.** Dataset statistics are available. I did not find a Data Preview modal in the code; the latest commit adds a Table component and a dataset preview in the dataset section, so confirm what is built before scoping.
- **Reuse.** The `dataset` section of `ExplainerInput`, the teacher scripts and the data-generation loop apply with a new input schema. Per-feature insights (skew, outliers, correlations) need new analyzers.
- **Model.** Statements about data are mostly lookups, so a small model should cope if numbers come from code. Our faithfulness result argues for template-first and an LM only for phrasing.
- **Effort.** 1–2 weeks including a new training set.

## 3. Single-prediction explanation

Verbalize linear/logistic weight contributions or a tree decision path in Test Example.

- **Data.** Linear and logistic reports carry `theta`, so per-feature contributions can be computed. The tree report carries `params: EnsembleTree`, which should allow a decision path for single trees; ensembles need an aggregated view. The prediction worker currently returns only a prediction and optional probabilities, so it must also return the contributions or path. KNN needs the neighbours, which the worker does not return either.
- **Model.** The facts are exact numbers and ordered lists. A template does this reliably; an LM adds little and, given our faithfulness result, risks errors.
- **Effort.** About a week for linear and logistic, longer for trees and ensembles.

## 4. Run comparison

Two runs in, what changed and what it did.

- **Data.** The store holds one run (`training.run` plus `trainingReport`), so history must be added first: a list of finished runs with their settings and reports. Everything the explainer needs per run already exists.
- **Reuse.** `buildExplainerInput` per run, then a deterministic diff of settings and metrics. The validator needs a variant where both runs' numbers are traceable.
- **Model.** A diff is cheap to compute exactly; template it. An LM would be an optional paraphrase.
- **Effort.** 1–2 weeks, mostly the history store and its UI.

## 5. Build-time tooltips and glossary

Teacher-written text for every hyperparameter, with zero runtime cost.

- **Data.** 41 hand-written `*_INFO` constants exist today (for example `OPTIMIZER_INFO`, `MODEL_TYPE_INFO`), rendered by `InfoTooltip`.
- **Reuse.** The teacher client, cost cap and validator (extended with a short-text mode) carry over.
- **Model.** The teacher only, run once at build time and committed as static text. Review by a human before merging.
- **Effort.** 2–3 days. The best value per effort of the six.

## 6. Natural language to config

"Show me overfitting on Iris" → a valid config via constrained JSON output.

- **Data.** Model settings and defaults are typed (`src/app/models/types.ts`, `defaults.ts`), which gives a schema. Mapping loose phrases to dataset names and recipes needs a small ontology.
- **Model.** This needs reliable structured output. The 360M student already drops facts on a much easier task, so I would not expect it to emit valid configs. A larger model (1B+) or a rule-based parser for a handful of intents is more realistic. I have not tested grammar-constrained decoding in Transformers.js, so check it before committing.
- **Reuse.** Headless runner and sampled recipes give ready training pairs (config and a phrase that produces it).
- **Effort.** 2–3 weeks, with the highest risk.

## Suggested order

1. Generated tooltips (cheap, no runtime risk).
2. Pre-run config advisor (deterministic, prevents a known failure).
3. Single-prediction explanation, linear and logistic first.
4. Run history, then comparison.
5. Dataset insights, then natural language to config only after a larger student is evaluated.
