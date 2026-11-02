# Run explainer: offline tools

Training-only code for the run explainer (`src/app/features/explain-run/`). Nothing here is imported by the app or shipped in its bundle. Generated data lives in `data/` (gitignored).

The tools reuse the app's pure core (`buildExplainerInput`, `analyze`, `validate`, `renderTemplate`), so training data, evaluation and the app share one definition of a correct explanation.

## 1. Headless runs

Trains real playground models in Node (TF.js CPU backend) on the built-in datasets, using sampled configs that deliberately include bad ones (high learning rate, no normalization, unlimited tree depth, k = 1, too few iterations, heavy regularization, and so on).

```bash
npm run explainer:runs -- --count 150 --seed 1
```

Writes `data/runs.jsonl` (one `{spec, ms, callbacks, error, input}` per run) and `data/reports/<id>.json.gz` (the raw training report). Runs are seeded and resumable: rerunning the same command skips finished runs.

## 2. Teacher generation

Needs `ANTHROPIC_API_KEY` in the environment. `TEACHER_MODEL` (default `claude-sonnet-5-5`) and `TEACHER_EFFORT` (default `medium`) are optional.

```bash
npm run explainer:generate -- --dry-run              # print the teacher prompt, no API calls
npm run explainer:generate -- --limit 50 --max-cost 3
```

Each run → `ExplainerInput` → teacher → `validate()` → one repair attempt → `data/train.jsonl` / `data/val.jsonl` (chat `messages` with the student's short system prompt, plus `meta`) or `data/rejects.jsonl`. The split is by run, so no run appears in both. `--max-cost` stops before spending more than that many dollars. API usage is logged to `data/generate-log.jsonl`.

## 3. Stats

```bash
npm run explainer:stats
```

Shows the distributions of findings, model families, focus and audience, the number of duplicates, and a token-length histogram with the student's tokenizer and chat template.
