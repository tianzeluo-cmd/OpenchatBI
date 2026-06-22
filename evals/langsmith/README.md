# LangSmith evals for OpenChatBI

This directory contains a LangSmith-ready offline evaluation workflow for OpenChatBI.

## Goals

The evaluation is split into three layers so regressions are easier to locate:

1. `route`
   Check whether the request goes to `data_retrieval` or `troubleshooting`.
2. `text2sql`
   If the `text2sql` tool is invoked, check:
   - whether the selected catalog store type is correct (`mysql` / `elasticsearch` / `mongodb`)
   - whether the selected schema is correct (`table` / `index` / `collection`)
   - whether the generated query text is correct (`sql` / `dsl` / `pipeline`)
3. `answer`
   Check whether the final answer is correct.

## Dataset

The dataset lives in:

- `evals/langsmith/cases/smoke_cases.yaml`

Current smoke example:

- user message: `检索作者为Jerry的文章记录`
- expected route: `data_retrieval`
- expected catalog store type: `elasticsearch`
- expected schema selection: `default.article_test`

## Config file

The LangSmith config is now managed through:

- tracked template: `evals/langsmith/.env.langsmith.example`
- local ignored file: `evals/langsmith/.env.langsmith`
- helper script: `evals/langsmith/run_smoke_eval.sh`

Copy the template once if needed:

```bash
cp evals/langsmith/.env.langsmith.example evals/langsmith/.env.langsmith
```

Then edit `evals/langsmith/.env.langsmith` and fill in your real API key, experiment name, and metadata.

`tests/evals/conftest.py` will auto-load this file, so you can run `pytest` directly without manually exporting env vars.

## Run locally without syncing to LangSmith

```bash
LANGSMITH_TEST_TRACKING=false ./evals/langsmith/run_smoke_eval.sh
```

## Run and sync to LangSmith

```bash
./evals/langsmith/run_smoke_eval.sh
```

If LangSmith returns `401 Invalid token`, the API key in `evals/langsmith/.env.langsmith` is invalid, revoked, or copied incorrectly.
Create a new key in LangSmith Settings and replace `LANGSMITH_API_KEY`.

Useful optional metadata:

```bash
OPENCHATBI_EVAL_MODEL="gpt-4.1"
OPENCHATBI_PROMPT_VERSION="router-v3_text2sql-v7"
OPENCHATBI_EVAL_ENV="staging"
OPENCHATBI_EVAL_RUNNER="mock"
```

These fields are attached to the LangSmith experiment through `tests/evals/conftest.py`.

## Next step

Replace `openchatbi.evaluation.mock_runner.run_mock_case` with a real runner that:

1. invokes the OpenChatBI SDK or graph
2. captures the actual route
3. captures whether `text2sql` was called
4. records the selected catalog store type, schema selection, and generated query
5. returns the final answer
