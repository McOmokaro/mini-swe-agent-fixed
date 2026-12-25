# FIXES — mini-swe-agent-fixed

A fork of [SWE-agent/mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) (MIT).
Base commit: `eea7bc9` (upstream, `--depth 1` clone). Original license: see `LICENSE.md`.

## Why this fork exists

We traced the **unmodified** harness with Sentry Agent Tracing across a 5-lane matrix and
two deep-dive runs (`deep_v2`: a 13-step obstacle course). The traces exposed two defects
that kill real runs on models outside LiteLLM's built-in registry — exactly the models
newer providers ship (custom OpenAI-compatible endpoints, freshly released models, free
tiers):

### Defect 1 — unknown models crash every run at step 1

**Symptoms in traces:** the very first `chat` span fails in ~4–16 ms with
`ValueError: Please set model.context_window.`; the `invoke_agent` span closes as
`internal_error`. The model works fine — the *harness* dies before calling it.

**Root cause:** `LitellmModel.context_window` only knew `config.context_window` and
LiteLLM's registry. Any model absent from the registry (e.g. an endpoint serving
`nvidia/nemotron-*`) threw before the first API call.

**Fix:** resolution chain `config.context_window` → LiteLLM registry →
`MSWEA_CONTEXT_WINDOW` env → safe default `128000` **with a warning**. Explicit config
still wins; nothing else changes. (`src/minisweagent/models/litellm_model.py`)

### Defect 2 — unregistered or free models kill the run mid-flight (cost lookup)

**Symptoms in traces:** a run that finished its API call died at cost calculation:
`RuntimeError: Error calculating cost for model …`; also triggered by legitimate
**free-tier models** (cost 0.0 treated as an error).

**Root cause:** `_calculate_cost` raised unless `cost_tracking: ignore_errors` was set —
an opt-out users must know exists *before* the crash.

**Fix:** mode `default` now **warns and continues** (cost recorded as 0.0);
`ignore_errors` stays silent; a new mode **`error`** restores the strict upstream
behavior for anyone who wants it. (`src/minisweagent/models/litellm_model.py` +
`LitellmModelConfig`)

### CI repair — upstream workflows, stale after the `src/` migration

Found by the fork's own GitHub Actions runs (failure notifications on the first pushes):

- **Pylint workflow ran `pylint minisweagent/` at the repo root**, where no such path exists
  (the package lives at `src/minisweagent/`). Where pylint's module-import fallback could
  not resolve the editable package, it exited `F0001: No module named minisweagent/`.
  Fixed by targeting the real path: `pylint src/minisweagent/ --errors-only`. (Locally the
  only remaining findings are `E0401 import-error` for optional extras that CI installs
  via `.[full]`; our changed files produce zero findings.)
- **`tests/context/test_truncate.py::test_unknown_context_window`** asserted the old
  hard-failure contract (raise `ValueError` during context sizing). With fix #1 the contract
  is a fallback; the test now asserts the fallback chain (env override → safe default) and
  that the agent constructs successfully.

> **CI receipts:** all four workflows green on `7445956` — **Pytest: `674 passed, 13 skipped, 0 failed` (113s)** · **Pylint: success** · build-docs + markdown-link check green.

## Scope

- Fixes apply to the LiteLLM model path (`LitellmModel`). The vendor adapters
  (Portkey / OpenRouter / Requesty) intentionally keep upstream strict behavior in this
  fork — they were not part of the traced failure; their tests are unchanged.
- Nothing else changed. No formatting churn, no refactors.

## Verification

```bash
PYTHONPATH=src python -m pytest tests/models/test_context_window.py::test_registry_context_window \
    tests/models/test_litellm_textbased_model.py -q
# → 10 passed
```

Both changes have dedicated tests (`test_registry_context_window`,
`test_litellm_model_cost_zero_cost_continues_by_default_fork`,
`test_litellm_model_cost_validation_zero_cost` updated for strict mode).

## Try it

```bash
PYTHONPATH=src python -m minisweagent.run.hello_world --task "Create hello.txt and verify it"
# use any model string, including ones LiteLLM does not know — it will warn, not crash
```

Traced evidence of the fixed harness (external tracer, Sentry Agent Tracing):
see the `fixed_v1` conversation in the traced project — the same harness that used to
die at step 1 now completes multi-step tasks with `context_window` resolved by fallback
and cost tracking in warn-and-continue mode.
