# Error Handling

> Fail fast with a clear message at the boundary; the CLI logs the traceback.

---

## Strategy

- Validate inputs where they enter: files and columns in
  `data_loading/loader.py` (`_require_file`, `_validate_columns`), labels in
  `EventVocab.encode` (unknown events raise), probabilities in
  `utils/metrics.normalize_proba` (NaN/inf/shape raise), params in model
  property getters (e.g. `MarkovModel.order` must be in `[1, 5]`).
- Raise built-in exceptions with actionable messages: `FileNotFoundError`
  (missing data, tells you where to download), `ValueError` (bad config,
  unknown registry key — message lists the valid keys), `RuntimeError`
  (calling `transform`/`predict_proba` before `fit`, see `BaseModel._check_fitted`).
- `main.py` is the only place that catches broad `Exception`: it logs the
  traceback to `outputs/logs/main.log` and returns exit code 1.

## Examples

```python
# modeling/__init__.py
if model_type not in MODEL_REGISTRY:
    raise ValueError(f"Unknown model '{model_type}'. Available: {', '.join(sorted(MODEL_REGISTRY))}")

# generation/rollout.py — greedy decoding is not allowed by the brief
if temperature <= 0:
    raise ValueError("temperature must be > 0 (greedy decoding is not allowed here)")
```

## Forbidden

- Silently swallowing errors (`except: pass`) or returning dummy predictions.
- Clipping/renormalising probabilities inside a model to hide NaNs — let
  `normalize_proba` raise so the bug surfaces.
