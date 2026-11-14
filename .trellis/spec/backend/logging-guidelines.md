# Logging Guidelines

---

## Setup

- `utils/logger.setup_logger` configures the root logger once (console +
  `outputs/logs/main.log`). Modules use `logging.getLogger("<package>.<module>")`,
  e.g. `logging.getLogger("training.trainer")`.
- Use `%`-style arguments: `logger.info("Fold %d log loss %.4f", i, score)`.
- No `print()` in library code (scripts/CLI helpers may print a one-line summary).

## Levels

- `INFO`: data sizes, chosen model/features, per-fold / per-epoch scores,
  where artefacts were saved.
- `WARNING`: recoverable surprises (e.g. a fold missing a class).
- `ERROR`: only in `main.py` when a run fails (with `exc_info=True`).

## What to log

- Every run: mode, model, feature groups (main.py), number of samples,
  headline log loss, artefact paths.
- Deep models: one line per epoch with train loss and val log loss
  (`modeling/torch_base.py`).

## What NOT to log

- Full arrays/frames or per-sample predictions — save them to `outputs/` instead.
