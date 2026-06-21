<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-12 | Updated: 2026-06-12 -->

# src

## Purpose
Contains all pipeline scripts (stages 1–5) and the pure-NumPy neural network library. Each script is a standalone stage that reads from `data/` and writes back to `data/` or `models/`. The `nn/` sub-package implements every neural network primitive from scratch using only NumPy — no PyTorch or TensorFlow.

## Key Files

| File | Description |
|------|-------------|
| `config.py` | Single source of truth for all paths, window dimensions, hyperparameters, and instrument lists |
| `features.py` | `featurize()`, `featurize_at_ts()`, `featurize_tail()`, `window_probabilities()` — the only place window logic lives |
| `fetch_data.py` | Stage 1: fetches Databento OHLCV-1m parquet files for events and quiet-day negatives |
| `reaction_time.py` | Stage 2: 3σ lag detection — finds the bar where each event's market reaction begins |
| `build_dataset.py` | Stage 3: assembles `data/dataset.npz` with event-level 70/15/15 train/val/test split |
| `train.py` | Stage 4: gradient check → TDNN+MLP training (Adam, cosine LR, early stopping) → LVQ fitting |
| `evaluate.py` | Stage 5: generates ROC curve and confusion matrix figures |
| `test_smoke.py` | Self-test requiring no data or API key — validates imports and core math |

## Subdirectories

| Directory | Purpose |
|-----------|---------|
| `nn/` | Pure-NumPy neural network modules: Layer, Network, TdnnMlp, LVQ (see `nn/AGENTS.md`) |

## For AI Agents

### Working In This Directory
- Always add `sys.path.insert(0, str(Path(__file__).resolve().parent))` before importing `config` — every script already does this.
- Never import `torch`, `tensorflow`, or `sklearn` in any `src/` module; this is a constraint from the course assignment.
- `config.py` is the only file that should contain magic numbers (window sizes, learning rates, budget limits, etc.).
- When modifying feature extraction, change `features.py` only — do NOT duplicate logic in `build_dataset.py` or `app/app.py`.

### Testing Requirements
- Run `test_smoke.py` after any change to `nn/`, `features.py`, or `config.py`.
- `train.py` asserts gradient check `< 1e-6`; if this fails, the backprop implementation is broken.

### Common Patterns
- `config` imported as `C`: `import config as C` then `C.PRE_MIN`, `C.DATA_DIR`, etc.
- Paths via `pathlib.Path`; `C.DATA_DIR`, `C.MODEL_DIR`, `C.FIG_DIR` are the canonical output roots.
- All feature arrays are `float32`; labels are `int` (0/1); category labels are `int` (0–3).
- `int64` nanosecond arithmetic for all timestamp comparisons (avoid `datetime64[us]` casting).

## Dependencies

### Internal
- `config.py` — imported by every other module in this directory
- `features.py` — imported by `build_dataset.py`, `train.py`, and `app/app.py`
- `nn/` — imported by `train.py`, `evaluate.py`, and `app/app.py`

### External
- `numpy`, `pandas`, `pyarrow` — core data manipulation
- `databento` — market data fetching (fetch_data.py only)
- `matplotlib` — figure generation (train.py, evaluate.py)

<!-- MANUAL: Any manually added notes below this line are preserved on regeneration -->
