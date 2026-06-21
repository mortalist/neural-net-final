<!-- Generated: 2026-06-12 | Updated: 2026-06-12 -->

# neural-net-final

## Purpose
A six-stage machine learning pipeline that detects market-moving external events from 1-minute OHLCV bars using a pure-NumPy TDNN+MLP binary classifier and an LVQ event-type categorizer. The system can identify whether price movement is externally driven (monetary policy, geopolitics, macro releases, earnings) versus random walk, in both live and historical replay modes.

## Key Files

| File | Description |
|------|-------------|
| `CLAUDE.md` | Project instructions and architecture overview for Claude Code |
| `requirements.txt` | Python dependencies (numpy, pandas, databento, streamlit, plotly, etc.) |
| `run_pipeline.ps1` | PowerShell script that runs all six pipeline stages end-to-end |
| `pipeline.log` | Execution log from the last pipeline run |
| `secret.py` | API key storage — not tracked in version control |

## Subdirectories

| Directory | Purpose |
|-----------|---------|
| `src/` | Pipeline scripts and pure-NumPy neural network modules (see `src/AGENTS.md`) |
| `app/` | Streamlit monitoring UI with Live and Replay modes (see `app/AGENTS.md`) |
| `data/` | All pipeline inputs and outputs: events CSV, parquet market data, dataset NPZ (see `data/AGENTS.md`) |
| `models/` | Trained model weights serialized as `.npz` files (see `models/AGENTS.md`) |
| `figures/` | Generated evaluation plots: ROC curve, confusion matrices, learning curve (see `figures/AGENTS.md`) |
| `report/` | Final project report (docx) (see `report/AGENTS.md`) |
| `slides/` | Final project presentation (pptx) (see `slides/AGENTS.md`) |

## For AI Agents

### Working In This Directory
- All Python must run through the venv: `.venv\Scripts\python`, never the global interpreter.
- Run `--dry-run` before any `fetch_data.py` call — Databento charges per query; hard budget is $70.
- `secret.py` holds the Databento API key; do not commit or read it aloud.
- Pipeline stages must run in order: fetch → reaction_time → build_dataset → train → evaluate.

### Testing Requirements
- Self-test (no data/key needed): `.venv\Scripts\python src\test_smoke.py`
- Gradient check runs automatically at the start of `train.py`; it asserts `< 1e-6` relative error.

### Common Patterns
- All modules import `config` as `C` for paths and hyperparameters; `src/config.py` must be on `sys.path`.
- All datetime arithmetic uses `int64` nanoseconds to avoid `datetime64[us]` precision-stripping.
- Feature extraction lives exclusively in `src/features.py` — both the offline builder and the live UI call the same functions.

## Dependencies

### External
- `numpy` — all neural network computation
- `pandas` / `pyarrow` — bar data loading and parquet I/O
- `databento` — market data API (requires `DATABENTO_API_KEY` env var)
- `yfinance` — live 1-minute bar polling in the Streamlit UI
- `streamlit` / `plotly` — monitoring dashboard
- `matplotlib` — offline figure generation

<!-- MANUAL: Any manually added notes below this line are preserved on regeneration -->
