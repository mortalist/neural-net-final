<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-12 | Updated: 2026-06-12 -->

# app

## Purpose
Streamlit monitoring dashboard for the event-fingerprinting model. Provides two runtime modes: **Live** (polls yfinance 1-minute bars for any US ticker at a configurable refresh interval) and **Replay** (bar-by-bar playback of a cached historical event day from `data/raw/`). Both modes display a price chart, a rolling P(event) probability trace, a gauge widget, and an LVQ-derived event category badge when probability exceeds 0.5.

## Key Files

| File | Description |
|------|-------------|
| `app.py` | Single-file Streamlit app; loads models, drives both Live and Replay panels |

## For AI Agents

### Working In This Directory
- Run with: `.venv\Scripts\python -m streamlit run app\app.py` from the project root.
- `app.py` inserts `ROOT/src` onto `sys.path` at startup so it can import `config`, `features`, and `nn.*` directly — do not move the app or change that path hack without updating the `sys.path.insert` line.
- Models must exist at `models/tdnn_mlp.npz` and `models/lvq.npz`; the app halts with `st.error` if either is missing.
- The `@st.cache_resource` decorator on `load_models()` means model weights are loaded once per Streamlit session — restart the server after retraining.

### Testing Requirements
- Visual verification required: start the server and confirm both Live and Replay panels render without error.
- Replay mode can be tested without market hours or API keys using any event in `data/events.csv` that has a corresponding parquet file in `data/raw/`.
- Live mode requires an internet connection and market-hours data from yfinance.

### Common Patterns
- `window_probabilities(model, df)` is called on every data refresh — it returns a DataFrame of `{ts, prob}` for each bar where a full window and baseline exist.
- `latest_window_category(df)` concatenates the 200-dim window features with the 6-dim tail features before calling `lvq.predict()` — the LVQ was trained on this combined 206-dim input.
- `@st.fragment(run_every=...)` drives the auto-refresh loop for both Live and Replay panels.
- Category colors are hardcoded in `CAT_COLORS`: monetary=blue, geopolitical=red, macro=green, earnings=purple.

## Dependencies

### Internal
- `src/config.py` — paths and window constants (`PRE_MIN`, `POST_MIN`, `BASELINE_MIN`, etc.)
- `src/features.py` — `featurize()`, `featurize_tail()`, `window_probabilities()`
- `src/nn/tdnn_mlp.py` — `TdnnMlp.load()` and `predict_proba()`
- `src/nn/lvq.py` — `LVQ.load()` and `predict()`
- `models/tdnn_mlp.npz`, `models/lvq.npz` — trained weights

### External
- `streamlit` — UI framework
- `plotly` — interactive charts (Scatter, Indicator gauge, subplots)
- `yfinance` — live 1-minute bar data (Live mode only)
- `numpy`, `pandas` — data wrangling

<!-- MANUAL: Any manually added notes below this line are preserved on regeneration -->
