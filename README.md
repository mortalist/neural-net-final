# Event Fingerprinting in Financial Markets

Final project for *Introduction to Neural Networks* (UIC Yonsei, 2026-1).
Detects, from the shape of the last 15 minutes of 1-minute bars alone, whether
an external event is currently moving the market (probability output) and what
kind of event it is (monetary / geopolitical / macro / earnings) — using only
classical architectures from Hagan et al., *Neural Network Design*: a TDNN
delay-line encoder, an MLP detector trained by backprop + momentum, and an LVQ
typer. Everything, including backpropagation, is implemented from scratch in
NumPy and verified by numerical gradient check.

## Pipeline

```
events.csv (45 curated events, minute-verified)        quiet days (yfinance screen)
        │                                                       │
        └────────────► src/fetch_data.py  (Databento ohlcv-1m, cost-guarded) ◄┘
                              │  data/raw/*.parquet
                       src/reaction_time.py   → reaction lags (3σ rule)
                              │
                       src/build_dataset.py  → -10..+5 min windows, 3 feat/bar
                              │  data/dataset.npz (split by event 70/15/15)
                       src/train.py          → gradient check, TDNN+MLP, LVQ
                              │  models/*.npz, data/results.json
                       src/evaluate.py       → figures/
                              │
        ┌─────────────────────┼──────────────────────┐
   app/app.py        report/build_report.py   slides/build_slides.py
 (Streamlit live      (Final_Report.docx,      (Final_Slides.pptx,
  + replay demo)       ≥2000 words)             4 slides)
```

## Setup & run

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
$env:DATABENTO_API_KEY = "db-..."        # databento.com, $125 free credits

.venv\Scripts\python src\test_smoke.py   # NN self-test, no data needed
.venv\Scripts\python src\fetch_data.py --dry-run   # show cost first
.venv\Scripts\python src\fetch_data.py
.venv\Scripts\python src\reaction_time.py
.venv\Scripts\python src\build_dataset.py
.venv\Scripts\python src\train.py
.venv\Scripts\python src\evaluate.py
.venv\Scripts\streamlit run app\app.py
.venv\Scripts\python report\build_report.py
.venv\Scripts\python slides\build_slides.py
```
