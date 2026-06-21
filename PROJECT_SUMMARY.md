# Event Fingerprinting in Financial Markets — Project Summary

**Student**: Jung Seunghyun (정승현) · 2023199110 · UIC Yonsei  
**Course**: Introduction to Neural Networks, 2026-1  
**Date completed**: 2026-06-12

---

## Understanding this project — from simple to deep

### Level 1 — ELI5 (explain like I'm 5)

Imagine the stock market is like a busy playground. Most of the time kids just wander around randomly — that's called a **random walk**. But sometimes something big happens — a teacher announces something important, or there's a fight — and everyone reacts all at once in the same direction. That's an **event**.

This project teaches a computer to watch the playground and raise its hand when it thinks something important just happened, and then guess *what kind* of thing happened (was it a rule announcement? a fight? someone's birthday?).

---

### Level 2 — High school analogy

Stock prices move up and down every minute. Usually those moves are just random noise — small fluctuations with no pattern. But when a big real-world event occurs (the US Federal Reserve raises interest rates, a company reports earnings, a war breaks out), prices move **suddenly, in a clear direction, with high volume**, and that pattern lasts for 30–90 minutes.

This project:
1. **Collects** 1-minute price data around ~100 known events and ~2,400 "boring" days
2. **Trains a neural network** to recognize the event pattern from the data
3. **Classifies** the event type: monetary policy, geopolitical, macro data, or earnings

The result is a real-time dashboard that shows "is something happening right now?" for any US stock or futures contract.

---

### Level 3 — College level (what was actually built)

#### The core question
Given 40 consecutive 1-minute candles (bars) of price data, is this window event-driven or a random walk? If event-driven, which of four categories does it belong to?

#### Data
- **Source**: Databento institutional feed (1-minute OHLCV)
- **Positives**: ~100 hand-labeled events from 2011–2026 on ES/NQ futures and 12 US equities
- **Negatives**: Quiet trading days (|daily return| < 0.5%), 15 windows sampled per symbol-day
- **Window**: 40 bars = 30 bars before the event reaction onset (t0) + 10 bars after
- **Baseline**: 60 bars before the window, used only for normalization

#### Features (5 per bar → 200-dimensional input)
Each bar is described by 5 numbers, all normalized against the 60-bar pre-window baseline:

| Feature | What it captures |
|---------|-----------------|
| log-return / baseline σ | Signed return size relative to "normal" volatility |
| log-volume z-score | Volume surge — events always trade heavily |
| log-range z-score | High–low spread amplifies at event onset |
| (close−open)/close z-score | Intrabar momentum direction |
| (close−low)/(high−low) z-score | Buy pressure — where price settled in the bar's range |

#### Two models working together (the "committee")

**Model 1 — TDNN+MLP (binary detector)**

A Time-Delay Neural Network treats the 40-bar window as a fixed-length time series:
```
Input: 200  (40 bars × 5 features)
  ↓ Xavier init + input standardiser
Layer 1: 96 units, tanh activation
  ↓
Layer 2: 48 units, tanh activation
  ↓
Layer 3: 24 units, tanh activation   ← "event fingerprint"
  ↓
Output:   1 unit, sigmoid → P(event ∈ [0, 1])
```
Trained with Adam optimizer, cosine learning rate annealing, L2 weight decay, and weighted binary cross-entropy to handle the ~15:1 class imbalance.

**Model 2 — LVQ (event-type classifier)**

Only activates when P(event) ≥ 0.5. The LVQ (Learning Vector Quantization) classifier uses 4 classes × 6 prototypes = 24 prototypes. Its 206-dimensional input combines:
- 200-dim raw window features (same as TDNN input)
- 6-dim post-event tail summary (30/90-min cumulative returns, volatility persistence, max excursion, second-leg signal)

Training: LVQ1 for 120 epochs → LVQ2.1 fine-tuning for 60 epochs.

#### Results

| Metric | Value | What it means |
|--------|-------|---------------|
| Test AUC | **0.9355** | In 93.5% of random (event, non-event) pairs, the model ranks the event higher |
| Val AUC | 0.9801 (epoch 2) | Best checkpoint found very early |
| Precision | **53.8%** | ~Half of flagged windows are false positives — noisy |
| Recall | **83.2%** | Catches 83% of real events |
| TP / FP / FN / TN | 268 / 230 / 54 / 3790 | Out of 4,342 test windows |
| LVQ accuracy | **59.9%** | vs. 25% random baseline — substantial lift |
| Gradient check error | **1.32×10⁻⁷** | Confirms backprop is mathematically correct |

**LVQ per-category accuracy:**

| Category | Accuracy | Why |
|----------|----------|-----|
| Earnings | **83.9%** | Distinctive spike-then-revert pattern |
| Macro | **64.3%** | Brief sharp volatility, high volume |
| Geopolitical | 55.4% | More variable signatures |
| Monetary | 43.9% | Slow 90-min drift, confused with geopolitical |

---

### Level 4 — Technical deep dive

#### Why TDNN?
A Time-Delay Neural Network (Waibel et al., 1989) is mathematically equivalent to applying a fully-connected layer across a tapped delay line of the signal. For a fixed-length window of 40 bars, flattening to 200 dimensions and feeding into a standard MLP achieves exactly this — the "time delay" structure is captured by the position encoding implicit in the feature ordering. This is the formulation described in Hagan et al. (2014, Chapter 14).

#### Gradient verification
Before training, the backpropagation implementation is verified with central finite differences:
```
numerical_grad[i] = (loss(param[i] + ε) − loss(param[i] − ε)) / (2ε)
```
12 parameters are randomly sampled per layer. Maximum relative error = **1.32×10⁻⁷**, well below the 10⁻⁶ threshold. This confirms the chain-rule implementation in `src/nn/core.py` is correct.

#### Why Adam + cosine annealing?
The dataset is severely imbalanced (~93% negatives after weighting). Adaptive per-parameter learning rates (Adam) help the optimizer navigate the resulting loss landscape. Cosine annealing slowly reduces the learning rate from 3×10⁻⁴ to 10⁻⁵, allowing fine-grained convergence without a fixed decay schedule.

#### Why raw features beat encoded features for LVQ?
The 24-dim TDNN fingerprint + 6-dim tail → 30-dim LVQ input achieves only 53.4% vs 59.9% for the 206-dim raw input. The bottleneck at 24 units is optimized for the binary detection task (event vs. non-event), not for preserving category-discriminative information. The monetary/geopolitical confusion in particular involves subtle tail-dynamics differences that survive in 206 dimensions but collapse in 24.

#### The noise problem
Precision = 53.8% means 230 false positives vs 268 true positives at threshold 0.5. The underlying cause: quiet days sometimes contain flash crashes, sector ETF rebalancing, or thin-liquidity spikes that look identical to event windows in the 5-feature space. These are "event-like noise." Two potential fixes:
1. **Raise threshold** to ~0.7 → precision ~70%, recall ~65%
2. **Multi-instrument gate** — a real macro event moves ES, NQ, and multiple equities simultaneously; instrument-specific noise does not

#### Event fingerprint visualization
The 24-dim hidden layer (`model.encode(X)`) can be visualized via PCA or t-SNE. Earnings events cluster tightly (distinctive spike-revert signature). Monetary and geopolitical events overlap significantly, explaining the LVQ confusion between these two categories. See `figures/fingerprints.png` for the mean |return|/σ trajectory per category.

---

## Pipeline at a glance

| Step | Script | Input | Output |
|------|--------|-------|--------|
| 1. Data fetch | `src/fetch_data.py` | `events.csv`, Databento API | `data/raw/*.parquet` |
| 2. Reaction detection | `src/reaction_time.py` | `data/raw/*.parquet` | `data/reaction_times.csv` |
| 3. Dataset build | `src/build_dataset.py` | parquets + reaction times | `data/dataset.npz`, `dataset_meta.json` |
| 4. Training | `src/train.py` | `dataset.npz` | `models/tdnn_mlp.npz`, `models/lvq.npz`, `data/results.json` |
| 5. Evaluation | `src/evaluate.py` | models + dataset | `figures/` (ROC, confusion, fingerprints, replay) |
| 6. UI | `app/app.py` | models, yfinance / parquets | Streamlit dashboard |

```powershell
# Run everything
powershell -ExecutionPolicy Bypass -File run_pipeline.ps1

# Or stage by stage
.venv\Scripts\python src\fetch_data.py --dry-run   # cost check first!
.venv\Scripts\python src\fetch_data.py
.venv\Scripts\python src\reaction_time.py
.venv\Scripts\python src\build_dataset.py
.venv\Scripts\python src\train.py
.venv\Scripts\python src\evaluate.py

# Live demo
.venv\Scripts\python -m streamlit run app\app.py
```

---

## Deliverables

| File | Description |
|------|-------------|
| `report/Final_Report.docx` | ≥2,000-word English report, 6 references |
| `slides/Final_Slides.pptx` | 4-slide English presentation |
| `figures/roc_test.png` | ROC curve (AUC=0.9355) |
| `figures/lvq_confusion.png` | 4×4 confusion matrix |
| `figures/fingerprints.png` | Mean price-movement fingerprint per category |
| `figures/learning_curve.png` | Train loss + val AUC vs epoch |
| `figures/replay_example.png` | P(event) probability trace over a test event day |
| `models/tdnn_mlp.npz` | Trained TDNN+MLP weights + input scaler |
| `models/lvq.npz` | Trained LVQ prototypes + normalisation stats |
| `app/app.py` | Streamlit UI: Live mode (yfinance) + Replay mode |

---

## Key references

1. Fama, E. F. (1970). Efficient capital markets. *Journal of Finance*, 25(2), 383–417.
2. Waibel, A. et al. (1989). Phoneme recognition using time-delay neural networks. *IEEE Trans. ASSP*, 37(3), 328–339.
3. Hagan, M. T. et al. (2014). *Neural Network Design* (2nd ed.).
4. Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR 2015*.
5. Kohonen, T. (1990). The self-organizing map. *Proceedings of the IEEE*, 78(9), 1464–1480.
6. Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. *AISTATS*, 249–256.
