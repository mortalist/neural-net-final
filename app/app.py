"""Event-fingerprinting monitor.

Two modes:
  Live   — polls 1-minute bars for a US ticker via yfinance and shows the
           price together with the model's probability that an external
           event is currently driving the price.
  Replay — replays a cached historical event day bar-by-bar, as if live,
           for demos outside market hours.

Run:  streamlit run app/app.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import config as C                                   # noqa: E402
from features import featurize, featurize_tail, window_probabilities  # noqa: E402
from nn.tdnn_mlp import TdnnMlp                      # noqa: E402
from nn.lvq import LVQ                               # noqa: E402

st.set_page_config(page_title="Event Fingerprinting Monitor", layout="wide")

CAT_COLORS = {"monetary": "#2b6cb0", "geopolitical": "#c53030",
              "macro": "#2f855a", "earnings": "#805ad5"}


@st.cache_resource
def load_models():
    mlp_path = C.MODEL_DIR / "tdnn_mlp.npz"
    lvq_path = C.MODEL_DIR / "lvq.npz"
    if not mlp_path.exists() or not lvq_path.exists():
        return None, None
    return TdnnMlp.load(mlp_path), LVQ.load(lvq_path)


model, lvq = load_models()
if model is None:
    st.error("Trained models not found in models/. Run `python src/train.py` first.")
    st.stop()


def latest_window_category(df: pd.DataFrame):
    """LVQ category of the most recent full window, or None.
    Tail features are zeros when < 30 post-event bars exist (live / early replay),
    which degrades category accuracy but keeps the UI working."""
    i0 = len(df) - C.POST_MIN
    f = featurize(df, i0)
    if f is None:
        return None
    tail = featurize_tail(df, i0)          # zeros if not enough future bars
    x = np.hstack([f.reshape(-1), tail]).reshape(1, -1)
    return C.CATEGORIES[int(lvq.predict(x)[0])]


def chart(df: pd.DataFrame, probs: pd.DataFrame, title: str, event_ts=None):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32],
                        vertical_spacing=0.06,
                        subplot_titles=(title, "P(external event is moving the price)"))
    fig.add_trace(go.Scatter(x=df["ts"], y=df["close"], mode="lines",
                             line=dict(color="#2b6cb0", width=1.4),
                             name="price"), row=1, col=1)
    if len(probs):
        fig.add_trace(go.Scatter(x=probs["ts"], y=probs["prob"], mode="lines",
                                 fill="tozeroy", line=dict(color="#c05621", width=1),
                                 name="P(event)"), row=2, col=1)
    fig.add_hline(y=0.5, line_dash="dot", line_color="gray", row=2, col=1)
    if event_ts is not None:
        for r in (1, 2):
            fig.add_vline(x=event_ts, line_dash="dash", line_color="red", row=r, col=1)
    fig.update_yaxes(range=[0, 1], row=2, col=1)
    fig.update_layout(height=520, margin=dict(t=60, b=20, l=10, r=10),
                      showlegend=False)
    return fig


def gauge(p: float):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=100 * p,
        number={"suffix": "%"},
        title={"text": "External pressure"},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": "#c05621" if p >= 0.5 else "#2b6cb0"},
               "steps": [{"range": [0, 50], "color": "#ebf8ff"},
                         {"range": [50, 100], "color": "#fff5f5"}]}))
    fig.update_layout(height=260, margin=dict(t=60, b=10, l=30, r=30))
    return fig


def render(df: pd.DataFrame, title: str, event_ts=None):
    probs = window_probabilities(model, df)
    p_now = float(probs["prob"].iloc[-1]) if len(probs) else 0.0
    col1, col2 = st.columns([2.6, 1])
    with col1:
        st.plotly_chart(chart(df, probs, title, event_ts), width="stretch")
    with col2:
        st.plotly_chart(gauge(p_now), width="stretch")
        if p_now >= 0.5:
            cat = latest_window_category(df)
            if cat:
                st.markdown(
                    f"<div style='background:{CAT_COLORS[cat]};color:white;"
                    f"padding:10px;border-radius:8px;text-align:center;"
                    f"font-size:1.1em'>likely event type: <b>{cat.upper()}</b></div>",
                    unsafe_allow_html=True)
        else:
            st.markdown("<div style='color:gray;text-align:center'>no event "
                        "signature detected</div>", unsafe_allow_html=True)
        last = df.iloc[-1]
        st.metric("last price", f"{last['close']:.2f}",
                  f"{(last['close'] / df['close'].iloc[0] - 1) * 100:+.2f}% today")


# ---------------------------------------------------------------- sidebar --
mode = st.sidebar.radio("Mode", ["Live (yfinance)", "Replay historical event"])
st.sidebar.caption(f"window: −{C.PRE_MIN}/+{C.POST_MIN} min · TDNN+MLP+LVQ (NumPy)")

# ------------------------------------------------------------------- live --
if mode.startswith("Live"):
    ticker = st.sidebar.text_input("US ticker", "SPY").strip().upper()
    refresh = st.sidebar.slider("refresh (s)", 15, 120, 60)

    @st.fragment(run_every=refresh)
    def live_panel():
        import yfinance as yf
        hist = yf.Ticker(ticker).history(period="2d", interval="1m",
                                         prepost=True, auto_adjust=False)
        if hist.empty:
            st.warning(f"no intraday data for {ticker}")
            return
        df = pd.DataFrame({
            "ts": hist.index.tz_convert("UTC"),
            "open": hist["Open"].values, "high": hist["High"].values,
            "low": hist["Low"].values, "close": hist["Close"].values,
            "volume": hist["Volume"].values,
        }).dropna().reset_index(drop=True)
        # keep last session plus enough history for baselines
        df = df.tail(C.BASELINE_MIN + 60 * 9).reset_index(drop=True)
        ts_et = df["ts"].iloc[-1].tz_convert(C.ET)
        render(df, f"{ticker} — 1-minute bars (last update {ts_et:%H:%M ET})")

    live_panel()

# ----------------------------------------------------------------- replay --
else:
    events = pd.read_csv(C.EVENTS_CSV)
    avail = []
    for _, ev in events.iterrows():
        f = C.RAW_DIR / f"event_{ev['event_id']}_{ev['symbol'].replace('.', '_')}.parquet"
        if f.exists():
            avail.append((ev["event_id"], f"{ev['event_id']} — {ev['description']}"))
    if not avail:
        st.error("No cached event data in data/raw/. Run src/fetch_data.py first.")
        st.stop()

    label_by_id = dict(avail)
    eid = st.sidebar.selectbox("event", [a[0] for a in avail],
                               format_func=lambda e: label_by_id[e])
    speed = st.sidebar.slider("minutes per second", 1, 30, 10)
    ev = events.set_index("event_id").loc[eid]

    @st.cache_data
    def load_event(eid, symbol):
        f = C.RAW_DIR / f"event_{eid}_{symbol.replace('.', '_')}.parquet"
        df = pd.read_parquet(f).sort_values("ts").reset_index(drop=True)
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        return df

    df_full = load_event(eid, ev["symbol"])
    t_ev = pd.Timestamp(ev["datetime_et"]).tz_localize(C.ET).tz_convert("UTC")
    i_event = int(np.searchsorted(df_full["ts"].values, np.datetime64(t_ev)))
    start_i = max(C.BASELINE_MIN + C.WINDOW + 5, i_event - 90)

    key = f"replay_{eid}"
    if key not in st.session_state:
        st.session_state[key] = start_i
    cc1, cc2, cc3 = st.sidebar.columns(3)
    if cc1.button("⏮ reset"):
        st.session_state[key] = start_i
    playing = cc2.toggle("▶ play", value=True)
    if cc3.button("⏭ to event"):
        st.session_state[key] = max(start_i, i_event - 15)

    @st.fragment(run_every=1.0 if playing else None)
    def replay_panel():
        i = st.session_state[key]
        if playing:
            st.session_state[key] = min(i + speed, len(df_full))
        dfv = df_full.iloc[:max(i, start_i)]
        ts_et = dfv["ts"].iloc[-1].tz_convert(C.ET)
        render(dfv, f"{ev['symbol']} — {ev['description']} "
                    f"(replay clock {ts_et:%Y-%m-%d %H:%M ET})",
               event_ts=t_ev if dfv["ts"].iloc[-1] >= t_ev else None)

    replay_panel()
