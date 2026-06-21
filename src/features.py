"""Window extraction and per-bar feature computation, shared by the dataset
builder and the live/replay UI.

A window is WINDOW consecutive 1-minute bars ending POST_MIN bars after
the alignment bar t0.

Per-bar features (all normalised against the BASELINE_MIN bars that precede
the window start, so nothing inside the window leaks into its own scaling):
  0. log return / baseline sigma
  1. z-score of log(1+volume)
  2. z-score of log(1+(high-low)/close)
  3. z-score of intrabar direction: (close-open)/close  (momentum within the bar)
  4. z-score of buy pressure: (close-low)/(high-low)    (where price settled in range)
"""
import numpy as np
import pandas as pd

import config as C


def featurize(df: pd.DataFrame, i0: int) -> np.ndarray | None:
    """df: bars with columns open/close/volume/high/low sorted by ts.
    i0: integer index of the alignment bar t0.
    Returns (WINDOW, N_FEATURES) array or None if not enough history."""
    lo = i0 - C.PRE_MIN
    hi = i0 + C.POST_MIN              # exclusive
    b0 = lo - C.BASELINE_MIN
    if b0 < 1 or hi > len(df):
        return None

    close = df["close"].values
    opn   = df["open"].values
    vol   = df["volume"].values
    high  = df["high"].values
    low   = df["low"].values
    rng   = (high - low) / np.maximum(close, 1e-9)

    r = np.zeros(len(close))
    r[1:] = np.diff(np.log(np.maximum(close, 1e-9)))
    lv = np.log1p(np.maximum(vol, 0))
    lr = np.log1p(np.maximum(rng, 0))

    # intrabar direction: how much did price move open→close within the bar?
    intra = (close - opn) / np.maximum(close, 1e-9)

    # buy pressure: where did close land within the bar's high-low range?
    rng_abs = high - low
    bp = (close - low) / np.maximum(rng_abs, 1e-9)

    sl_base = slice(b0, lo)
    sigma  = max(np.std(r[sl_base]), 1e-6)
    mu_v,  sd_v  = np.mean(lv[sl_base]),    max(np.std(lv[sl_base]),    1e-6)
    mu_g,  sd_g  = np.mean(lr[sl_base]),    max(np.std(lr[sl_base]),    1e-6)
    mu_in, sd_in = np.mean(intra[sl_base]), max(np.std(intra[sl_base]), 1e-6)
    mu_bp, sd_bp = np.mean(bp[sl_base]),    max(np.std(bp[sl_base]),    1e-6)

    w = slice(lo, hi)
    f = np.stack([
        r[w] / sigma,
        (lv[w] - mu_v)  / sd_v,
        (lr[w] - mu_g)  / sd_g,
        (intra[w] - mu_in) / sd_in,
        (bp[w] - mu_bp)    / sd_bp,
    ], axis=1)
    return np.clip(f, -C.FEATURE_CLIP, C.FEATURE_CLIP).astype(np.float32)


def featurize_at_ts(df: pd.DataFrame, t0, tolerance_min: int = 3) -> np.ndarray | None:
    """Locate t0 (UTC timestamp) in df and featurize. Allows the nearest bar
    within `tolerance_min` minutes (bars can be missing in thin sessions)."""
    t0_ts = pd.Timestamp(t0)
    if t0_ts.tzinfo is None:
        t0_ts = t0_ts.tz_localize("UTC")
    t0_ns = int(t0_ts.value)
    # .astype(np.int64) on the Series always yields nanoseconds regardless of storage precision
    ts_ns = pd.to_datetime(df["ts"], utc=True).astype(np.int64).values
    i0 = int(np.searchsorted(ts_ns, t0_ns))
    if i0 >= len(ts_ns):
        return None
    gap_min = abs(int(ts_ns[i0]) - t0_ns) / (60 * 1_000_000_000)
    if gap_min > tolerance_min:
        return None
    return featurize(df, i0)


def featurize_tail(df: pd.DataFrame, i0: int) -> np.ndarray:
    """6 summary statistics over the TAIL_MIN-bar post-event window.

    Captures the sustained price pressure that distinguishes event categories
    (e.g. FOMC drifts for ~90 min; earnings spike then revert quickly).
    Normalized against the same baseline sigma as featurize().
    Returns zeros when fewer than 30 post-event bars are available.

    Features:
      0. cum_ret_30   — 30-min cumulative log-return / baseline σ
      1. cum_ret_90   — 90-min cumulative log-return / baseline σ  (FOMC 'slow burn')
      2. mean_abs_90  — mean |return| / baseline σ over 90 min    (vol persistence)
      3. persistence  — late-window vol (bar 30-90) / early-window vol (bar 0-30)
                        >1 = vol growing; <1 = vol decaying (mean-reversion)
      4. max_excursion — peak |cumulative return| over 90 min / σ  (spike magnitude)
      5. ret_30_60    — cumulative return from bar 30 to bar 60 / σ (second-leg signal)
    """
    b0 = i0 - C.PRE_MIN - C.BASELINE_MIN
    lo = i0 - C.PRE_MIN
    avail = len(df) - i0
    zeros = np.zeros(C.TAIL_N_FEATURES, dtype=np.float32)
    if b0 < 1 or avail < 30:
        return zeros

    close = df["close"].values
    r = np.zeros(len(close))
    r[1:] = np.diff(np.log(np.maximum(close, 1e-9)))
    sigma = max(np.std(r[b0:lo]), 1e-6)

    tail_len = min(C.TAIL_MIN, avail)
    r_post  = r[i0 : i0 + tail_len]
    r_early = r[i0 : i0 + 30]
    r_late  = r[i0 + 30 : i0 + tail_len]

    cum_ret_30   = float(r_early.sum() / sigma)
    cum_ret_90   = float(r_post.sum() / sigma)
    mean_abs     = float(np.abs(r_post).mean() / sigma)
    early_vol    = np.abs(r_early).mean()
    late_vol     = np.abs(r_late).mean() if len(r_late) else early_vol
    persistence  = float(late_vol / max(early_vol, 1e-6))
    cumsum       = np.cumsum(r_post)
    max_exc      = float(np.max(np.abs(cumsum)) / sigma)
    r_mid        = r[i0 + 30 : i0 + 60] if avail >= 60 else r[i0 + 30:]
    ret_30_60    = float(r_mid.sum() / sigma) if len(r_mid) else 0.0

    return np.array([cum_ret_30, cum_ret_90, mean_abs, persistence,
                     max_exc, ret_30_60], dtype=np.float32)


def window_probabilities(model, df: pd.DataFrame) -> pd.DataFrame:
    """Slide over all bars of df, return probability for every bar where a full
    window+baseline exists.  The probability is timestamped at the *last* bar
    of the window (the decision time), so the series is causal: the value shown
    at time t only uses bars up to t."""
    rows, feats = [], []
    start = C.BASELINE_MIN + C.PRE_MIN + 1
    for i0 in range(start, len(df) - C.POST_MIN + 1):
        f = featurize(df, i0)
        if f is None:
            continue
        feats.append(f.reshape(-1))
        rows.append(df["ts"].iloc[i0 + C.POST_MIN - 1])
    if not feats:
        return pd.DataFrame(columns=["ts", "prob"])
    p = model.predict_proba(np.array(feats))
    return pd.DataFrame({"ts": rows, "prob": p})
