"""Measure how long the market takes to react to each event.

For every event we compute sigma of 1-minute log returns over the 30 bars
preceding the event timestamp, then scan forward for the first bar whose
absolute return exceeds REACTION_K * sigma.  The lag (minutes) and the chosen
alignment time t0 are written to data/reaction_times.csv and a histogram to
figures/reaction_lag_hist.png.

t0 convention: the first *reacting* bar.  If nothing crosses the threshold
within `search_minutes`, t0 falls back to the event time (scheduled events)
or to the bar with the largest |return| in the search window (unscheduled).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C


def load_bars(event_id: str, symbol: str) -> pd.DataFrame | None:
    f = C.RAW_DIR / f"event_{event_id}_{symbol.replace('.', '_')}.parquet"
    if not f.exists():
        return None
    df = pd.read_parquet(f).sort_values("ts").reset_index(drop=True)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df


def detect_reaction(df: pd.DataFrame, t_event: pd.Timestamp, search_min: int,
                    scheduled: bool):
    """Return (t0, lag_minutes or nan, sigma)."""
    # work in int64 nanoseconds to avoid tz-naive/tz-aware mismatch
    ts_ns = df["ts"].values.astype("int64")   # UTC nanoseconds since epoch
    t_ev_ns = int(t_event.value)              # same units (t_event is UTC-aware)
    close = df["close"].values
    r = np.zeros(len(close))
    r[1:] = np.diff(np.log(close + 1e-12))

    i_ev = int(np.searchsorted(ts_ns, t_ev_ns))
    base = r[max(1, i_ev - C.BASELINE_MIN):i_ev]
    if len(base) < 10:
        return None, np.nan, np.nan
    sigma = float(np.std(base))
    if sigma <= 0:
        sigma = 1e-6

    t_stop_ns = int((t_event + pd.Timedelta(minutes=search_min)).value)
    j_stop = int(np.searchsorted(ts_ns, t_stop_ns, side="right"))
    cand = range(i_ev, min(j_stop, len(r)))
    for j in cand:
        if abs(r[j]) > C.REACTION_K * sigma:
            ts_j = pd.Timestamp(ts_ns[j], unit="ns", tz="UTC")
            lag = (ts_j - t_event).total_seconds() / 60.0
            return ts_j, lag, sigma
    # fallback
    if scheduled or j_stop <= i_ev:
        return t_event, np.nan, sigma
    j_best = i_ev + int(np.argmax(np.abs(r[i_ev:j_stop])))
    return pd.Timestamp(ts_ns[j_best], unit="ns", tz="UTC"), np.nan, sigma


def main():
    events = pd.read_csv(C.EVENTS_CSV)
    rows = []
    for _, ev in events.iterrows():
        df = load_bars(ev["event_id"], ev["symbol"])
        if df is None:
            print(f"missing bars for {ev['event_id']}, skipped")
            continue
        t_event = pd.Timestamp(ev["datetime_et"]).tz_localize(C.ET).tz_convert("UTC")
        t0, lag, sigma = detect_reaction(df, t_event, int(ev["search_minutes"]),
                                         bool(ev["scheduled"]))
        if t0 is None:
            print(f"no baseline for {ev['event_id']}, skipped")
            continue
        rows.append({
            "event_id": ev["event_id"],
            "category": ev["category"],
            "symbol": ev["symbol"],
            "scheduled": ev["scheduled"],
            "t_event_utc": t_event.isoformat(),
            "t0_utc": pd.Timestamp(t0).isoformat(),
            "lag_min": lag,
            "sigma_baseline": sigma,
        })
        lag_s = f"{lag:.0f} min" if np.isfinite(lag) else "n/a"
        print(f"{ev['event_id']:>22}: lag = {lag_s}")

    out = pd.DataFrame(rows)
    out.to_csv(C.REACTION_CSV, index=False)

    lags = out["lag_min"].dropna()
    if len(lags):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        C.FIG_DIR.mkdir(exist_ok=True)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        bins = np.arange(-0.5, max(16, lags.max() + 1.5))
        for sched, color, label in [(1, "#2b6cb0", "scheduled"), (0, "#c05621", "unscheduled")]:
            sub = out[(out["scheduled"] == sched)]["lag_min"].dropna()
            ax.hist(sub, bins=bins, alpha=0.65, color=color, label=label)
        ax.set_xlabel("reaction lag (minutes after event)")
        ax.set_ylabel("events")
        ax.set_title(f"Market reaction lag, |r| > {C.REACTION_K}σ of prior 30 min")
        ax.legend()
        fig.tight_layout()
        fig.savefig(C.FIG_DIR / "reaction_lag_hist.png", dpi=150)
        print(f"median lag: scheduled {out[out.scheduled==1].lag_min.median():.1f} min, "
              f"unscheduled {out[out.scheduled==0].lag_min.median():.1f} min")


if __name__ == "__main__":
    main()
