"""Fetch 1-minute OHLCV bars from Databento for every event window and for a
pool of quiet (no-event) days used as random-walk negatives.

Every request is preceded by a metadata.get_cost call; the script aborts once
cumulative spend would exceed config.BUDGET_USD.  All downloads are cached as
parquet under data/raw/, so re-runs are free.

Usage:
    python src/fetch_data.py            # fetch everything missing
    python src/fetch_data.py --dry-run  # only print what would be fetched + cost
"""
import argparse
import json
import os
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

MANIFEST = C.DATA_DIR / "fetch_manifest.json"


def _client():
    import databento as db
    key = os.environ.get("DATABENTO_API_KEY")
    if not key:
        sys.exit("DATABENTO_API_KEY is not set.")
    return db.Historical(key)


def _load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    return {"spent_usd": 0.0, "items": {}}


def _save_manifest(m: dict) -> None:
    MANIFEST.write_text(json.dumps(m, indent=2))


def _utc(ts_et: pd.Timestamp) -> pd.Timestamp:
    return ts_et.tz_convert("UTC") if ts_et.tzinfo else ts_et.tz_localize(C.ET).tz_convert("UTC")


def _fetch_range(client, manifest, dataset, symbol, stype_in, start_utc, end_utc,
                 cache: Path, dry: bool) -> bool:
    """Fetch one ohlcv-1m range into `cache`. Returns True if data exists/was fetched."""
    if cache.exists():
        return True
    kw = dict(dataset=dataset, symbols=[symbol], schema="ohlcv-1m",
              start=start_utc.isoformat(), end=end_utc.isoformat(), stype_in=stype_in)
    try:
        cost = float(client.metadata.get_cost(**kw))
    except Exception as e:
        print(f"  !! get_cost failed for {cache.name}: {e}")
        return False
    if manifest["spent_usd"] + cost > C.BUDGET_USD:
        sys.exit(f"Budget guard: spent ${manifest['spent_usd']:.2f}, next request "
                 f"${cost:.4f} would exceed ${C.BUDGET_USD}.")
    print(f"  {cache.name}: ${cost:.4f}")
    if dry:
        return False
    try:
        data = client.timeseries.get_range(**kw)
        df = data.to_df()
    except Exception as e:
        print(f"  !! get_range failed for {cache.name}: {e}")
        return False
    if df.empty:
        print(f"  !! empty result for {cache.name}")
        return False
    df = df.reset_index()
    ts_col = "ts_event" if "ts_event" in df.columns else df.columns[0]
    out = pd.DataFrame({
        "ts": pd.to_datetime(df[ts_col], utc=True),
        "open": df["open"].astype(float),
        "high": df["high"].astype(float),
        "low": df["low"].astype(float),
        "close": df["close"].astype(float),
        "volume": df["volume"].astype(float),
    })
    # raw databento prices are fixed-point 1e-9 if to_df didn't convert
    if out["close"].median() > 1e6:
        for c in ("open", "high", "low", "close"):
            out[c] = out[c] / 1e9
    out.to_parquet(cache, index=False)
    manifest["spent_usd"] += cost
    manifest["items"][cache.name] = cost
    _save_manifest(manifest)
    return True


def fetch_events(client, manifest, dry: bool) -> None:
    events = pd.read_csv(C.EVENTS_CSV)
    print(f"== events: {len(events)} rows ==")
    for _, ev in events.iterrows():
        t_ev = _utc(pd.Timestamp(ev["datetime_et"]))
        start = t_ev - timedelta(hours=26)   # includes prior session for baselines
        end = t_ev + timedelta(hours=8)
        targets = [(ev["dataset"], ev["symbol"], ev["stype_in"])]
        # cross-market events: grab the other index future too (post-2010, both exist)
        if ev["dataset"] == "GLBX.MDP3":
            other = "NQ.v.0" if ev["symbol"] == "ES.v.0" else "ES.v.0"
            targets.append(("GLBX.MDP3", other, "continuous"))
        for dataset, symbol, stype in targets:
            cache = C.RAW_DIR / f"event_{ev['event_id']}_{symbol.replace('.', '_')}.parquet"
            _fetch_range(client, manifest, dataset, symbol, stype, start, end, cache, dry)


def pick_quiet_days() -> pd.DataFrame:
    """Screen quiet days with free yfinance daily data; cache the listing."""
    if C.QUIET_DAYS_CSV.exists():
        return pd.read_csv(C.QUIET_DAYS_CSV)
    import yfinance as yf
    events = pd.read_csv(C.EVENTS_CSV)
    event_days = set(pd.to_datetime(events["datetime_et"]).dt.date.astype(str))
    import numpy as np
    rs = np.random.RandomState(C.SEED)

    rows = []

    def screen(proxy: str, start: str, n_days: int, out_symbol: str, dataset: str):
        h = yf.Ticker(proxy).history(start=start, end="2026-06-01", interval="1d",
                                     auto_adjust=True)
        ret = h["Close"].pct_change()
        ok = h.index[(ret.abs() < C.QUIET_ABS_RET) & (ret.notna())]
        days = [d.strftime("%Y-%m-%d") for d in ok
                if d.strftime("%Y-%m-%d") not in event_days
                and d.weekday() < 5]
        days = list(rs.choice(days, size=min(n_days, len(days)), replace=False))
        for d in sorted(days):
            rows.append({"date": d, "symbol": out_symbol, "dataset": dataset})

    screen("SPY", "2011-01-01", C.N_QUIET_DAYS_FUT, "ES.v.0", "GLBX.MDP3")
    screen("QQQ", "2011-01-01", C.N_QUIET_DAYS_FUT // 2, "NQ.v.0", "GLBX.MDP3")
    for sym, dataset in C.EQUITY_SYMBOLS.items():
        start = "2023-04-01" if dataset == "DBEQ.BASIC" else "2018-06-01"
        if sym == "META":          # ticker was FB before June 2022
            start = "2022-07-01"
        screen(sym, start, C.N_QUIET_DAYS_EQ, sym, dataset)

    df = pd.DataFrame(rows)
    df.to_csv(C.QUIET_DAYS_CSV, index=False)
    return df


def fetch_quiet(client, manifest, dry: bool) -> None:
    quiet = pick_quiet_days()
    print(f"== quiet days: {len(quiet)} symbol-days ==")
    for _, q in quiet.iterrows():
        day = pd.Timestamp(q["date"])
        start = _utc(day.tz_localize(C.ET) - timedelta(hours=6))   # prior evening for baseline
        end = _utc(day.tz_localize(C.ET) + timedelta(hours=22))
        stype = "continuous" if q["dataset"] == "GLBX.MDP3" else "raw_symbol"
        cache = C.RAW_DIR / f"quiet_{q['symbol'].replace('.', '_')}_{q['date']}.parquet"
        _fetch_range(client, manifest, q["dataset"], q["symbol"], stype, start, end, cache, dry)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    client = _client()
    manifest = _load_manifest()
    for dataset in ["GLBX.MDP3", "XNAS.ITCH", "DBEQ.BASIC"]:
        try:
            r = client.metadata.get_dataset_range(dataset=dataset)
            print(f"{dataset}: available {r}")
        except Exception as e:
            print(f"{dataset}: range check failed ({e})")
    fetch_events(client, manifest, args.dry_run)
    fetch_quiet(client, manifest, args.dry_run)
    print(f"total spent: ${manifest['spent_usd']:.2f}")


if __name__ == "__main__":
    main()
