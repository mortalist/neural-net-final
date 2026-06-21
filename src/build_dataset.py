"""Build the supervised dataset:

positives  — windows aligned on each event's detected reaction bar t0
             (shift-augmented by SHIFTS, taken from every instrument cached
             for that event),
negatives  — windows sampled at random times on quiet days, away from
             open/close and scheduled-release minutes.

Split is by *event* (and by quiet day for negatives), stratified per category,
70/15/15, so no window of the same event leaks across splits.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from features import featurize, featurize_at_ts, featurize_tail


def _excluded(ts_et: pd.Timestamp) -> bool:
    hm = ts_et.strftime("%H:%M")
    return any(a <= hm <= b for a, b in C.NEG_EXCLUDE_ET)


def build_positives(reaction: pd.DataFrame):
    X, X_tail, cat, eid = [], [], [], []
    for _, row in reaction.iterrows():
        t0 = pd.Timestamp(row["t0_utc"])
        files = sorted(C.RAW_DIR.glob(f"event_{row['event_id']}_*.parquet"))
        for f in files:
            df = pd.read_parquet(f).sort_values("ts").reset_index(drop=True)
            df["ts"] = pd.to_datetime(df["ts"], utc=True)
            ts_ns = df["ts"].astype(np.int64).values
            t0_ts = pd.Timestamp(t0)
            if t0_ts.tzinfo is None:
                t0_ts = t0_ts.tz_localize("UTC")
            i0 = int(np.searchsorted(ts_ns, int(t0_ts.value)))
            if i0 >= len(ts_ns):
                continue
            for s in C.SHIFTS:
                feat = featurize(df, i0 + s)
                if feat is None:
                    continue
                X.append(feat.reshape(-1))
                X_tail.append(featurize_tail(df, i0 + s))
                cat.append(C.CATEGORIES.index(row["category"]))
                eid.append(row["event_id"])
    return (np.array(X, dtype=np.float32), np.array(X_tail, dtype=np.float32),
            np.array(cat), np.array(eid))


def build_negatives():
    rs = np.random.RandomState(C.SEED + 1)
    X, day_key = [], []
    for f in sorted(C.RAW_DIR.glob("quiet_*.parquet")):
        df = pd.read_parquet(f).sort_values("ts").reset_index(drop=True)
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        n = len(df)
        lo = C.BASELINE_MIN + C.PRE_MIN + 1
        hi = n - C.POST_MIN
        if hi <= lo:
            continue
        idx = rs.permutation(np.arange(lo, hi))
        taken = 0
        for i0 in idx:
            if taken >= C.NEG_PER_DAY:
                break
            ts_et = df["ts"].iloc[i0].tz_convert(C.ET)
            if _excluded(ts_et):
                continue
            feat = featurize(df, int(i0))
            if feat is None:
                continue
            X.append(feat.reshape(-1))
            day_key.append(f.stem)         # quiet_<sym>_<date>
            taken += 1
    return np.array(X, dtype=np.float32), np.array(day_key)


def _split_keys(keys: np.ndarray, strata: np.ndarray, rs) -> dict:
    """Assign each unique key to train/val/test (70/15/15), stratified."""
    assign = {}
    uniq = pd.DataFrame({"k": keys, "s": strata}).drop_duplicates("k")
    for s in np.unique(uniq["s"]):
        ks = uniq[uniq["s"] == s]["k"].values
        ks = ks[rs.permutation(len(ks))]
        n = len(ks)
        n_test = max(1, int(round(n * 0.15)))
        n_val = max(1, int(round(n * 0.15)))
        for k in ks[:n - n_val - n_test]:
            assign[k] = "train"
        for k in ks[n - n_val - n_test:n - n_test]:
            assign[k] = "val"
        for k in ks[n - n_test:]:
            assign[k] = "test"
    return assign


def main():
    reaction = pd.read_csv(C.REACTION_CSV)
    Xp, Xp_tail, cat_p, eid_p = build_positives(reaction)
    Xn, day_n = build_negatives()
    # Negatives don't participate in LVQ typing; store zero tail vectors so
    # array indexing stays consistent across the combined dataset.
    Xn_tail = np.zeros((len(Xn), C.TAIL_N_FEATURES), dtype=np.float32)
    print(f"positives: {len(Xp)} windows from {len(np.unique(eid_p))} events")
    print(f"negatives: {len(Xn)} windows from {len(np.unique(day_n))} symbol-days")

    rs = np.random.RandomState(C.SEED + 2)
    ev_assign = _split_keys(eid_p, cat_p, rs)
    day_assign = _split_keys(day_n, np.zeros(len(day_n)), rs)

    out = {}
    for split in ("train", "val", "test"):
        mp = np.array([ev_assign[e] == split for e in eid_p])
        mn = np.array([day_assign[d] == split for d in day_n])
        X = np.concatenate([Xp[mp], Xn[mn]])
        X_tail = np.concatenate([Xp_tail[mp], Xn_tail[mn]])
        y = np.concatenate([np.ones(mp.sum()), np.zeros(mn.sum())]).astype(np.float32)
        c = np.concatenate([cat_p[mp], -np.ones(mn.sum())]).astype(np.int64)
        eids = np.concatenate([eid_p[mp], day_n[mn]])
        perm = rs.permutation(len(X))
        out[f"X_{split}"], out[f"y_{split}"], out[f"c_{split}"] = X[perm], y[perm], c[perm]
        out[f"X_tail_{split}"] = X_tail[perm]
        out[f"id_{split}"] = eids[perm]
        print(f"{split}: {len(X)} windows ({int(y.sum())} pos / {int((1-y).sum())} neg)")

    np.savez_compressed(C.DATASET_NPZ, **out)
    meta = {
        "events_per_split": {s: sorted({e for e, a in ev_assign.items() if a == s})
                             for s in ("train", "val", "test")},
        "input_dim": C.INPUT_DIM,
        "categories": C.CATEGORIES,
    }
    (C.DATA_DIR / "dataset_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"saved {C.DATASET_NPZ}")


if __name__ == "__main__":
    main()
