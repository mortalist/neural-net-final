"""Produce the evaluation figures used by the report and slides:
  - ROC curve on the test split
  - LVQ confusion matrix
  - average per-category return fingerprint
  - replay detection example (probability trace over an unseen test event)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from nn.tdnn_mlp import TdnnMlp
from nn.lvq import LVQ
from features import window_probabilities


def roc_points(y, p):
    order = np.argsort(-p)
    y = y[order]
    tps = np.cumsum(y == 1)
    fps = np.cumsum(y == 0)
    tpr = tps / max((y == 1).sum(), 1)
    fpr = fps / max((y == 0).sum(), 1)
    return np.concatenate([[0], fpr]), np.concatenate([[0], tpr])


def fig_roc(d, model, results):
    p = model.predict_proba(d["X_test"])
    fpr, tpr = roc_points(d["y_test"], p)
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.plot(fpr, tpr, color="#2b6cb0")
    ax.plot([0, 1], [0, 1], "--", c="gray", lw=0.8)
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_title(f"ROC, test split (AUC = {results['test_auc']:.3f})")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "roc_test.png", dpi=150)


def fig_confusion(results):
    cm = np.array(results["lvq_confusion"], dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(4), C.CATEGORIES, rotation=30)
    ax.set_yticks(range(4), C.CATEGORIES)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("LVQ prediction"); ax.set_ylabel("true category")
    ax.set_title(f"Event-type confusion (acc = {results['lvq_test_accuracy']:.2f})")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "lvq_confusion.png", dpi=150)


def fig_fingerprints(d):
    """Mean normalised-return trajectory per category (train windows, shift 0
    included with all shifts — averaging is fine for illustration)."""
    X, y, c = d["X_train"], d["y_train"], d["c_train"]
    t = np.arange(-C.PRE_MIN, C.POST_MIN)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    colors = ["#2b6cb0", "#c05621", "#2f855a", "#805ad5"]
    for ci, cat in enumerate(C.CATEGORIES):
        W = X[(y == 1) & (c == ci)].reshape(-1, C.WINDOW, C.N_FEATURES)
        if not len(W):
            continue
        m = np.abs(W[:, :, 0]).mean(axis=0)       # mean |return|/sigma
        ax.plot(t, m, label=cat, color=colors[ci])
    Wn = X[y == 0].reshape(-1, C.WINDOW, C.N_FEATURES)
    ax.plot(t, np.abs(Wn[:, :, 0]).mean(axis=0), label="random walk",
            color="gray", ls="--")
    ax.axvline(0, c="k", lw=0.8)
    ax.set_xlabel("minutes relative to reaction onset t0")
    ax.set_ylabel("mean |return| / baseline sigma")
    ax.set_title("Average price-movement fingerprints by event category")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "fingerprints.png", dpi=150)


def fig_replay(model, event_id=None):
    """Probability trace over a full test-event day."""
    meta = json.loads((C.DATA_DIR / "dataset_meta.json").read_text())
    test_events = meta["events_per_split"]["test"]
    events = pd.read_csv(C.EVENTS_CSV).set_index("event_id")
    if event_id is None:
        # prefer the most dramatic available test event
        for cand in ["tariff_pause_2025", "cpi_2022_11", "tsla_feud_2025"]:
            if cand in test_events:
                event_id = cand
                break
        else:
            event_id = test_events[0]
    ev = events.loc[event_id]
    f = C.RAW_DIR / f"event_{event_id}_{ev['symbol'].replace('.', '_')}.parquet"
    df = pd.read_parquet(f).sort_values("ts").reset_index(drop=True)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    probs = window_probabilities(model, df)
    t_ev = pd.Timestamp(ev["datetime_et"]).tz_localize(C.ET).tz_convert("UTC")

    m = (df["ts"] > t_ev - pd.Timedelta(hours=3)) & (df["ts"] < t_ev + pd.Timedelta(hours=3))
    pm = (probs["ts"] > t_ev - pd.Timedelta(hours=3)) & (probs["ts"] < t_ev + pd.Timedelta(hours=3))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 4.5), sharex=True,
                                   height_ratios=[2, 1])
    ax1.plot(df["ts"][m], df["close"][m], color="#2b6cb0", lw=1)
    ax1.axvline(t_ev, c="red", ls="--", lw=0.9, label="event time")
    ax1.set_ylabel("price"); ax1.legend(fontsize=8)
    ax1.set_title(f"Unseen test event: {event_id} ({ev['description']})")
    ax2.fill_between(probs["ts"][pm], probs["prob"][pm], color="#c05621", alpha=0.6)
    ax2.axvline(t_ev, c="red", ls="--", lw=0.9)
    ax2.axhline(0.5, c="gray", lw=0.7, ls=":")
    ax2.set_ylim(0, 1); ax2.set_ylabel("P(event)")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "replay_example.png", dpi=150)
    return event_id


def main():
    d = np.load(C.DATASET_NPZ, allow_pickle=True)
    results = json.loads(C.RESULTS_JSON.read_text())
    model = TdnnMlp.load(C.MODEL_DIR / "tdnn_mlp.npz")
    C.FIG_DIR.mkdir(exist_ok=True)
    fig_roc(d, model, results)
    fig_confusion(results)
    fig_fingerprints(d)
    eid = fig_replay(model)
    results["replay_event"] = eid
    C.RESULTS_JSON.write_text(json.dumps(results, indent=2))
    print("figures written to", C.FIG_DIR)


if __name__ == "__main__":
    main()
