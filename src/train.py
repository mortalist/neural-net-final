"""Train the full pipeline:
  1. numerical gradient check of the NumPy backprop implementation,
  2. TDNN+MLP binary classifier (event vs random walk), early stopping on
     validation AUC,
  3. LVQ event-type classifier on the TDNN fingerprints of training positives.

Saves models/tdnn_mlp.npz, models/lvq.npz, figures/learning_curve.png and a
results summary into data/results.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from nn.core import gradient_check, bce_loss
from nn.tdnn_mlp import TdnnMlp
from nn.lvq import LVQ

LR = 3e-4          # Adam initial learning rate
LR_MIN = 1e-5      # cosine annealing floor
BATCH = 32
MAX_EPOCHS = 600
PATIENCE = 60
MIN_EPOCHS = 80    # always train at least this many epochs so representations mature


def roc_auc(y, p):
    """Rank-statistic (Mann-Whitney) AUC with tie-averaged ranks."""
    import pandas as pd
    ranks = pd.Series(p).rank().values
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def class_weights(y):
    n_pos = max(y.sum(), 1)
    n_neg = max(len(y) - y.sum(), 1)
    w = np.where(y == 1, len(y) / (2 * n_pos), len(y) / (2 * n_neg))
    return w


def main():
    d = np.load(C.DATASET_NPZ, allow_pickle=True)
    Xtr, ytr, ctr = d["X_train"], d["y_train"], d["c_train"]
    Xva, yva = d["X_val"], d["y_val"]
    Xte, yte, cte = d["X_test"], d["y_test"], d["c_test"]
    X_tail_tr = d["X_tail_train"]
    X_tail_te = d["X_tail_test"]

    model = TdnnMlp(input_dim=Xtr.shape[1], seed=C.SEED)
    model.fit_scaler(Xtr)

    # ---- 1. gradient check on a small batch ------------------------------
    sub = np.random.RandomState(0).choice(len(Xtr), size=min(8, len(Xtr)), replace=False)
    yb = ytr[sub].reshape(-1, 1)
    wb = class_weights(ytr)[sub].reshape(-1, 1)
    err = gradient_check(model.net, (Xtr[sub] - model.x_mean) / model.x_std, yb, wb)
    print(f"gradient check: max relative error = {err:.2e}")
    assert err < 1e-6, "backprop implementation failed the gradient check"

    # ---- 2. TDNN+MLP training --------------------------------------------
    rs = np.random.RandomState(C.SEED)
    wtr = class_weights(ytr)
    best_auc, best_state, best_epoch, since = -1, None, 0, 0
    hist = {"epoch": [], "train_loss": [], "val_auc": []}
    for epoch in range(1, MAX_EPOCHS + 1):
        # cosine annealing: start warm, gradually cool to LR_MIN
        lr_t = LR_MIN + 0.5 * (LR - LR_MIN) * (1 + np.cos(np.pi * epoch / MAX_EPOCHS))
        perm = rs.permutation(len(Xtr))
        losses = []
        for k in range(0, len(perm), BATCH):
            idx = perm[k:k + BATCH]
            losses.append(model.train_batch(
                Xtr[idx], ytr[idx].reshape(-1, 1), wtr[idx].reshape(-1, 1),
                lr_t, wd=C.WEIGHT_DECAY, optimizer="adam"))
        p_va = model.predict_proba(Xva)
        auc = roc_auc(yva, p_va)
        hist["epoch"].append(epoch)
        hist["train_loss"].append(float(np.mean(losses)))
        hist["val_auc"].append(float(auc))
        if auc > best_auc:
            best_auc, best_epoch, since = auc, epoch, 0
            best_state = {k: v.copy() for k, v in model.net.state().items()}
        else:
            since += 1
        if epoch % 20 == 0 or since == 0 and epoch % 5 == 0:
            print(f"epoch {epoch:3d}  lr {lr_t:.2e}  loss {np.mean(losses):.4f}  val AUC {auc:.4f}")
        if since >= PATIENCE and epoch >= MIN_EPOCHS:
            print(f"early stop at epoch {epoch} (best {best_auc:.4f} @ {best_epoch})")
            break
    from nn.core import Network
    model.net = Network.from_state(best_state)

    C.MODEL_DIR.mkdir(exist_ok=True)
    model.save(C.MODEL_DIR / "tdnn_mlp.npz")

    # ---- 3. LVQ on raw window features + 90-min post-tail summary features ----
    # Tail features (cum_ret_30/90, mean_abs, persistence, max_excursion, ret_30_60)
    # distinguish monetary (slow 90-min drift) from earnings (spike+reversion).
    pos_tr = ytr == 1
    lvq = LVQ(n_classes=len(C.CATEGORIES), protos_per_class=6, seed=C.SEED)
    lvq.fit(np.hstack([Xtr[pos_tr], X_tail_tr[pos_tr]]), ctr[pos_tr])
    lvq.save(C.MODEL_DIR / "lvq.npz")
    # ablation: encoded 24-dim fingerprints — compare against raw in results
    lvq_enc = LVQ(n_classes=len(C.CATEGORIES), protos_per_class=6, seed=C.SEED)
    lvq_enc.fit(np.hstack([model.encode(Xtr[pos_tr]), X_tail_tr[pos_tr]]), ctr[pos_tr])

    # ---- evaluation summary ----------------------------------------------
    p_te = model.predict_proba(Xte)
    auc_te = roc_auc(yte, p_te)
    thr = 0.5
    tp = int(((p_te >= thr) & (yte == 1)).sum())
    fp = int(((p_te >= thr) & (yte == 0)).sum())
    fn = int(((p_te < thr) & (yte == 1)).sum())
    tn = int(((p_te < thr) & (yte == 0)).sum())

    pos_te = yte == 1
    X_lvq_te = np.hstack([Xte[pos_te], X_tail_te[pos_te]])
    lvq_pred = lvq.predict(X_lvq_te)
    lvq_acc = float((lvq_pred == cte[pos_te]).mean())
    lvq_enc_acc = float((lvq_enc.predict(
        np.hstack([model.encode(Xte[pos_te]), X_tail_te[pos_te]])
    ) == cte[pos_te]).mean())
    cm = np.zeros((len(C.CATEGORIES), len(C.CATEGORIES)), dtype=int)
    for t, pr in zip(cte[pos_te], lvq_pred):
        cm[int(t), int(pr)] += 1

    results = {
        "gradient_check_max_rel_err": float(err),
        "best_epoch": best_epoch,
        "val_auc": float(best_auc),
        "test_auc": float(auc_te),
        "test_confusion_binary": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "test_precision": tp / max(tp + fp, 1),
        "test_recall": tp / max(tp + fn, 1),
        "lvq_test_accuracy": lvq_acc,
        "lvq_encoded_ablation_accuracy": lvq_enc_acc,
        "lvq_confusion": cm.tolist(),
        "n_train": int(len(ytr)), "n_val": int(len(yva)), "n_test": int(len(yte)),
        "history": hist,
    }
    C.RESULTS_JSON.write_text(json.dumps(results, indent=2))
    print(f"TEST: AUC {auc_te:.4f}  precision {results['test_precision']:.3f} "
          f"recall {results['test_recall']:.3f}  "
          f"LVQ acc {lvq_acc:.3f} (encoded ablation {lvq_enc_acc:.3f})")

    # learning curve figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C.FIG_DIR.mkdir(exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(6, 3.5))
    ax1.plot(hist["epoch"], hist["train_loss"], color="#2b6cb0", label="train loss")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("weighted BCE loss", color="#2b6cb0")
    ax2 = ax1.twinx()
    ax2.plot(hist["epoch"], hist["val_auc"], color="#c05621", label="val AUC")
    ax2.set_ylabel("validation AUC", color="#c05621")
    ax2.axvline(best_epoch, ls="--", c="gray", lw=0.8)
    fig.suptitle("TDNN+MLP training (backprop with momentum)")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "learning_curve.png", dpi=150)


if __name__ == "__main__":
    main()
