"""Self-contained smoke test (no market data needed):
  - gradient check must pass (< 1e-6 relative error)
  - TDNN+MLP must learn to separate synthetic event windows from random walks
  - LVQ must classify synthetic category fingerprints well above chance
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from nn.core import gradient_check
from nn.tdnn_mlp import TdnnMlp
from nn.lvq import LVQ
from train import roc_auc, class_weights


def synth(n_per_class=120, seed=0):
    """Random-walk negatives vs 4 synthetic event shapes (step, spike,
    drift, delayed jump) in the return channel after t0."""
    rs = np.random.RandomState(seed)
    W, F = C.WINDOW, C.N_FEATURES
    t0 = C.PRE_MIN

    def base():
        x = rs.normal(0, 1, size=(W, F))
        return x

    X, y, c = [], [], []
    for _ in range(4 * n_per_class):
        X.append(base().reshape(-1)); y.append(0); c.append(-1)
    shapes = {
        0: lambda x: x.__setitem__((slice(t0, W), 0), x[t0:, 0] + 4.0),          # step
        1: lambda x: x.__setitem__((t0, 0), x[t0, 0] + 8.0),                     # spike
        2: lambda x: x.__setitem__((slice(t0, W), 0), x[t0:, 0]
                                   + np.linspace(1, 5, W - t0)),                 # drift
        3: lambda x: x.__setitem__((slice(t0 + 2, W), 0), x[t0 + 2:, 0] - 5.0),  # delayed
    }
    for ci in range(4):
        for _ in range(n_per_class):
            x = base()
            shapes[ci](x)
            x[t0:, 1] += 2.0          # volume bursts in every event
            X.append(x.reshape(-1)); y.append(1); c.append(ci)
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    c = np.array(c)
    perm = rs.permutation(len(X))
    return X[perm], y[perm], c[perm]


def main():
    X, y, c = synth()
    n = len(X)
    tr, va = slice(0, int(n * .7)), slice(int(n * .7), int(n * .85))
    te = slice(int(n * .85), n)

    model = TdnnMlp(input_dim=X.shape[1], seed=1)
    model.fit_scaler(X[tr])

    w = class_weights(y[tr])
    err = gradient_check(model.net, (X[tr][:8] - model.x_mean) / model.x_std,
                         y[tr][:8].reshape(-1, 1), w[:8].reshape(-1, 1))
    print(f"gradient check: {err:.2e}")
    assert err < 1e-6, "FAIL: gradient check"

    rs = np.random.RandomState(0)
    idx_tr = np.arange(n)[tr]
    for epoch in range(60):
        perm = idx_tr[rs.permutation(len(idx_tr))]
        for k in range(0, len(perm), 32):
            idx = perm[k:k + 32]
            model.train_batch(X[idx], y[idx].reshape(-1, 1),
                              np.ones((len(idx), 1)), 0.01, 0.9)
    auc = roc_auc(y[te], model.predict_proba(X[te]))
    print(f"synthetic test AUC: {auc:.4f}")
    assert auc > 0.95, "FAIL: TDNN+MLP did not learn synthetic events"

    lvq = LVQ(seed=2).fit(X[tr][y[tr] == 1], c[tr][y[tr] == 1])
    acc = (lvq.predict(X[te][y[te] == 1]) == c[te][y[te] == 1]).mean()
    print(f"synthetic LVQ accuracy: {acc:.3f} (chance = 0.25)")
    assert acc > 0.6, "FAIL: LVQ did not learn synthetic categories"
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
