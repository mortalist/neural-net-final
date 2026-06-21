"""Stage 1+2 of the pipeline: TDNN encoder + MLP head.

The TDNN is realised as a feed-forward network applied to the tapped delay
line of the last 40 minutes (200 inputs = 40 lags x 5 features), exactly the
"time-delay network = FIR/MLP on a delay line" formulation of Waibel et al.
(1989) and Hagan ch. 14.  Layer sizes: 200 -> 96 tansig -> 48 tansig ->
24 tansig (the event *fingerprint* used by the LVQ stage) -> 1 logsig
(P[window is event-driven]).
"""
import numpy as np

from .core import Network, bce_loss


ARCH_SIZES = [None, 96, 48, 24, 1]
ARCH_TRANSFERS = ["tansig", "tansig", "tansig", "logsig"]


class TdnnMlp:
    def __init__(self, input_dim=45, seed=0):
        sizes = [input_dim] + ARCH_SIZES[1:]
        self.net = Network(sizes, ARCH_TRANSFERS, seed=seed)
        self.x_mean = np.zeros(input_dim)
        self.x_std = np.ones(input_dim)

    # features are already locally normalised, but a global standardisation
    # keeps the optimisation well-conditioned
    def fit_scaler(self, X):
        self.x_mean = X.mean(axis=0)
        self.x_std = np.maximum(X.std(axis=0), 1e-6)

    def _scale(self, X):
        return (X - self.x_mean) / self.x_std

    def forward(self, X):
        return self.net.forward(self._scale(X))

    def predict_proba(self, X):
        return self.forward(X).reshape(-1)

    def encode(self, X):
        """12-dim fingerprint = activation of the second hidden layer."""
        A = self._scale(X)
        for lay in self.net.layers[:-1]:
            A = lay.forward(A)
        return A

    def train_batch(self, X, y, w, lr, mom=0.9, wd=0.0, optimizer="sgd"):
        p = self.net.forward(self._scale(X))
        loss, dp = bce_loss(p, y, w)
        self.net.backward(dp)
        self.net.step(lr, mom=mom, wd=wd, optimizer=optimizer)
        return loss

    # --- persistence -----------------------------------------------------
    def save(self, path):
        d = self.net.state()
        d["x_mean"], d["x_std"] = self.x_mean, self.x_std
        np.savez(path, **d)

    @classmethod
    def load(cls, path):
        d = dict(np.load(path, allow_pickle=False))
        m = cls.__new__(cls)
        m.net = Network.from_state(d)
        m.x_mean, m.x_std = d["x_mean"], d["x_std"]
        return m
