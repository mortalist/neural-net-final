"""Stage 3: Learning Vector Quantization (Kohonen) on the 12-dim TDNN
fingerprints.  LVQ1 training followed by LVQ2.1 fine-tuning, as in Hagan
ch. 16 / Kohonen (1990)."""
import numpy as np


class LVQ:
    def __init__(self, n_classes=4, protos_per_class=6, seed=0):
        self.n_classes = n_classes
        self.k = protos_per_class
        self.seed = seed
        self.P = None          # (n_classes * k, dim) prototypes
        self.P_cls = None      # (n_classes * k,) class of each prototype
        self.mu = None
        self.sd = None

    def _init_protos(self, X, y):
        rs = np.random.RandomState(self.seed)
        protos, cls = [], []
        for c in range(self.n_classes):
            Xc = X[y == c]
            mean = Xc.mean(axis=0)
            spread = Xc.std(axis=0) + 1e-3
            for _ in range(self.k):
                if len(Xc) > 0:
                    protos.append(Xc[rs.randint(len(Xc))] * 0.5 + mean * 0.5
                                  + rs.normal(0, 0.05, size=X.shape[1]) * spread)
                else:
                    protos.append(mean)
                cls.append(c)
        self.P = np.array(protos)
        self.P_cls = np.array(cls)

    def _nearest(self, x, exclude=None):
        d = np.sum((self.P - x) ** 2, axis=1)
        if exclude is not None:
            d[exclude] = np.inf
        return int(np.argmin(d))

    def fit(self, X, y, epochs1=120, epochs2=60, lr0=0.07, window=0.3):
        self.mu = X.mean(axis=0)
        self.sd = np.maximum(X.std(axis=0), 1e-6)
        Xs = (X - self.mu) / self.sd
        self._init_protos(Xs, y)
        rs = np.random.RandomState(self.seed + 1)
        n = len(Xs)

        # ---- LVQ1: pull the winner toward same-class samples, push away else
        for ep in range(epochs1):
            lr = lr0 * (1 - ep / epochs1)
            for i in rs.permutation(n):
                j = self._nearest(Xs[i])
                sign = 1.0 if self.P_cls[j] == y[i] else -1.0
                self.P[j] += sign * lr * (Xs[i] - self.P[j])

        # ---- LVQ2.1: adjust the two nearest prototypes when they straddle
        # the decision border inside the window
        for ep in range(epochs2):
            lr = 0.5 * lr0 * (1 - ep / epochs2)
            for i in rs.permutation(n):
                j1 = self._nearest(Xs[i])
                j2 = self._nearest(Xs[i], exclude=j1)
                d1 = np.sum((self.P[j1] - Xs[i]) ** 2) ** 0.5
                d2 = np.sum((self.P[j2] - Xs[i]) ** 2) ** 0.5
                if d1 == 0 or d2 == 0:
                    continue
                in_window = min(d1 / d2, d2 / d1) > (1 - window) / (1 + window)
                c1, c2 = self.P_cls[j1], self.P_cls[j2]
                if in_window and {c1, c2} != {y[i]} and (c1 == y[i]) != (c2 == y[i]):
                    jr = j1 if c1 == y[i] else j2     # right-class prototype
                    jw = j2 if c1 == y[i] else j1     # wrong-class prototype
                    self.P[jr] += lr * (Xs[i] - self.P[jr])
                    self.P[jw] -= lr * (Xs[i] - self.P[jw])
        return self

    def predict(self, X):
        Xs = (X - self.mu) / self.sd
        d = ((Xs[:, None, :] - self.P[None, :, :]) ** 2).sum(axis=2)
        return self.P_cls[np.argmin(d, axis=1)]

    def save(self, path):
        np.savez(path, P=self.P, P_cls=self.P_cls, mu=self.mu, sd=self.sd,
                 n_classes=self.n_classes, k=self.k)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        m = cls(int(d["n_classes"]), int(d["k"]))
        m.P, m.P_cls, m.mu, m.sd = d["P"], d["P_cls"], d["mu"], d["sd"]
        return m
