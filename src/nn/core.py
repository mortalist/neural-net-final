"""Minimal classical-NN building blocks in pure NumPy.

Implements exactly what the report describes from Hagan et al. (2014):
fully-connected layers with tansig / logsig transfer functions, trained by
mini-batch backpropagation with momentum (Hagan ch. 11-12), plus a numerical
gradient check used to verify the backprop implementation.
"""
import numpy as np


def tansig(n):
    return np.tanh(n)


def dtansig(a):          # derivative w.r.t. n, expressed with the activation a
    return 1.0 - a * a


def logsig(n):
    return 1.0 / (1.0 + np.exp(-np.clip(n, -60, 60)))


def dlogsig(a):
    return a * (1.0 - a)


_TRANSFER = {"tansig": (tansig, dtansig), "logsig": (logsig, dlogsig),
             "linear": (lambda n: n, lambda a: np.ones_like(a))}


class Layer:
    def __init__(self, n_in, n_out, transfer, rs):
        # Xavier/Glorot-style uniform init (Nguyen-Widrow magnitude scaling)
        bound = np.sqrt(6.0 / (n_in + n_out))
        self.W = rs.uniform(-bound, bound, size=(n_in, n_out))
        self.b = np.zeros(n_out)
        self.f, self.df = _TRANSFER[transfer]
        self.transfer = transfer
        # SGD+momentum state
        self.vW = np.zeros_like(self.W)
        self.vb = np.zeros_like(self.b)
        # Adam state
        self.mW = np.zeros_like(self.W)
        self.vW_sq = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b)
        self.vb_sq = np.zeros_like(self.b)
        self._t = 0

    def forward(self, A_prev):
        self.A_prev = A_prev
        self.A = self.f(A_prev @ self.W + self.b)
        return self.A

    def backward(self, dA):
        """dA: dLoss/dA of this layer. Returns dLoss/dA_prev, stores grads."""
        dN = dA * self.df(self.A)               # sensitivity s = dL/dn
        self.gW = self.A_prev.T @ dN
        self.gb = dN.sum(axis=0)
        return dN @ self.W.T

    def sgd_momentum(self, lr, mom, wd=0.0):
        # L2 weight decay: augment gradient with λ*W before momentum step (Hagan Ch. 13)
        gW = self.gW + wd * self.W
        self.vW = mom * self.vW - lr * gW
        self.vb = mom * self.vb - lr * self.gb
        self.W += self.vW
        self.b += self.vb

    def adam(self, lr, wd=0.0, beta1=0.9, beta2=0.999, eps=1e-8):
        self._t += 1
        gW = self.gW + wd * self.W
        self.mW    = beta1 * self.mW    + (1 - beta1) * gW
        self.vW_sq = beta2 * self.vW_sq + (1 - beta2) * gW ** 2
        self.mb    = beta1 * self.mb    + (1 - beta1) * self.gb
        self.vb_sq = beta2 * self.vb_sq + (1 - beta2) * self.gb ** 2
        # bias-corrected estimates
        bc1, bc2 = 1 - beta1 ** self._t, 1 - beta2 ** self._t
        self.W -= lr * (self.mW / bc1) / (np.sqrt(self.vW_sq / bc2) + eps)
        self.b -= lr * (self.mb / bc1) / (np.sqrt(self.vb_sq / bc2) + eps)


class Network:
    """Feed-forward network = ordered list of layers."""

    def __init__(self, sizes, transfers, seed=0):
        rs = np.random.RandomState(seed)
        self.layers = [Layer(sizes[i], sizes[i + 1], transfers[i], rs)
                       for i in range(len(sizes) - 1)]

    def forward(self, X):
        A = X
        for lay in self.layers:
            A = lay.forward(A)
        return A

    def backward(self, dA):
        for lay in reversed(self.layers):
            dA = lay.backward(dA)
        return dA

    def step(self, lr, mom=0.9, wd=0.0, optimizer="sgd"):
        if optimizer == "adam":
            for lay in self.layers:
                lay.adam(lr, wd)
        else:
            for lay in self.layers:
                lay.sgd_momentum(lr, mom, wd)

    # --- persistence -----------------------------------------------------
    def state(self):
        d = {}
        for i, lay in enumerate(self.layers):
            d[f"W{i}"], d[f"b{i}"] = lay.W, lay.b
            d[f"t{i}"] = np.array(lay.transfer)
        return d

    @classmethod
    def from_state(cls, d):
        n = sum(1 for k in d if k.startswith("W"))
        net = cls.__new__(cls)
        net.layers = []
        rs = np.random.RandomState(0)
        for i in range(n):
            W, b = d[f"W{i}"], d[f"b{i}"]
            lay = Layer(W.shape[0], W.shape[1], str(d[f"t{i}"]), rs)
            lay.W, lay.b = W.copy(), b.copy()
            net.layers.append(lay)
        return net


def bce_loss(p, y, w):
    """Weighted binary cross-entropy. p,y,w: (N,1). Returns loss, dL/dp."""
    eps = 1e-12
    p = np.clip(p, eps, 1 - eps)
    loss = -np.mean(w * (y * np.log(p) + (1 - y) * np.log(1 - p)))
    dp = w * (p - y) / (p * (1 - p)) / len(p)
    return loss, dp


def gradient_check(net: "Network", X, y, w, eps=1e-6):
    """Compare backprop grads with central finite differences.
    Returns the worst relative error over a sample of parameters."""
    p = net.forward(X)
    _, dp = bce_loss(p, y, w)
    net.backward(dp)
    worst = 0.0
    rs = np.random.RandomState(0)
    for lay in net.layers:
        for name in ("W", "b"):
            P = getattr(lay, name)
            G = getattr(lay, "g" + name)
            flat = P.reshape(-1)
            for idx in rs.choice(flat.size, size=min(12, flat.size), replace=False):
                orig = flat[idx]
                flat[idx] = orig + eps
                lp, _ = bce_loss(net.forward(X), y, w)
                flat[idx] = orig - eps
                lm, _ = bce_loss(net.forward(X), y, w)
                flat[idx] = orig
                num = (lp - lm) / (2 * eps)
                ana = G.reshape(-1)[idx]
                rel = abs(num - ana) / max(1e-8, abs(num) + abs(ana))
                worst = max(worst, rel)
    return worst
