"""Clean-room implicit bias verification for Adam/Muon/SD from
"The Implicit Bias of Adam and Muon on Smooth Homogeneous Networks" (arXiv 2602.16340).
numpy, CPU. Normalized SD maximizes l2 margin; Adam maximizes l_inf margin; Muon (matrix spectral).
c1: SD -> KKT margin max; c5: Adam -> l_inf margin; c6: margin monotonic increase.
"""
from __future__ import annotations
import numpy as np


def make_separable(n, d, seed=0):
    rng = np.random.default_rng(seed)
    w_true = rng.standard_normal(d); w_true /= np.linalg.norm(w_true)
    X = rng.standard_normal((n, d))
    y = np.sign(X @ w_true + 0.5)
    y[y == 0] = 1
    return X, y, w_true


def svm_direction(X, y):
    n, d = X.shape; w = np.zeros(d); eta = 0.05
    for _ in range(5000):
        m = 1 - y * (X @ w); active = m > 0
        g = -(X[active] * y[active, None]).sum(0) + 0.001 * w
        w -= eta * g
    return w / np.linalg.norm(w)


def linf_margin_dir(X, y):
    """Direction maximizing l_inf margin (approximate)."""
    n, d = X.shape; w = np.ones(d); eta = 0.01
    for _ in range(3000):
        m = 1 - y * (X @ w); active = m > 0
        g = -(X[active] * y[active, None]).sum(0)
        w -= eta * np.sign(g)
        w = np.clip(w, -1, 1)
    return w / max(np.linalg.norm(w), 1e-9)


def normalized_sd(X, y, T=3000, eta=1.0, seed=0):
    """Normalized steepest descent on exp loss: w -= eta * g/||g||."""
    d = X.shape[1]; w = np.zeros(d); margins = []
    for _ in range(T):
        s = y * (X @ w)
        g = -(X * (y * np.exp(-s))[:, None]).sum(0)
        w -= eta * g / max(np.linalg.norm(g), 1e-12)
        margins.append(float(np.min(y * (X @ w)) / max(np.linalg.norm(w), 1e-9)))
    return w / max(np.linalg.norm(w), 1e-9), margins


def adam_exp(X, y, T=3000, lr=0.5, b1=0.9, b2=0.999, seed=0):
    """Adam on exp loss. Implicit bias toward l_inf margin."""
    d = X.shape[1]; w = np.zeros(d); m = np.zeros(d); v = np.zeros(d); margins = []
    for t in range(1, T + 1):
        s = y * (X @ w)
        g = -(X * (y * np.exp(-s))[:, None]).sum(0)
        m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g ** 2
        m_hat = m / (1 - b1 ** t); v_hat = v / (1 - b2 ** t)
        w -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        margins.append(float(np.min(y * (X @ w)) / max(np.linalg.norm(w), 1e-9)))
    return w / max(np.linalg.norm(w), 1e-9), margins
