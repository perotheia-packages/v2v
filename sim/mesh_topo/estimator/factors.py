"""Factors for the relative-topology graph.

Every factor exposes:
  keys()                      -> tuple of variable keys it touches
  residual(get) -> np.ndarray  (whitened residual r, so cost = 0.5||r||^2)
  jacobian(get) -> list[(key, J)]  d r / d x_key, in the SAME row order as residual

`get(key)` returns the current 2D estimate for a variable. Whitening folds the
1/sigma in so the graph just sums squared residuals.
"""
from __future__ import annotations

import numpy as np


class PriorFactor:
    """Soft prior pulling a variable toward a fixed 2D target."""

    def __init__(self, key, target, sigma: float):
        self.key = key
        self.target = np.asarray(target, dtype=float)
        self.w = 1.0 / float(sigma)

    def keys(self):
        return (self.key,)

    def residual(self, get):
        return (get(self.key) - self.target) * self.w

    def jacobian(self, get):
        return [(self.key, np.eye(2) * self.w)]


class OdometryFactor:
    """Between-factor: (x_b - x_a) should equal a known displacement `delta`."""

    def __init__(self, key_a, key_b, delta, sigma: float):
        self.a = key_a
        self.b = key_b
        self.delta = np.asarray(delta, dtype=float)
        self.w = 1.0 / float(sigma)

    def keys(self):
        return (self.a, self.b)

    def residual(self, get):
        return ((get(self.b) - get(self.a)) - self.delta) * self.w

    def jacobian(self, get):
        return [(self.a, -np.eye(2) * self.w), (self.b, np.eye(2) * self.w)]


class RangeRSSIFactor:
    """RSSI range factor evaluated in dB space (never inverts RSSI to a point).

    residual r = (predicted_rssi(d) - measured_rssi) / sigma_rssi, scalar.
    predicted_rssi(d) = A - 10 n log10(d).
    d r / d x_i = (-10 n / ln10) * (x_i - x_j) / d^2 / sigma_rssi.
    """

    def __init__(self, key_i, key_j, rssi: float, A: float, n: float,
                 sigma_rssi: float):
        self.i = key_i
        self.j = key_j
        self.rssi = float(rssi)
        self.A = float(A)
        self.n = float(n)
        self.w = 1.0 / float(sigma_rssi)

    def keys(self):
        return (self.i, self.j)

    def _d_diff(self, get):
        diff = get(self.i) - get(self.j)
        d = max(float(np.linalg.norm(diff)), 1.0)
        return d, diff

    def residual(self, get):
        d, _ = self._d_diff(get)
        pred = self.A - 10.0 * self.n * np.log10(d)
        return np.array([(pred - self.rssi) * self.w])

    def jacobian(self, get):
        d, diff = self._d_diff(get)
        g = (-10.0 * self.n / np.log(10.0)) * diff / (d * d) * self.w
        return [(self.i, g.reshape(1, 2)), (self.j, (-g).reshape(1, 2))]
