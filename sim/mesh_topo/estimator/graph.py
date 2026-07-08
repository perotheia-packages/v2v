"""Sparse Gauss-Newton / Levenberg-Marquardt solver with a Huber robust kernel.

Variables are 2D points keyed by arbitrary hashable keys. Each factor supplies a
whitened residual and its Jacobian blocks (see factors.py). We assemble the
normal equations (J^T W J) dx = -J^T W r with per-residual Huber weights and
take damped steps, accepting only when the total robust cost decreases.
"""
from __future__ import annotations

import numpy as np


def _huber_weight(r_norm: float, delta: float) -> float:
    if r_norm <= delta or r_norm == 0.0:
        return 1.0
    return np.sqrt(delta / r_norm)


class FactorGraph:
    def __init__(self):
        self._keys: list = []
        self._index: dict = {}
        self._init: dict = {}
        self.factors: list = []

    def add_variable(self, key, init):
        if key not in self._index:
            self._index[key] = len(self._keys)
            self._keys.append(key)
        self._init[key] = np.asarray(init, dtype=float)

    def add_factor(self, factor):
        # make sure all touched variables exist
        for k in factor.keys():
            if k not in self._index:
                self.add_variable(k, np.zeros(2))
        self.factors.append(factor)

    # ---- cost ---------------------------------------------------------- #
    def _robust_cost(self, x, delta: float) -> float:
        def get(k):
            return x[2 * self._index[k]: 2 * self._index[k] + 2]
        c = 0.0
        for fac in self.factors:
            r = np.atleast_1d(fac.residual(get))
            rn = float(np.linalg.norm(r))
            if rn <= delta:
                c += 0.5 * rn * rn
            else:
                c += delta * (rn - 0.5 * delta)   # Huber
        return c

    def solve(self, huber_delta: float = 6.0, iters: int = 30):
        N = len(self._keys)
        x = np.zeros(2 * N)
        for k, i in self._index.items():
            x[2 * i: 2 * i + 2] = self._init[k]

        def get_from(vec):
            return lambda k: vec[2 * self._index[k]: 2 * self._index[k] + 2]

        lam = 1e-3
        cost = self._robust_cost(x, huber_delta)
        for _ in range(iters):
            H = np.zeros((2 * N, 2 * N))
            g = np.zeros(2 * N)
            get = get_from(x)
            for fac in self.factors:
                r = np.atleast_1d(fac.residual(get))
                rn = float(np.linalg.norm(r))
                w = _huber_weight(rn, huber_delta)
                blocks = fac.jacobian(get)
                for (ka, Ja) in blocks:
                    ia = self._index[ka]
                    g[2 * ia: 2 * ia + 2] += w * (Ja.T @ r)
                    for (kb, Jb) in blocks:
                        ib = self._index[kb]
                        H[2 * ia:2 * ia + 2, 2 * ib:2 * ib + 2] += w * (Ja.T @ Jb)

            improved = False
            for _ in range(10):
                try:
                    dx = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), -g)
                except np.linalg.LinAlgError:
                    lam *= 10
                    continue
                xc = x + dx
                cc = self._robust_cost(xc, huber_delta)
                if cc < cost:
                    x, cost, lam = xc, cc, max(lam * 0.5, 1e-12)
                    improved = True
                    break
                lam *= 10
            if not improved:
                break

        sol = {k: x[2 * self._index[k]: 2 * self._index[k] + 2].copy()
               for k in self._keys}
        return sol, cost
