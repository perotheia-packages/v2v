"""Log-distance path-loss radio model with shadowing, fast fading, distance
packet loss, and a receiver sensitivity floor.

RSSI = A - 10 n log10(d) + shadow + fading,   then dropped below sensitivity or
by a distance-dependent loss probability. `sample_rssi` returns None when the
link is not heard this interval.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class RadioModel:
    A: float = -40.0              # RSSI at 1 m (dBm)
    n: float = 2.8                # path-loss exponent
    shadow_sigma: float = 4.0     # slow (spatially/temporally correlated) shadowing, dB
    fading_sigma: float = 2.0     # fast per-sample fading, dB
    sensitivity: float = -118.0   # receiver floor (dBm); gives a ~600 m horizon
    loss_d0: float = 900.0        # distance scale for extra packet loss (m)
    rng: Optional[np.random.Generator] = None

    def __post_init__(self):
        if self.rng is None:
            self.rng = np.random.default_rng(0)

    def mean_rssi(self, d: float) -> float:
        return self.A - 10.0 * self.n * np.log10(max(d, 1.0))

    def sample_rssi(self, d: float, shadow: float = 0.0):
        """Sample the RSSI vehicle i hears from j at separation `d` (m).

        `shadow` is the slow per-link shadowing term supplied by the caller
        (kept correlated over a few seconds). Returns None if not heard.
        """
        if d <= 0.0:
            d = 1.0
        rng = self.rng if self.rng is not None else np.random.default_rng(0)
        rssi = self.mean_rssi(d) + shadow + rng.normal(0.0, self.fading_sigma)
        if rssi < self.sensitivity:
            return None
        # extra distance-dependent packet loss on top of the sensitivity floor
        p_heard = np.exp(-d / self.loss_d0)
        if rng.random() > p_heard:
            return None
        return float(rssi)
