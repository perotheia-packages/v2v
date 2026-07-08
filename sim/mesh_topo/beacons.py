"""Anonymous beacon protocol: rotating ephemeral IDs + neighbour observations.

A beacon carries no GPS, no position, no persistent identity -- only a rotating
ephemeral id (EID), heading, speed, and RSSI to the strongest-K neighbours.
The simulator additionally stashes the true vehicle id on each beacon for
evaluation ONLY; the estimator never reads `true_id`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class NeighborObs:
    neighbor_eid: str
    rssi: float


@dataclass
class Beacon:
    t: float
    eid: str
    seq: int
    heading_deg: float
    speed_mps: float
    neighbors: list = field(default_factory=list)   # list[NeighborObs]
    true_id: int = -1                                # simulator-only, for eval


class EIDManager:
    """Maps true vehicle ids to rotating ephemeral ids.

    Each vehicle keeps an EID for `rotation_s` seconds, then draws a fresh
    random one. Sequence numbers are per-true-vehicle and monotone.
    """

    def __init__(self, rotation_s: float, rng: np.random.Generator):
        self.rotation_s = float(rotation_s)
        self.rng = rng
        self._eid: dict[int, str] = {}
        self._since: dict[int, float] = {}
        self._seq: dict[int, int] = {}

    def _fresh(self) -> str:
        return f"E{int(self.rng.integers(0, 1 << 31)):08x}"

    def eid_for(self, true_id: int, t: float) -> str:
        last = self._since.get(true_id, None)
        if last is None or (t - last) >= self.rotation_s:
            self._eid[true_id] = self._fresh()
            self._since[true_id] = t
        return self._eid[true_id]

    def next_seq(self, true_id: int) -> int:
        s = self._seq.get(true_id, 0)
        self._seq[true_id] = s + 1
        return s
