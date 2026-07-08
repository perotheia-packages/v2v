"""Arc-length lane geometry + scenario builders.

A Lane is a polyline parameterised by arc length `s`. `point(s)` and
`heading(s)` give position and tangent; lanes can have successor lanes so a
vehicle that runs off the end continues onto a connected lane (used to keep
intersection/grid traffic flowing). Geometry is the only thing the simulator
needs; vehicles ride lanes by arc length.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Lane:
    id: int
    pts: np.ndarray                       # (M,2) polyline vertices
    successors: list = field(default_factory=list)   # list[int] lane ids

    def __post_init__(self):
        self.pts = np.asarray(self.pts, dtype=float)
        seg = np.diff(self.pts, axis=0)
        seglen = np.linalg.norm(seg, axis=1)
        self._cum = np.concatenate([[0.0], np.cumsum(seglen)])
        self.length = float(self._cum[-1])
        # unit tangents per segment (guard zero-length)
        with np.errstate(invalid="ignore", divide="ignore"):
            self._tan = seg / seglen[:, None]
        self._tan = np.nan_to_num(self._tan)

    def _locate(self, s: float) -> int:
        s = np.clip(s, 0.0, self.length)
        i = int(np.searchsorted(self._cum, s, side="right") - 1)
        return int(np.clip(i, 0, len(self._tan) - 1))

    def point(self, s: float) -> np.ndarray:
        s = np.clip(s, 0.0, self.length)
        i = self._locate(s)
        return self.pts[i] + self._tan[i] * (s - self._cum[i])

    def heading(self, s: float) -> float:
        i = self._locate(s)
        t = self._tan[i]
        return float(np.arctan2(t[1], t[0]))


class RoadNetwork:
    def __init__(self, lanes: dict):
        self.lanes = lanes

    # ---- builders ----------------------------------------------------- #
    @staticmethod
    def _net(lanes_list):
        return RoadNetwork({ln.id: ln for ln in lanes_list})

    @staticmethod
    def straight_highway(n_lanes: int = 3, length: float = 2500.0,
                         lane_width: float = 3.5):
        lanes = []
        for k in range(n_lanes):
            y = k * lane_width
            pts = np.array([[0.0, y], [length, y]])
            ln = Lane(id=k, pts=pts)
            ln.successors = [k]          # loop onto itself
            lanes.append(ln)
        return RoadNetwork._net(lanes)

    @staticmethod
    def intersection(arm: float = 450.0, lane_off: float = 1.75):
        """4-way crossing: each arm is a through lane heading to the centre and
        out the far side, so vehicles funnel through (0,0)."""
        lanes = []
        # (dir vector, lateral offset sign)
        dirs = [
            (np.array([1.0, 0.0]), np.array([0.0, -lane_off])),   # E-bound
            (np.array([-1.0, 0.0]), np.array([0.0, lane_off])),   # W-bound
            (np.array([0.0, 1.0]), np.array([lane_off, 0.0])),    # N-bound
            (np.array([0.0, -1.0]), np.array([-lane_off, 0.0])),  # S-bound
        ]
        for i, (d, off) in enumerate(dirs):
            start = -d * arm + off
            end = d * arm + off
            ln = Lane(id=i, pts=np.array([start, end]))
            ln.successors = [i]
            lanes.append(ln)
        return RoadNetwork._net(lanes)

    @staticmethod
    def grid(blocks: int = 2, block: float = 300.0, lane_off: float = 1.75):
        """(blocks+1) x (blocks+1) grid of streets; horizontal and vertical
        through-lanes. Lanes loop to keep population circulating."""
        lanes = []
        span = blocks * block
        lid = 0
        # horizontal streets (one each direction)
        for r in range(blocks + 1):
            y = r * block
            for d in (1.0, -1.0):
                if d > 0:
                    pts = np.array([[0.0, y - lane_off], [span, y - lane_off]])
                else:
                    pts = np.array([[span, y + lane_off], [0.0, y + lane_off]])
                ln = Lane(id=lid, pts=pts); ln.successors = [lid]
                lanes.append(ln); lid += 1
        # vertical streets
        for c in range(blocks + 1):
            x = c * block
            for d in (1.0, -1.0):
                if d > 0:
                    pts = np.array([[x + lane_off, 0.0], [x + lane_off, span]])
                else:
                    pts = np.array([[x - lane_off, span], [x - lane_off, 0.0]])
                ln = Lane(id=lid, pts=pts); ln.successors = [lid]
                lanes.append(ln); lid += 1
        return RoadNetwork._net(lanes)
