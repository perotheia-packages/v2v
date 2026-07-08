"""IDM car-following on arc-length lanes.

Vehicles ride a lane by arc length `s`; longitudinal acceleration follows the
Intelligent Driver Model against the nearest leader ahead on the same lane, so
convoys and congestion emerge rather than being hand-placed. State exposed for
evaluation is [x, y, vx, vy] in the global frame (simulator-only ground truth).
"""
from __future__ import annotations

import numpy as np


class Vehicle:
    __slots__ = ("id", "lane", "s", "v", "vdes", "pos", "heading", "_net")

    def __init__(self, vid, net, lane, s, v, vdes):
        self.id = vid
        self._net = net
        self.lane = lane
        self.s = float(s)
        self.v = float(v)
        self.vdes = float(vdes)
        self.pos = lane.point(s)
        self.heading = lane.heading(s)

    @property
    def state(self) -> np.ndarray:
        vx = self.v * np.cos(self.heading)
        vy = self.v * np.sin(self.heading)
        return np.array([self.pos[0], self.pos[1], vx, vy])


class TrafficSim:
    # IDM parameters
    A_MAX = 1.5          # max accel (m/s^2)
    B_COMF = 2.0         # comfortable decel
    T_HEAD = 1.5         # safe time headway (s)
    S0 = 4.0             # minimum gap (m)
    L_VEH = 5.0          # effective vehicle length (m)

    def __init__(self, net, rng: np.random.Generator):
        self.net = net
        self.rng = rng
        self.vehicles: list[Vehicle] = []
        self._next_id = 0

    def spawn(self, lane, s0, v0, vdes):
        v = Vehicle(self._next_id, self.net, lane, s0, v0, vdes)
        self._next_id += 1
        self.vehicles.append(v)
        return v

    def _leader_gap(self, veh) -> float:
        """Arc-length gap (bumper-to-bumper) to nearest leader on same lane."""
        gap = np.inf
        for o in self.vehicles:
            if o is veh or o.lane.id != veh.lane.id:
                continue
            ds = o.s - veh.s
            if ds > 0:
                gap = min(gap, ds)
        return gap - self.L_VEH

    def _idm_accel(self, veh) -> float:
        s_gap = self._leader_gap(veh)
        free = self.A_MAX * (1.0 - (veh.v / max(veh.vdes, 1e-3)) ** 4)
        if not np.isfinite(s_gap):
            return free
        s_gap = max(s_gap, 0.1)
        # approach rate uses own speed as a conservative proxy for closing speed
        s_star = self.S0 + veh.v * self.T_HEAD + \
            (veh.v * veh.v) / (2.0 * np.sqrt(self.A_MAX * self.B_COMF))
        return free - self.A_MAX * (s_star / s_gap) ** 2

    def step(self, dt: float):
        for veh in self.vehicles:
            acc = np.clip(self._idm_accel(veh), -6.0, self.A_MAX)
            veh.v = max(0.0, veh.v + acc * dt)
            veh.s += veh.v * dt
            # advance onto a successor lane (or loop) when running off the end
            if veh.s > veh.lane.length:
                succ = veh.lane.successors
                if succ:
                    nxt = self.net.lanes[self.rng.choice(succ)]
                    veh.s -= veh.lane.length
                    veh.lane = nxt
                else:
                    veh.s = veh.lane.length
            veh.pos = veh.lane.point(veh.s)
            veh.heading = veh.lane.heading(veh.s)
