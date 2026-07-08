"""Top-level simulator: turns a scenario into a stream of anonymous beacons
plus a parallel ground-truth log (used ONLY for evaluation).

Also accounts LoRa airtime so the channel-utilisation sanity check is part of
the pipeline, not an afterthought -- airtime is the likely binding constraint
on beacon rate.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .beacons import Beacon, EIDManager, NeighborObs
from .radio import RadioModel
from .roads import RoadNetwork
from .vehicles import TrafficSim


# ---------------------------------------------------------------------- #
# LoRa airtime (Semtech formula)
# ---------------------------------------------------------------------- #
def lora_airtime_s(payload_bytes: int, sf: int = 9, bw_hz: float = 125_000,
                   cr: int = 1, preamble: int = 8, explicit_header: bool = True,
                   crc: bool = True) -> float:
    t_sym = (2 ** sf) / bw_hz
    de = 1 if (bw_hz == 125_000 and sf >= 11) else 0
    ih = 0 if explicit_header else 1
    num = 8 * payload_bytes - 4 * sf + 28 + 16 * (1 if crc else 0) - 20 * ih
    den = 4 * (sf - 2 * de)
    payload_sym = 8 + max(int(np.ceil(num / den)) * (cr + 4), 0)
    t_preamble = (preamble + 4.25) * t_sym
    return t_preamble + payload_sym * t_sym


def beacon_payload_bytes(k_neighbors: int) -> int:
    # eid(4)+seq(2)+heading(2)+speed(2) + K*(neighbor_eid 4 + rssi 2) + ~6 framing
    return 10 + k_neighbors * 6 + 6


@dataclass
class SimConfig:
    n_vehicles: int = 15
    duration_s: float = 120.0
    dt_phys: float = 0.5
    beacon_interval_s: float = 1.0
    k_neighbors: int = 6
    eid_rotation_s: float = 1e9      # effectively off by default
    maintain_population: bool = True # respawn despawned vehicles
    desired_speed: tuple = (22.0, 30.0)
    shadow_corr_s: float = 5.0       # how long per-link shadowing stays fixed
    sf: int = 9
    bw_hz: float = 125_000
    seed: int = 0


@dataclass
class SimLog:
    times: list = field(default_factory=list)        # beacon timestamps
    beacons: list = field(default_factory=list)       # list[list[Beacon]]
    ground_truth: list = field(default_factory=list)  # list[dict tid->state]
    eid_of: list = field(default_factory=list)        # list[dict tid->eid]
    config: SimConfig = None
    airtime_util: float = 0.0                          # mean channel utilisation


class Simulator:
    def __init__(self, net: RoadNetwork, cfg: SimConfig):
        self.net = net
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.radio = RadioModel(rng=self.rng)
        self.sim = TrafficSim(net, self.rng)
        self.eids = EIDManager(cfg.eid_rotation_s, self.rng)
        self._shadow: dict[tuple, float] = {}
        self._shadow_t = -1e9

    def _spawn_initial(self):
        lanes = list(self.net.lanes.values())
        for _ in range(self.cfg.n_vehicles):
            lane = self.rng.choice(lanes)
            s0 = self.rng.uniform(0, max(lane.length * 0.6, 1.0))
            vdes = self.rng.uniform(*self.cfg.desired_speed)
            self.sim.spawn(lane, s0, vdes * 0.9, vdes)

    def _link_shadow(self, a: int, b: int, t: float) -> float:
        if t - self._shadow_t >= self.cfg.shadow_corr_s:
            self._shadow.clear()
            self._shadow_t = t
        key = (min(a, b), max(a, b))
        if key not in self._shadow:
            self._shadow[key] = self.rng.normal(0.0, self.radio.shadow_sigma)
        return self._shadow[key]

    def _emit_beacons(self, t: float) -> list[Beacon]:
        vs = self.sim.vehicles
        n = len(vs)
        pos = np.array([v.pos for v in vs]) if n else np.zeros((0, 2))
        # measured RSSI: i hears j
        heard = {i: [] for i in range(n)}
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                d = float(np.linalg.norm(pos[i] - pos[j]))
                sh = self._link_shadow(vs[i].id, vs[j].id, t)
                rssi = self.radio.sample_rssi(d, shadow=sh)
                if rssi is not None:
                    heard[i].append((j, rssi))
        beacons = []
        for i in range(n):
            obs = sorted(heard[i], key=lambda x: -x[1])[: self.cfg.k_neighbors]
            nbrs = [NeighborObs(self.eids.eid_for(vs[j].id, t), r) for j, r in obs]
            b = Beacon(
                t=t,
                eid=self.eids.eid_for(vs[i].id, t),
                seq=self.eids.next_seq(vs[i].id),
                heading_deg=float(np.degrees(vs[i].heading)) % 360.0,
                speed_mps=float(vs[i].v),
                neighbors=nbrs,
                true_id=vs[i].id,
            )
            beacons.append(b)
        return beacons

    def run(self) -> SimLog:
        cfg = self.cfg
        self._spawn_initial()
        log = SimLog(config=cfg)
        t = 0.0
        next_beacon = 0.0
        busy = 0.0
        air = lora_airtime_s(beacon_payload_bytes(cfg.k_neighbors),
                             sf=cfg.sf, bw_hz=cfg.bw_hz)
        while t <= cfg.duration_s + 1e-9:
            if t + 1e-9 >= next_beacon:
                beacons = self._emit_beacons(t)
                log.times.append(t)
                log.beacons.append(beacons)
                log.ground_truth.append({v.id: v.state for v in self.sim.vehicles})
                log.eid_of.append({v.id: self.eids.eid_for(v.id, t)
                                   for v in self.sim.vehicles})
                busy += air * len(beacons)
                next_beacon += cfg.beacon_interval_s
            self.sim.step(cfg.dt_phys)
            if cfg.maintain_population:
                while len(self.sim.vehicles) < cfg.n_vehicles:
                    lane = self.rng.choice(list(self.net.lanes.values()))
                    vdes = self.rng.uniform(*cfg.desired_speed)
                    self.sim.spawn(lane, self.rng.uniform(0, 20.0),
                                   vdes * 0.9, vdes)
            t += cfg.dt_phys
        span = max(cfg.duration_s, 1e-9)
        log.airtime_util = busy / span
        return log
