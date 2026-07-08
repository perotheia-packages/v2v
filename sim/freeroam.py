"""Free-roaming off-road beacon simulator + rigidity-based SLAM trust analysis.

No roads/lanes: agents move as a correlated random walk in an open 2D box,
capped at 20 m/s, with a configurable fraction held STATIONARY (parked/idle ->
zero odometry, which directly stresses SLAM's heading-odometry constraint).
Emits a SimLog-compatible object so the existing TopologyEstimator + metrics
consume it unchanged.

Two questions:
  1. confirm the short window holds off-road, across density;
  2. find the practical SLAM radius -- where local *graph rigidity* (Laman-style
     edge sufficiency) makes a node's topology trustworthy, vs. far nodes that
     are only presence-detected and cannot be resolved.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mesh_topo.beacons import Beacon, NeighborObs, EIDManager
from mesh_topo.radio import RadioModel


MAX_SPEED = 20.0


@dataclass
class FreeLog:
    times: list = field(default_factory=list)
    beacons: list = field(default_factory=list)
    ground_truth: list = field(default_factory=list)   # list[dict id->state]
    airtime_util: float = 0.0


def simulate_freeroam(n_agents=14, box=1500.0, duration_s=120.0, dt=0.5,
                      beacon_dt=1.0, k_neighbors=6, stationary_frac=0.25,
                      shadow=1.0, fading=0.5, turn_sigma=0.25, seed=4):
    """Correlated-random-walk agents in a `box` x `box` open area.

    A `stationary_frac` of agents never move (zero odometry). Returns a FreeLog.
    """
    rng = np.random.default_rng(seed)
    radio = RadioModel(rng=rng)
    radio.shadow_sigma = shadow
    radio.fading_sigma = fading
    eids = EIDManager(1e9, rng)

    pos = rng.uniform(0, box, size=(n_agents, 2))
    heading = rng.uniform(0, 2 * np.pi, size=n_agents)
    speed = rng.uniform(6.0, MAX_SPEED, size=n_agents)
    stationary = np.zeros(n_agents, dtype=bool)
    n_stat = int(round(stationary_frac * n_agents))
    stationary[rng.choice(n_agents, n_stat, replace=False)] = True
    speed[stationary] = 0.0

    log = FreeLog()
    shadow_cache, shadow_t = {}, -1e9

    def link_shadow(i, j, t):
        nonlocal shadow_t
        if t - shadow_t >= 5.0:
            shadow_cache.clear(); shadow_t = t
        key = (min(i, j), max(i, j))
        if key not in shadow_cache:
            shadow_cache[key] = rng.normal(0.0, radio.shadow_sigma)
        return shadow_cache[key]

    t = 0.0
    next_beacon = 0.0
    while t <= duration_s + 1e-9:
        if t + 1e-9 >= next_beacon:
            # emit beacons: i hears j by RSSI, keep strongest K
            heard = {i: [] for i in range(n_agents)}
            for i in range(n_agents):
                for j in range(n_agents):
                    if i == j:
                        continue
                    d = float(np.linalg.norm(pos[i] - pos[j]))
                    r = radio.sample_rssi(d, shadow=link_shadow(i, j, t))
                    if r is not None:
                        heard[i].append((j, r))
            frame = []
            for i in range(n_agents):
                obs = sorted(heard[i], key=lambda x: -x[1])[:k_neighbors]
                nbrs = [NeighborObs(eids.eid_for(j, t), rr) for j, rr in obs]
                frame.append(Beacon(
                    t=t, eid=eids.eid_for(i, t), seq=eids.next_seq(i),
                    heading_deg=float(np.degrees(heading[i])) % 360.0,
                    speed_mps=float(speed[i]), neighbors=nbrs, true_id=i))
            log.times.append(t)
            log.beacons.append(frame)
            log.ground_truth.append(
                {i: np.array([pos[i, 0], pos[i, 1],
                              np.cos(heading[i]) * speed[i],
                              np.sin(heading[i]) * speed[i]])
                 for i in range(n_agents)})
            next_beacon += beacon_dt

        # correlated random-walk step (movers only), reflect at the box edge
        move = ~stationary
        heading[move] += rng.normal(0, turn_sigma, size=move.sum())
        speed[move] = np.clip(speed[move] + rng.normal(0, 1.0, size=move.sum()),
                              3.0, MAX_SPEED)
        vel = np.stack([np.cos(heading), np.sin(heading)], axis=1) * speed[:, None]
        vel[stationary] = 0.0
        pos = pos + vel * dt
        for ax in (0, 1):
            lo = pos[:, ax] < 0
            hi = pos[:, ax] > box
            pos[lo, ax] = -pos[lo, ax]
            pos[hi, ax] = 2 * box - pos[hi, ax]
            heading[lo | hi] = np.pi - heading[lo | hi]
        t += dt
    return log, stationary
