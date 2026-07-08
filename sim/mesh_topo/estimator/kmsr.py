"""KMSR + Particle-Filter estimators adapted to the mesh_topo interface.

These are the `respawn/` engines (Kinematic Mass-Spring Relaxation and a
decentralised Particle Filter) re-expressed so they consume the SAME inputs as
the factor-graph `TopologyEstimator` -- a window of mesh_topo `Beacon`s plus an
`assoc` (eid->track) mapping from the shared TrackManager -- and return the SAME
output dict shape (`positions`, `velocities`, `assoc`, `present`). This lets the
common runner compare all three methods on one beacon stream.

Both engines work over persistent *tracks* (not raw rotating EIDs), so they
benefit from the same association layer as the factor graph; with rotation off
that is just the identity.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .association import TrackManager


def _beacon_vel(b):
    h = np.radians(b.heading_deg)
    return b.speed_mps * np.array([np.cos(h), np.sin(h)])


def _rssi_to_dist(rssi, A, n):
    return 10.0 ** ((A - rssi) / (10.0 * n))


# ----------------------------------------------------------------------- #
# shared front-end: window of beacons -> per-track kinematics + range edges
# ----------------------------------------------------------------------- #
def _associate(frames, times, tracker):
    assoc, present, kin = [], {}, {}
    for f, (t, fr) in enumerate(zip(times, frames)):
        m = tracker.update(t, fr)
        assoc.append(m)
        for b in fr:
            tr = m[b.eid]
            kin[(tr, f)] = (_beacon_vel(b), b)
            present.setdefault(tr, []).append(f)
    return assoc, present, kin


def _window_edges(frames, assoc, A, n, sigma_db=4.5):
    """Range edges (ti, tj, dist, rssi, sigma_d) aggregated over the window.

    Gaussian range model. RSSI noise is ~Gaussian in dB (log-normal shadowing +
    fading), so each RSSI sample maps to a distance with a *multiplicative*
    error: for d = 10^((A-rssi)/(10n)), a dB error delta gives
        sigma_d ~= d * ln(10)/(10 n) * sigma_db.
    We convert every sample to a distance, then combine the per-pair samples by
    inverse-variance (Gaussian) fusion -- the ML estimate of the range under
    that noise model -- and return the fused distance together with its sigma so
    the relaxation/likelihood can weight each edge by its actual precision
    instead of treating all edges equally.
    """
    from collections import defaultdict
    acc = defaultdict(list)
    for fr, m in zip(frames, assoc):
        for b in fr:
            ti = m.get(b.eid)
            if ti is None:
                continue
            for ob in b.neighbors:
                tj = m.get(ob.neighbor_eid)
                if tj is None or tj == ti:
                    continue
                acc[(ti, tj)].append(ob.rssi)
    k = np.log(10.0) / (10.0 * n)          # d-sensitivity per dB
    edges = []
    for (ti, tj), rssis in acc.items():
        d = np.array([_rssi_to_dist(r, A, n) for r in rssis])
        sd = np.maximum(d * k * sigma_db, 1.0)      # per-sample range sigma
        w = 1.0 / (sd * sd)
        d_fused = float((w * d).sum() / w.sum())     # inverse-variance mean
        s_fused = float(np.sqrt(1.0 / w.sum()))      # fused sigma
        rssi = float(np.median(rssis))
        edges.append((ti, tj, d_fused, rssi, s_fused))
    return edges


@dataclass
class KMSRConfig:
    A: float = -40.0
    n: float = 2.8
    sigma_db: float = 4.5            # radio dB noise -> Gaussian range sigma
    iterations: int = 60
    lr: float = 0.05
    kin_gain: float = 0.05


class KMSREstimator:
    """Method B': Kinematic Mass-Spring Relaxation over the observation window.

    Warm-started across windows by persisting per-track relative coordinates,
    exactly like the original respawn engine, but keyed by persistent track id.
    """

    def __init__(self, cfg: KMSRConfig | None = None,
                 tracker: TrackManager | None = None):
        self.cfg = cfg or KMSRConfig()
        self.tracker = tracker or TrackManager()
        self._hist: dict[int, np.ndarray] = {}

    def estimate(self, frames, times):
        cfg = self.cfg
        assoc, present, kin = _associate(frames, times, self.tracker)
        edges = _window_edges(frames, assoc, cfg.A, cfg.n, sigma_db=cfg.sigma_db)
        tracks = sorted(present)
        idx = {tr: i for i, tr in enumerate(tracks)}
        N = len(tracks)
        if N < 2:
            return {"positions": {}, "velocities": {}, "assoc": assoc,
                    "present": present}

        rng = np.random.default_rng(0)
        X = np.zeros((N, 2))
        for tr in tracks:
            X[idx[tr]] = self._hist.get(tr, rng.uniform(-50, 50, size=2))

        # spring edges weighted by the Gaussian range precision (1/sigma_d^2):
        # sharp (close, low-noise) edges pull harder than fuzzy far ones.
        E = []
        for ti, tj, d, _rssi, sd in edges:
            if ti in idx and tj in idx:
                w = 1.0 / (sd * sd + 1e-3)
                E.append((idx[ti], idx[tj], d, w))

        # per-track last-frame velocity (kinematic guidance)
        vel = np.zeros((N, 2))
        for tr in tracks:
            lf = present[tr][-1]
            vel[idx[tr]] = kin[(tr, lf)][0]

        # incident weight per node -> normalise the pull so the update is a
        # weighted average (stable for any weight magnitude; the inverse-
        # variance weights can be large for sharp edges and would otherwise make
        # explicit Euler diverge over many iterations / long chains).
        wsum = np.zeros(N)
        for u, v, _d, w in E:
            wsum[u] += w
            wsum[v] += w
        wsum = np.maximum(wsum, 1e-9)

        for _ in range(cfg.iterations):
            F = np.zeros_like(X)
            for u, v, d, w in E:
                diff = X[u] - X[v]
                dc = np.linalg.norm(diff) + 1e-6
                fvec = (diff / dc) * (w * (dc - d))
                F[u] -= fvec
                F[v] += fvec
            F /= wsum[:, None]              # weighted-average force per node
            F += cfg.kin_gain * vel
            step = cfg.lr * F
            # clamp the per-iteration displacement to keep the relaxation stable
            mag = np.linalg.norm(step, axis=1, keepdims=True)
            step = np.where(mag > 20.0, step * (20.0 / mag), step)
            X += step

        positions, velocities = {}, {}
        for tr in tracks:
            self._hist[tr] = X[idx[tr]]
            positions[tr] = X[idx[tr]].copy()
            velocities[tr] = vel[idx[tr]].copy()
        return {"positions": positions, "velocities": velocities,
                "assoc": assoc, "present": present}


@dataclass
class PFConfig:
    A: float = -40.0
    n: float = 2.8
    sigma_db: float = 4.5            # radio dB noise -> Gaussian range sigma
    num_particles: int = 120
    iterations: int = 1             # measurement-update / resample passes
    motion_sigma: float = 2.5


class ParticleFilterEstimator:
    """Method A: decentralised particle filter, per-track relative position.

    Each track carries a particle cloud of its position relative to the local
    origin; RSSI-derived ranges to neighbours weight particles by how well the
    particle's distance-to-origin matches. Kept faithful to the respawn engine,
    re-keyed onto persistent tracks and warm-started across windows.
    """

    def __init__(self, cfg: PFConfig | None = None,
                 tracker: TrackManager | None = None):
        self.cfg = cfg or PFConfig()
        self.tracker = tracker or TrackManager()
        self._parts: dict[int, np.ndarray] = {}
        self._rng = np.random.default_rng(0)

    def estimate(self, frames, times):
        cfg = self.cfg
        assoc, present, kin = _associate(frames, times, self.tracker)
        edges = _window_edges(frames, assoc, cfg.A, cfg.n, sigma_db=cfg.sigma_db)
        # neighbour ranges per track on the last frame: (distance, Gaussian sigma)
        nbr = {}
        for ti, _tj, d, _rssi, sd in edges:
            nbr.setdefault(ti, []).append((d, sd))

        tracks = sorted(present)
        positions, velocities = {}, {}
        rng = self._rng
        for tr in tracks:
            lf = present[tr][-1]
            v = kin[(tr, lf)][0]
            dx = v * (times[-1] - times[-2]) if len(times) > 1 else v * 0.0

            P = self._parts.get(tr)
            if P is None:
                P = rng.uniform(-100, 100, size=(cfg.num_particles, 2))
            else:
                P = P + dx + rng.normal(0, cfg.motion_sigma,
                                        size=(cfg.num_particles, 2))

            # repeated measurement-update / resample passes (cfg.iterations):
            # each pass weights particles by a Gaussian range likelihood whose
            # sigma is the model-derived range noise, then resamples + jitters.
            for it in range(max(cfg.iterations, 1)):
                w = np.ones(cfg.num_particles)
                for d, sd in nbr.get(tr, []):
                    pd = np.linalg.norm(P, axis=1)
                    w *= np.exp(-0.5 * ((pd - d) / max(sd, 1.0)) ** 2) + 1e-9
                s = w.sum()
                w = (w / s) if s > 0 else np.full(cfg.num_particles,
                                                  1.0 / cfg.num_particles)
                w = w / w.sum()   # guard residual fp drift for rng.choice
                P = P[rng.choice(cfg.num_particles, cfg.num_particles, p=w)]
                if it < cfg.iterations - 1:      # jitter between passes
                    P = P + rng.normal(0, cfg.motion_sigma * 0.5,
                                       size=(cfg.num_particles, 2))

            self._parts[tr] = P
            positions[tr] = P.mean(axis=0)
            velocities[tr] = v
        return {"positions": positions, "velocities": velocities,
                "assoc": assoc, "present": present}
