"""Relative-topology estimator over a sliding window of beacons.

Pipeline:  beacons -> association (tracks) -> factor graph -> LM solve.
Output is a set of 2D positions in a shared LOCAL frame (no global coords).
Global rotation is pinned by shared-frame heading odometry; translation by a
single anchor prior. A GLOBAL reflection of the whole constellation is resolved
by picking whichever mirror has the lower range residual (_resolve_reflection).

KNOWN LIMITATION -- residual mirroring: a *local* reflection (a weakly-
constrained sub-group folded relative to the rest) is NOT resolvable from
range + heading/speed odometry. This was established empirically and is a
fundamental property of range-only data, not a tunable bug: the chirality
observable is at the information floor regardless of window length, so no
reweighting / Bayesian accumulation of the existing signals helps. Breaking it
requires a NEW measurement (angle-of-arrival). See the C++ HANDOFF doc.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .association import TrackManager
from .factors import OdometryFactor, PriorFactor, RangeRSSIFactor
from .graph import FactorGraph


@dataclass
class EstConfig:
    A: float = -40.0
    n: float = 2.8
    sigma_rssi: float = 4.5
    sigma_odom: float = 1.5          # per-step odometry trust (m)
    anchor_sigma: float = 0.5
    weak_prior_sigma: float = 1e3    # keeps isolated nodes numerically sane
    huber_delta: float = 6.0


def _beacon_vel(b):
    h = np.radians(b.heading_deg)
    return b.speed_mps * np.array([np.cos(h), np.sin(h)])


class TopologyEstimator:
    def __init__(self, cfg: EstConfig | None = None, tracker: TrackManager | None = None):
        self.cfg = cfg or EstConfig()
        self.tracker = tracker or TrackManager()

    def estimate(self, frames, times):
        """frames: list[list[Beacon]], times: list[float]  (one window)."""
        cfg = self.cfg
        F = len(frames)
        # 1) association: per-frame eid->track ; collect kinematics
        assoc = []
        kin = {}            # (track, f) -> (vel, beacon)
        present = {}        # track -> sorted list of frame indices
        for f, (t, fr) in enumerate(zip(times, frames)):
            m = self.tracker.update(t, fr)
            assoc.append(m)
            for b in fr:
                tr = m[b.eid]
                kin[(tr, f)] = (_beacon_vel(b), b)
                present.setdefault(tr, []).append(f)

        # 2) robust initial offsets (reduced odometry-shape parameterization)
        shape = self._odom_shapes(present, kin, times)
        range_obs = self._collect_ranges(frames, assoc, present)
        offsets, off_cost = self._solve_offsets(present, shape, range_obs)

        # 2b) resolve the global reflection (chirality) ambiguity. The range cost
        #     is reflection-invariant (it only sees pairwise distances), so the
        #     offset solve can settle in the mirror basin. We pick whichever of
        #     {layout, anchor-mirror} has the lower range residual. NOTE: this
        #     only resolves a *global* flip; residual LOCAL mirroring is a
        #     fundamental limit of range-only data (see HANDOFF / repo notes).
        offsets = self._resolve_reflection(present, shape, offsets, range_obs)

        # 3) build full per-frame factor graph
        g = FactorGraph()
        for tr, fs in present.items():
            for f in fs:
                init = offsets[tr] + shape[tr][f]
                g.add_variable((tr, f), init)
                g.add_factor(PriorFactor((tr, f), init, sigma=cfg.weak_prior_sigma))

        # odometry chain factors
        for tr, fs in present.items():
            for a, b in zip(fs[:-1], fs[1:]):
                dt = times[b] - times[a]
                v = 0.5 * (kin[(tr, a)][0] + kin[(tr, b)][0])
                g.add_factor(OdometryFactor((tr, a), (tr, b), v * dt,
                                            sigma=cfg.sigma_odom * max(dt, 1.0)))

        # RSSI range factors (directed; mutual obs -> two factors, stronger)
        for f, (fr, m) in enumerate(zip(frames, assoc)):
            for b in fr:
                ti = m[b.eid]
                for ob in b.neighbors:
                    if ob.neighbor_eid not in m:
                        continue
                    tj = m[ob.neighbor_eid]
                    if ti == tj or (ti, f) not in kin or (tj, f) not in kin:
                        continue
                    g.add_factor(RangeRSSIFactor((ti, f), (tj, f), ob.rssi,
                                                 A=cfg.A, n=cfg.n,
                                                 sigma_rssi=cfg.sigma_rssi))

        # anchor: pin the most-observed track's first frame to origin
        anchor = max(present, key=lambda k: len(present[k]))
        af = present[anchor][0]
        g.add_factor(PriorFactor((anchor, af), (0.0, 0.0), sigma=cfg.anchor_sigma))

        # 4) solve, then guard: keep the offset-init solution if the full
        #    per-frame refinement actually increased the range residual.
        sol, cost = g.solve(huber_delta=cfg.huber_delta)

        def range_cost(pos_at):
            c = 0.0
            for ti, tj, f, rssi in range_obs:
                d = max(np.linalg.norm(pos_at(ti, f) - pos_at(tj, f)), 1.0)
                r = (cfg.A - 10 * cfg.n * np.log10(d) - rssi) / cfg.sigma_rssi
                c += min(r * r, cfg.huber_delta ** 2)
            return c

        full_pos = lambda tr, f: sol[(tr, f)]
        init_pos = lambda tr, f: offsets[tr] + shape[tr][f]
        if range_cost(full_pos) > range_cost(init_pos) * 1.05:
            sol = {(tr, f): offsets[tr] + shape[tr][f]
                   for tr in present for f in present[tr]}

        # 5) latest-frame positions + velocities per track
        last_pos, last_vel = {}, {}
        for tr, fs in present.items():
            lf = fs[-1]
            last_pos[tr] = sol[(tr, lf)]
            last_vel[tr] = kin[(tr, lf)][0]
        return {
            "positions": last_pos,
            "velocities": last_vel,
            "full": sol,
            "present": present,
            "assoc": assoc,
            "cost": cost,
        }

    # ---- reflection / chirality disambiguation ----------------------- #
    def _resolve_reflection(self, present, shape, offsets, range_obs):
        """Resolve the GLOBAL reflection (chirality) ambiguity.

        The range cost only sees pairwise distances, which are invariant under a
        reflection, so the offset solve can settle in either the true layout or
        its mirror with identical cost. We mirror the offsets about the anchor's
        x-axis and keep whichever of {layout, mirror} has the lower range
        residual. Any fixed mirror line works -- the leftover global rotation is
        a free gauge fixed by the odometry chain in the full solve.

        Scope/limitation: this only resolves a *global* flip of the whole
        constellation. Residual *local* mirroring (a weakly-constrained sub-group
        folded relative to the rest) is NOT recoverable from range + heading/speed
        odometry alone -- that was established empirically (see repo notes / the
        C++ HANDOFF doc). Breaking it needs a new observable (angle-of-arrival).
        """
        cfg = self.cfg
        anchor = max(present, key=lambda k: len(present[k]))
        a_off = offsets[anchor]
        mirror = {tr: np.array([offsets[tr][0],
                                2 * a_off[1] - offsets[tr][1]])
                  for tr in offsets}

        def range_cost(off):
            c = 0.0
            for ti, tj, f, rssi in range_obs:
                pi = off[ti] + shape[ti][f]
                pj = off[tj] + shape[tj][f]
                d = max(np.linalg.norm(pi - pj), 1.0)
                r = (cfg.A - 10 * cfg.n * np.log10(d) - rssi) / cfg.sigma_rssi
                c += min(r * r, cfg.huber_delta ** 2)
            return c

        return mirror if range_cost(mirror) < range_cost(offsets) else offsets

    # ---- initialization helpers -------------------------------------- #
    def _odom_shapes(self, present, kin, times):
        """shape[track][f] = integrated displacement from track's first frame."""
        shape = {}
        for tr, fs in present.items():
            s = {fs[0]: np.zeros(2)}
            for a, b in zip(fs[:-1], fs[1:]):
                dt = times[b] - times[a]
                v = 0.5 * (kin[(tr, a)][0] + kin[(tr, b)][0])
                s[b] = s[a] + v * dt
            shape[tr] = s
        return shape

    def _collect_ranges(self, frames, assoc, present):
        """list of (ti, tj, frame, rssi) for every measured neighbour edge."""
        obs = []
        for f, (fr, m) in enumerate(zip(frames, assoc)):
            for b in fr:
                ti = m[b.eid]
                for ob in b.neighbors:
                    if ob.neighbor_eid not in m:
                        continue
                    tj = m[ob.neighbor_eid]
                    if ti != tj and f in present.get(ti, []) and f in present.get(tj, []):
                        obs.append((ti, tj, f, ob.rssi))
        return obs

    def _solve_offsets(self, present, shape, range_obs):
        """Reduced Levenberg-Marquardt over one 2D offset per track.

        positions = offset + shape; orientation is pinned because shapes are
        fixed in the global frame, so this is far better conditioned than the
        full per-frame range problem. Multiple random restarts guard the residual
        non-convexity; the lowest range-cost restart wins.
        """
        cfg = self.cfg
        tracks = list(present)
        idx = {tr: i for i, tr in enumerate(tracks)}
        N = len(tracks)
        anchor = max(present, key=lambda k: len(present[k]))

        def pos(off, tr, f):
            return off[idx[tr]] + shape[tr][f]

        def cost_of(off):
            c = 0.0
            for ti, tj, f, rssi in range_obs:
                d = max(np.linalg.norm(pos(off, ti, f) - pos(off, tj, f)), 1.0)
                r = (cfg.A - 10 * cfg.n * np.log10(d) - rssi) / cfg.sigma_rssi
                c += min(r * r, (cfg.huber_delta) ** 2)   # capped (robust)
            return c

        def run(off0):
            off = off0.copy()
            lam = 1e-2
            c_cur = cost_of(off)
            for _ in range(40):
                H = np.zeros((2 * N, 2 * N)); g = np.zeros(2 * N)
                for ti, tj, f, rssi in range_obs:
                    diff = pos(off, ti, f) - pos(off, tj, f)
                    d = max(np.linalg.norm(diff), 1.0)
                    r = (cfg.A - 10 * cfg.n * np.log10(d) - rssi) / cfg.sigma_rssi
                    w = 1.0 if abs(r) <= cfg.huber_delta else np.sqrt(cfg.huber_delta / abs(r))
                    J = (-10 * cfg.n / np.log(10)) * diff / (d * d) / cfg.sigma_rssi
                    ii, jj = idx[ti], idx[tj]
                    for (a, sgn) in ((ii, 1.0), (jj, -1.0)):
                        g[2*a:2*a+2] += w * sgn * J * r
                        for (b, sgn2) in ((ii, 1.0), (jj, -1.0)):
                            H[2*a:2*a+2, 2*b:2*b+2] += (w*w) * sgn*sgn2 * np.outer(J, J)
                # translation anchor
                ai = idx[anchor]
                H[2*ai:2*ai+2, 2*ai:2*ai+2] += np.eye(2) / (cfg.anchor_sigma ** 2)
                g[2*ai:2*ai+2] += (off[ai]) / (cfg.anchor_sigma ** 2)
                improved = False
                for _ in range(8):
                    try:
                        dx = np.linalg.solve(H + lam*np.diag(np.diag(H)+1e-6), -g)
                    except np.linalg.LinAlgError:
                        lam *= 10; continue
                    cand = off + dx.reshape(N, 2)
                    c_new = cost_of(cand)
                    if c_new < c_cur:
                        off, c_cur, lam = cand, c_new, max(lam*0.5, 1e-9)
                        improved = True; break
                    lam *= 10
                if not improved:
                    break
            return off, c_cur

        best_off, best_c = None, np.inf
        rng = np.random.default_rng(0)
        spread = 120.0
        starts = [np.zeros((N, 2))]
        for _ in range(5):
            starts.append(rng.normal(0, spread, (N, 2)))
        for s0 in starts:
            s0 = s0 - s0[idx[anchor]]      # anchor at origin
            off, c = run(s0)
            if c < best_c:
                best_off, best_c = off, c
        return {tr: best_off[idx[tr]] for tr in tracks}, best_c
