"""Animated dashboard for the common runner (`run_common.py --live`).

Steps the mesh_topo simulator in real time, maintains a sliding beacon window,
runs every selected estimator on it each tick, and draws:

  * left  : ground-truth positions + observation graph
  * right : Umeyama-aligned estimates from each method over ground truth
  * bottom: rolling RMSE and neighbour-overlap per method

It reuses the exact same estimator + metric code paths as the headless runner,
so the live view and the saved figures cannot disagree.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from mesh_topo.roads import RoadNetwork
from mesh_topo.simulator import Simulator, SimConfig
from mesh_topo.estimator.estimator import TopologyEstimator, EstConfig
from mesh_topo.estimator.kmsr import KMSREstimator, ParticleFilterEstimator
from mesh_topo.estimator.metrics import (umeyama, track_true_map, eval_topology,
                                         largest_component)

_FACTORY = {
    "factorgraph": ("Factor Graph", "tab:orange", lambda: TopologyEstimator(EstConfig())),
    "kmsr": ("KMSR", "tab:green", lambda: KMSREstimator()),
    "pf": ("Particle Filter", "tab:purple", lambda: ParticleFilterEstimator()),
}

_NET = {
    "intersection": lambda: RoadNetwork.intersection(arm=450),
    "highway": lambda: RoadNetwork.straight_highway(n_lanes=3, length=2500),
    "grid": lambda: RoadNetwork.grid(blocks=2, block=300),
}


def _align(est_by_true, gt_by_true):
    common = [k for k in est_by_true if k in gt_by_true]
    if len(common) < 2:
        return common, {}
    E = np.array([est_by_true[k] for k in common])
    G = np.array([gt_by_true[k] for k in common])
    s, R, t = umeyama(E, G, with_scale=False)
    Ea = (s * (R @ E.T).T) + t
    return common, {k: Ea[i] for i, k in enumerate(common)}


def run_dashboard(methods, scenario="intersection", n_vehicles=14, seed=4,
                  window=22, k_neighbors=6):
    cfg = SimConfig(n_vehicles=n_vehicles, duration_s=1e9, seed=seed,
                    k_neighbors=k_neighbors)
    sim = Simulator(_NET[scenario](), cfg)
    sim._spawn_initial()

    # fresh estimator instances (stateful: warm-start + association)
    estimators = {m: _FACTORY[m][2]() for m in methods}
    win_frames: deque = deque(maxlen=window + 1)
    win_times: deque = deque(maxlen=window + 1)
    # each entry is (t, value) so x and y always align
    hist = {m: deque(maxlen=80) for m in methods}
    nbr_hist = {m: deque(maxlen=80) for m in methods}
    state = {"t": 0.0, "next_beacon": 0.0, "frame": 0}

    fig = plt.figure(figsize=(15, 8))
    fig.suptitle(f"Common topology dashboard — {scenario}", fontweight="bold")
    ax_gt = plt.subplot2grid((3, 4), (0, 0), colspan=2, rowspan=2)
    ax_est = plt.subplot2grid((3, 4), (0, 2), colspan=2, rowspan=2)
    ax_rmse = plt.subplot2grid((3, 4), (2, 0), colspan=2)
    ax_nbr = plt.subplot2grid((3, 4), (2, 2), colspan=2)

    def update(_):
        cfgL = sim.cfg
        # advance physics until the next beacon instant
        sim.sim.step(cfgL.dt_phys)
        state["t"] += cfgL.dt_phys
        while len(sim.sim.vehicles) < cfgL.n_vehicles:
            lane = sim.rng.choice(list(sim.net.lanes.values()))
            vdes = sim.rng.uniform(*cfgL.desired_speed)
            sim.sim.spawn(lane, sim.rng.uniform(0, 20.0), vdes * 0.9, vdes)
        if state["t"] + 1e-9 < state["next_beacon"]:
            return
        state["next_beacon"] += cfgL.beacon_interval_s

        t = state["t"]
        beacons = sim._emit_beacons(t)
        gt = {v.id: v.state[:2] for v in sim.sim.vehicles}
        win_frames.append(beacons)
        win_times.append(t)

        frames = list(win_frames)
        times = list(win_times)

        ax_gt.clear(); ax_est.clear()
        # ground truth + observation graph
        P = np.array(list(gt.values()))
        idmap = {vid: i for i, vid in enumerate(gt)}
        for b in beacons:
            if b.true_id not in idmap:
                continue
            for ob in b.neighbors:
                # map neighbour eid back to a true id for plotting only
                tj = next((bb.true_id for bb in beacons if bb.eid == ob.neighbor_eid),
                          None)
                if tj in idmap:
                    a, c = idmap[b.true_id], idmap[tj]
                    ax_gt.plot([P[a, 0], P[c, 0]], [P[a, 1], P[c, 1]],
                               color="0.8", lw=0.6, zorder=1)
        ax_gt.scatter(P[:, 0], P[:, 1], s=55, c="tab:blue", edgecolor="k", zorder=3)
        ax_gt.set_title("Ground truth + observation graph")
        ax_gt.set_aspect("equal", "datalim"); ax_gt.grid(alpha=0.2)

        ax_est.scatter(P[:, 0], P[:, 1], s=55, c="tab:blue", edgecolor="k",
                       label="ground truth", zorder=3)
        if len(frames) >= 3:
            for m in methods:
                res = estimators[m].estimate(frames, times)
                tt = track_true_map(frames, res["assoc"])
                comp, _ = largest_component(frames, res["assoc"], min_obs=3)
                est = {tt[tr]: p for tr, p in res["positions"].items()
                       if tr in tt and tr in comp}
                common, Ea = _align(est, gt)
                met = eval_topology(est, gt)
                if np.isfinite(met["rmse_rigid"]):
                    hist[m].append((t, met["rmse_rigid"]))
                if np.isfinite(met["neighbor_overlap"]):
                    nbr_hist[m].append((t, met["neighbor_overlap"]))
                if Ea:
                    ex = np.array([Ea[k] for k in common])
                    ax_est.scatter(ex[:, 0], ex[:, 1], s=35,
                                   c=_FACTORY[m][1], marker="^",
                                   edgecolor="k", label=_FACTORY[m][0], zorder=4)
        ax_est.set_title("Aligned estimates per method")
        ax_est.set_aspect("equal", "datalim"); ax_est.grid(alpha=0.2)
        ax_est.legend(loc="upper right", fontsize=8)

        ax_rmse.clear(); ax_nbr.clear()
        for m in methods:
            if hist[m]:
                ts, vs = zip(*hist[m])
                ax_rmse.plot(ts, vs, color=_FACTORY[m][1], label=_FACTORY[m][0])
            if nbr_hist[m]:
                ts, vs = zip(*nbr_hist[m])
                ax_nbr.plot(ts, vs, color=_FACTORY[m][1])
        ax_rmse.set_title("Rigid RMSE (m)"); ax_rmse.grid(alpha=0.3)
        if any(hist[m] for m in methods):
            ax_rmse.legend(fontsize=7)
        ax_nbr.set_title("Neighbour overlap@3"); ax_nbr.set_ylim(0, 1.05)
        ax_nbr.grid(alpha=0.3)
        fig.canvas.draw_idle()

    ani = animation.FuncAnimation(fig, update, interval=120, cache_frame_data=False)
    plt.tight_layout()
    plt.show()
    return ani
