"""Fast, focused SLAM sweep. The expensive full grid was killing wall-clock, so
this tests only the axis the analysis says is decisive per scenario:

  * grid          -> K (observation-graph rigidity) x window   [breakthrough?]
  * intersection  -> window (stationarity) at high SNR         [already 5m/0.96]
  * highway       -> window                                    [already 1.00]

at high SNR (1.0/0.5 dB) with SLAM's tuned sigma (4.5). One seed, prints each
result as it lands so it is never a black box. Usage: python tune_sweep.py grid
"""
from __future__ import annotations
import sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")

from mesh_topo.roads import RoadNetwork
from mesh_topo.simulator import Simulator, SimConfig
from mesh_topo.estimator.estimator import TopologyEstimator, EstConfig
from mesh_topo.estimator.metrics import (track_true_map, eval_topology,
                                         largest_component)

NET = {
    "intersection": lambda: RoadNetwork.intersection(arm=450),
    "highway": lambda: RoadNetwork.straight_highway(n_lanes=3, length=2500),
    "grid": lambda: RoadNetwork.grid(blocks=2, block=300),
}
# (k, window) pairs to try per scenario
PLAN = {
    "grid": [(8, 12), (10, 12), (12, 12), (10, 16), (12, 16), (12, 18)],
    "intersection": [(6, 10), (6, 12), (6, 14), (8, 12)],
    "highway": [(6, 10), (6, 12), (6, 14), (4, 12)],
}


def sim_log(net_fn, k, seed=4, shadow=1.0, fading=0.5, duration=120):
    cfg = SimConfig(n_vehicles=14, duration_s=duration, seed=seed, k_neighbors=k)
    s = Simulator(net_fn(), cfg)
    s.radio.shadow_sigma = shadow
    s.radio.fading_sigma = fading
    return s.run()


def score(log, window, sigma_rssi=4.5, huber=6.0):
    end = max(range(window, len(log.times)),
              key=lambda i: len(log.ground_truth[i]))
    fr = log.beacons[end - window:end + 1]
    tm = log.times[end - window:end + 1]
    res = TopologyEstimator(EstConfig(sigma_rssi=sigma_rssi,
                                      huber_delta=huber)).estimate(fr, tm)
    tt = track_true_map(fr, res["assoc"])
    comp, _ = largest_component(fr, res["assoc"], min_obs=3)
    est = {tt[t]: p for t, p in res["positions"].items()
           if t in tt and t in comp}
    gt = {tid: s[:2] for tid, s in log.ground_truth[end].items()}
    return eval_topology(est, gt)


def main():
    scen = sys.argv[1] if len(sys.argv) > 1 else "grid"
    plan = PLAN[scen]
    print(f"=== SLAM sweep: {scen} (high SNR 1.0/0.5dB, sigma=4.5, seed=4) ===",
          flush=True)
    print(f"{'k':>3} {'win':>4} {'nbr@3':>6} {'RMSE':>8} {'N':>3}", flush=True)
    rows = []
    cache = {}
    for k, win in plan:
        if k not in cache:
            cache[k] = sim_log(NET[scen], k)
        t0 = time.time()
        m = score(cache[k], win)
        rows.append((m["neighbor_overlap"], m["rmse_rigid"], k, win, m["n"]))
        print(f"{k:>3} {win:>4} {m['neighbor_overlap']:6.3f} "
              f"{m['rmse_rigid']:8.1f} {m['n']:>3}   ({time.time()-t0:.0f}s)",
              flush=True)
    rows.sort(key=lambda r: (-r[0], r[1]))
    b = rows[0]
    print(f"\nBEST {scen}: nbr@3={b[0]:.3f} rmse={b[1]:.1f} k={b[2]} win={b[3]}",
          flush=True)


if __name__ == "__main__":
    main()
