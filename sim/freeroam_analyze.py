"""Density sweep + rigidity-based SLAM trust analysis for free-roaming agents.

For each density (N in a fixed box), run SLAM at the tuned short window and:
  * build the observation graph (tracks + edges from beacon neighbour obs);
  * per node, measure LOCAL rigidity = edges_in_1hop - (2*m - 3) Laman slack
    over its 1-hop closed neighbourhood (m vertices). slack>=0 ~ locally rigid;
    higher = redundantly (robustly) rigid;
  * per node, measure LOCAL error after a global Umeyama align: the node's own
    position error and its 3-NN overlap vs ground truth;
  * correlate: at what local-rigidity / neighbour-count does error fall to a
    trustworthy level? That defines the practical SLAM radius (in neighbours).
"""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")

from mesh_topo.estimator.estimator import TopologyEstimator, EstConfig
from mesh_topo.estimator.metrics import (umeyama, track_true_map,
                                         largest_component)
from freeroam import simulate_freeroam


def window_of(log, window):
    end = max(range(window, len(log.times)),
              key=lambda i: len(log.ground_truth[i]))
    return log.beacons[end - window:end + 1], log.times[end - window:end + 1], end


def obs_graph(frames, assoc, min_obs=3):
    """undirected adjacency over tracks; edge kept if seen >= min_obs times."""
    cnt = defaultdict(int)
    nodes = set()
    for fr, m in zip(frames, assoc):
        for b in fr:
            ti = m.get(b.eid)
            if ti is None:
                continue
            nodes.add(ti)
            for ob in b.neighbors:
                tj = m.get(ob.neighbor_eid)
                if tj is None or tj == ti:
                    continue
                cnt[(min(ti, tj), max(ti, tj))] += 1
    adj = {n: set() for n in nodes}
    for (a, b), c in cnt.items():
        if c >= min_obs:
            adj[a].add(b); adj[b].add(a)
    return adj


def local_rigidity_slack(adj, node):
    """Laman slack of the closed 1-hop neighbourhood of `node`:
        edges_within - (2*m - 3),   m = #vertices in the closed neighbourhood.
    >=0 ~ locally (generically) rigid; larger = more redundant constraints."""
    S = adj[node] | {node}
    m = len(S)
    if m < 2:
        return -3, m, 0
    e = 0
    seen = set()
    for u in S:
        for v in adj[u]:
            if v in S and (v, u) not in seen:
                seen.add((u, v)); e += 1
    return e - (2 * m - 3), m, e


def analyze_density(n_agents, box=1500.0, window=10, seed=4,
                    stationary_frac=0.25):
    log, stationary = simulate_freeroam(
        n_agents=n_agents, box=box, duration_s=120.0, k_neighbors=6,
        stationary_frac=stationary_frac, seed=seed)

    frames, times, end = window_of(log, window)
    res = TopologyEstimator(EstConfig(sigma_rssi=4.5)).estimate(frames, times)
    tt = track_true_map(frames, res["assoc"])
    comp, _ = largest_component(frames, res["assoc"], min_obs=3)
    adj = obs_graph(frames, res["assoc"], min_obs=3)

    est = {tt[tr]: p for tr, p in res["positions"].items()
           if tr in tt and tr in comp}
    gt_all = {tid: s[:2] for tid, s in log.ground_truth[end].items()}
    common = [k for k in est if k in gt_all]
    if len(common) < 3:
        return None

    E = np.array([est[k] for k in common])
    G = np.array([gt_all[k] for k in common])
    # reflection-ALLOWED similarity align, so the global mirror ambiguity (a
    # whole component flipping into its mirror basin) does not contaminate the
    # per-node LOCAL resolvability we are trying to measure. We pick whichever
    # of {proper, mirrored} alignment gives lower total error.
    best_Ea, best_tot = None, np.inf
    for with_refl in (False, True):
        mu_s, mu_d = E.mean(0), G.mean(0)
        sc, dc = E - mu_s, G - mu_d
        C = (dc.T @ sc) / len(E)
        U, D, Vt = np.linalg.svd(C)
        S = np.eye(2)
        if not with_refl and np.linalg.det(U) * np.linalg.det(Vt) < 0:
            S[-1, -1] = -1.0          # proper rotation
        if with_refl and np.linalg.det(U) * np.linalg.det(Vt) > 0:
            continue                  # 'with_refl' only meaningful when it flips
        R = U @ S @ Vt
        var_s = (sc ** 2).sum() / len(E)
        s = float((D * np.diag(S)).sum() / max(var_s, 1e-12))
        Ea = (s * (R @ E.T).T) + (mu_d - s * (R @ mu_s))
        tot = float(np.sum((Ea - G) ** 2))
        if tot < best_tot:
            best_tot, best_Ea, s = tot, Ea, s
    Ea = best_Ea
    per_err = {k: float(np.linalg.norm(Ea[i] - G[i]))
               for i, k in enumerate(common)}

    # 3-NN overlap per node (est vs gt) within the common set
    def knn(P, node, k=3):
        ds = sorted((np.linalg.norm(P[node] - P[o]), o)
                    for o in common if o != node)
        return {o for _, o in ds[:k]}
    Em = {k: est[k] for k in common}
    Gm = {k: gt_all[k] for k in common}

    # map track -> true id -> stationary flag
    rows = []
    for k in common:
        trk = next((tr for tr in comp if tt.get(tr) == k), None)
        if trk is not None:
            sl, m, e = local_rigidity_slack(adj, trk)
            # metric radius: mean TRUE distance to this node's graph neighbours
            nbr_tids = [tt[t] for t in adj[trk] if t in tt and tt[t] in gt_all]
            if nbr_tids:
                radius = float(np.mean([np.linalg.norm(gt_all[k] - gt_all[j])
                                        for j in nbr_tids]))
            else:
                radius = float("nan")
        else:
            sl, m, e, radius = -3, 0, 0, float("nan")
        deg = m - 1
        ne = knn(Em, k); ng = knn(Gm, k)
        nbr = len(ne & ng) / len(ne | ng) if (ne | ng) else 1.0
        rows.append(dict(node=k, deg=deg, slack=sl, err=per_err[k], nbr=nbr,
                         radius=radius,
                         stat=bool(stationary[k]) if k < len(stationary) else False))
    return dict(n=n_agents, box=box, rows=rows, scale=float(s),
                stationary_frac=stationary_frac)


def main():
    # pool several boxes so the radius / two-gate analysis spans dense..sparse
    boxes = ([float(b) for b in sys.argv[1:]] if len(sys.argv) > 1
             else [1000.0, 1500.0, 2500.0])
    Ns = [6, 10, 14, 20, 30]
    print(f"=== Free-roam SLAM trust: boxes={boxes}, window=10, 20m/s, "
          f"25% stationary ===", flush=True)
    print(f"{'box':>5} {'N':>3} {'dens(/km2)':>10} {'Ncc':>4} {'glob_nbr':>8} "
          f"{'med_err':>8}", flush=True)
    allrows = []
    for box in boxes:
        for n in Ns:
            r = analyze_density(n, box=box)
            if r is None:
                print(f"{box:5.0f} {n:>3}  (too few resolvable nodes)",
                      flush=True)
                continue
            rws = r["rows"]
            dens = n / (box / 1000.0) ** 2
            gnbr = float(np.mean([x["nbr"] for x in rws]))
            merr = float(np.median([x["err"] for x in rws]))
            print(f"{box:5.0f} {n:>3} {dens:10.1f} {len(rws):>4} {gnbr:8.2f} "
                  f"{merr:8.1f}", flush=True)
            for x in rws:
                x["N"] = n; x["box"] = box
            allrows += rws

    # rigidity -> trust: bin per-node error by Laman slack
    print("\n--- per-node trust vs LOCAL RIGIDITY (Laman slack) ---", flush=True)
    print(f"{'slack':>12} {'count':>6} {'med_err(m)':>11} {'med_nbr@3':>10} "
          f"{'%stat':>6}", flush=True)
    bins = [(-99, -1, "rigidity-deficient"), (0, 2, "minimally rigid"),
            (3, 6, "redundant"), (7, 999, "highly redundant")]
    for lo, hi, name in bins:
        sub = [x for x in allrows if lo <= x["slack"] <= hi]
        if not sub:
            continue
        me = np.median([x["err"] for x in sub])
        mn = np.median([x["nbr"] for x in sub])
        ps = 100.0 * np.mean([x["stat"] for x in sub])
        print(f"{name:>20} {len(sub):>6} {me:11.1f} {mn:10.2f} {ps:6.0f}",
              flush=True)

    # neighbour-count -> trust
    print("\n--- per-node trust vs NEIGHBOUR COUNT (degree) ---", flush=True)
    print(f"{'degree':>8} {'count':>6} {'med_err(m)':>11} {'med_nbr@3':>10}",
          flush=True)
    for lo, hi, name in [(0, 1, "0-1"), (2, 3, "2-3"), (4, 5, "4-5"),
                         (6, 99, "6+")]:
        sub = [x for x in allrows if lo <= x["deg"] <= hi]
        if not sub:
            continue
        me = np.median([x["err"] for x in sub])
        mn = np.median([x["nbr"] for x in sub])
        print(f"{name:>8} {len(sub):>6} {me:11.1f} {mn:10.2f}", flush=True)

    # metric radius -> trust: the second gate. Even rigid neighbourhoods fail
    # when their edges are long (rigid-but-uninformative range constraints).
    print("\n--- per-node trust vs METRIC RADIUS (mean true edge length) ---",
          flush=True)
    print(f"{'radius(m)':>12} {'count':>6} {'med_err(m)':>11} {'med_nbr@3':>10} "
          f"{'med_slack':>10}", flush=True)
    for lo, hi, name in [(0, 150, "<150"), (150, 300, "150-300"),
                         (300, 450, "300-450"), (450, 9e9, ">450")]:
        sub = [x for x in allrows
               if np.isfinite(x["radius"]) and lo <= x["radius"] < hi]
        if not sub:
            continue
        me = np.median([x["err"] for x in sub])
        mn = np.median([x["nbr"] for x in sub])
        ms = np.median([x["slack"] for x in sub])
        print(f"{name:>12} {len(sub):>6} {me:11.1f} {mn:10.2f} {ms:10.0f}",
              flush=True)

    # the TWO-GATE rule: rigid AND short-range
    print("\n--- TWO-GATE: redundantly rigid (slack>=3) AND radius<300m ---",
          flush=True)
    for cond, name in [
            (lambda x: x["slack"] >= 3 and np.isfinite(x["radius"])
             and x["radius"] < 300, "BOTH gates"),
            (lambda x: x["slack"] >= 3 and np.isfinite(x["radius"])
             and x["radius"] >= 300, "rigid but far"),
            (lambda x: x["slack"] < 3 and np.isfinite(x["radius"])
             and x["radius"] < 300, "close but not rigid")]:
        sub = [x for x in allrows if cond(x)]
        if not sub:
            continue
        me = np.median([x["err"] for x in sub])
        mn = np.median([x["nbr"] for x in sub])
        print(f"{name:>22} n={len(sub):>3}  med_err={me:7.1f}m  "
              f"med_nbr@3={mn:.2f}", flush=True)


if __name__ == "__main__":
    main()
