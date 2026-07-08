"""Practical beacon envelope: fix a small cluster (6-7 free-roaming agents) and
sweep their spatial RADIUS from 10 m to 1000 m. Find where SLAM diverges -- that
spread is the max extent over which the trustworthy cluster stays topologically
resolvable.

radius = half the spawn-box side, so mean inter-agent spacing scales with it.
Agents free-roam (20 m/s cap, correlated random walk, a stationary mix) but the
box is small enough that they stay a cluster. Multi-seed; reports nbr@3 and the
reflection-robust aligned RMSE per radius, and flags the divergence knee.
"""
from __future__ import annotations

import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")

from mesh_topo.estimator.estimator import TopologyEstimator, EstConfig
from mesh_topo.estimator.metrics import track_true_map, largest_component
from freeroam import simulate_freeroam
from freeroam_analyze import window_of


def reflect_robust_rmse(est, gt, common):
    E = np.array([est[k] for k in common], float)
    G = np.array([gt[k] for k in common], float)
    best = np.inf
    for flip in (False, True):
        mu_s, mu_d = E.mean(0), G.mean(0)
        sc, dc = E - mu_s, G - mu_d
        C = (dc.T @ sc) / len(E)
        U, D, Vt = np.linalg.svd(C)
        S = np.eye(2)
        det = np.linalg.det(U) * np.linalg.det(Vt)
        if not flip and det < 0:
            S[-1, -1] = -1.0
        if flip and det > 0:
            continue
        R = U @ S @ Vt
        var = (sc ** 2).sum() / len(E)
        s = float((D * np.diag(S)).sum() / max(var, 1e-12))
        Ea = (s * (R @ E.T).T) + (mu_d - s * (R @ mu_s))
        best = min(best, float(np.sqrt(np.mean(np.sum((Ea - G) ** 2, 1)))))
    return best


def nbr_overlap(est, gt, common, k=3):
    if len(common) <= k:
        return float("nan")

    def knn(P, n):
        return {o for _, o in sorted(
            (np.linalg.norm(P[n] - P[o]), o) for o in common if o != n)[:k]}
    accs = []
    for n in common:
        a, b = knn(est, n), knn(gt, n)
        accs.append(len(a & b) / len(a | b) if (a | b) else 1.0)
    return float(np.mean(accs))


def run_radius(radius, n_agents=6, window=10, seeds=(4, 5, 6, 7),
               stationary_frac=0.2):
    """Mean (nbr@3, rmse, frac_resolved) over seeds at this spatial radius."""
    box = 2 * radius
    nbrs, rmses, fracs = [], [], []
    for sd in seeds:
        log, _stat = simulate_freeroam(
            n_agents=n_agents, box=box, duration_s=90.0, k_neighbors=6,
            stationary_frac=stationary_frac, shadow=1.0, fading=0.5, seed=sd)
        frames, times, end = window_of(log, window)
        res = TopologyEstimator(EstConfig(sigma_rssi=4.5)).estimate(frames, times)
        tt = track_true_map(frames, res["assoc"])
        comp, _ = largest_component(frames, res["assoc"], min_obs=3)
        est = {tt[t]: p for t, p in res["positions"].items()
               if t in tt and t in comp}
        gt = {tid: s[:2] for tid, s in log.ground_truth[end].items()}
        common = [k for k in est if k in gt]
        fracs.append(len(common) / n_agents)
        if len(common) >= 3:
            nbrs.append(nbr_overlap(est, gt, common))
            rmses.append(reflect_robust_rmse(est, gt, common))
    return (float(np.mean(nbrs)) if nbrs else float("nan"),
            float(np.median(rmses)) if rmses else float("nan"),
            float(np.mean(fracs)))


def main():
    n_agents = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    radii = [10, 25, 50, 100, 150, 200, 300, 400, 500, 650, 800, 1000]
    print(f"=== Beacon envelope: {n_agents} agents, window 10, 20 m/s, "
          f"high SNR, seeds 4-7 ===", flush=True)
    print(f"{'radius(m)':>9} {'nbr@3':>7} {'rrmse(m)':>9} {'%resolved':>10} "
          f"{'err/radius':>10}", flush=True)
    rows = []
    for r in radii:
        nbr, rmse, frac = run_radius(r, n_agents=n_agents)
        rel = rmse / r if (r and np.isfinite(rmse)) else float("nan")
        rows.append((r, nbr, rmse, frac, rel))
        print(f"{r:>9} {nbr:7.2f} {rmse:9.1f} {100*frac:9.0f}% {rel:10.2f}",
              flush=True)

    # The envelope is a BAND: a lower edge (too tight -> ranking degenerate,
    # ranges within RSSI noise) and an upper wall (edges approach the radio
    # horizon -> error spikes / the cluster fragments). Find both by scanning
    # for the contiguous plateau where nbr@3 is high AND the cluster stays whole.
    def good(row):
        r, nbr, rmse, frac, rel = row
        return np.isfinite(nbr) and nbr >= 0.85 and frac >= 0.95
    plateau = [row[0] for row in rows if good(row)]
    if plateau:
        lo, hi = min(plateau), max(plateau)
        # upper wall = first radius after the plateau that breaks
        wall = next((r for r, nbr, rmse, frac, rel in rows
                     if r > hi and (not np.isfinite(nbr) or nbr < 0.85
                                    or frac < 0.95)), None)
        print(f"\nPractical beacon envelope ~ {lo}-{hi} m cluster spread "
              f"(nbr@3>=0.85, cluster whole).", flush=True)
        print(f"Upper divergence wall ~ {wall} m "
              f"(edges reach the ~600 m radio horizon; cluster fragments "
              f"beyond).", flush=True)
        print("Lower edge: below the plateau, ranges fall within RSSI noise so "
              "ranking is degenerate even though absolute error is small.",
              flush=True)
    else:
        print("\nNo trustworthy plateau found at these radii.", flush=True)


if __name__ == "__main__":
    main()
