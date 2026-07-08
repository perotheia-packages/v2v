"""Common runner: one simulator, three estimators, one comparison.

Drives the mesh_topo simulator (single source of ground truth + anonymous
beacon stream) and evaluates all methods on the SAME data:

  * factorgraph  -- range-only relative-pose SLAM (mesh_topo baseline)
  * kmsr         -- Kinematic Mass-Spring Relaxation (respawn, adapted)
  * pf           -- decentralised Particle Filter (respawn, adapted)

Outputs (headless by default):
  out/common_panels.png   per-method estimate vs ground truth, all scenarios
  out/common_metrics.png  RMSE / neighbour-overlap bars per method
  out/airtime.png         LoRa channel-utilisation sweep
and a metrics table to stdout.

  python run_common.py                 # headless figures + table
  python run_common.py --live          # animated dashboard (needs a display)
  python run_common.py --methods kmsr,factorgraph
  python run_common.py --scenario highway --vehicles 18
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import matplotlib

from mesh_topo.roads import RoadNetwork
from mesh_topo.simulator import (Simulator, SimConfig, lora_airtime_s,
                                  beacon_payload_bytes)
from mesh_topo.estimator.estimator import TopologyEstimator, EstConfig
from mesh_topo.estimator.kmsr import (KMSREstimator, KMSRConfig,
                                      ParticleFilterEstimator, PFConfig)
from mesh_topo.estimator.metrics import (track_true_map, eval_topology,
                                         largest_component)

OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)


def _fig_path(stem, tag):
    """out/<stem>_<tag>.png  (tag = run timestamp, so history is kept)."""
    return os.path.join(OUT, f"{stem}_{tag}.png" if tag else f"{stem}.png")

# method registry: name -> (label, factory) ; factory() -> fresh estimator
METHODS = {
    "factorgraph": ("Factor Graph (SLAM)",
                    lambda: TopologyEstimator(EstConfig())),
    "kmsr": ("KMSR (mass-spring)", lambda: KMSREstimator()),
    "pf": ("Particle Filter", lambda: ParticleFilterEstimator()),
}

SCENARIOS = {
    "intersection": ("Intersection",
                     lambda: RoadNetwork.intersection(arm=450),
                     dict(k_neighbors=6)),
    "highway": ("Highway (chain)",
                lambda: RoadNetwork.straight_highway(n_lanes=3, length=2500),
                dict(k_neighbors=6)),
    "grid": ("Urban grid",
             lambda: RoadNetwork.grid(blocks=2, block=300),
             dict(k_neighbors=8)),
}

# Per-scenario SLAM optima from tune_sweep.py (high SNR). The decisive knob is a
# SHORT window (stationarity); K matters only for the rigidity-limited grid.
#   intersection: k=6  win=10 -> nbr@3 1.00 / 9.5 m
#   highway:      k=6  win=10 -> nbr@3 1.00 /  44 m
#   grid:         k=12 win=12 -> nbr@3 0.49 / 302 m  (observability-capped)
TUNED = {
    "intersection": dict(window=10, k_neighbors=6),
    "highway": dict(window=10, k_neighbors=6),
    "grid": dict(window=12, k_neighbors=12),
}


def simulate(net, cfg, shadow=None, fading=None):
    """Run the sim; optionally override radio shadow/fading sigma (SNR control).

    Lower shadow/fading dB -> sharper ranges (higher SNR). Returns the SimLog.
    """
    sim = Simulator(net, cfg)
    if shadow is not None:
        sim.radio.shadow_sigma = shadow
    if fading is not None:
        sim.radio.fading_sigma = fading
    return sim.run()


def make_factories(window=22, sigma_db=4.5, fg_sigma_rssi=None,
                   pf_particles=120, pf_iters=1, kmsr_iters=60):
    """method name -> (label, factory) with overfit / SNR-model overrides.

    sigma_db feeds the Gaussian range model in KMSR/PF; pf_* and kmsr_iters are
    the 'overfit' knobs (more particles/passes/iterations). The factor graph has
    no sample budget to grow -- its window is widened upstream instead.

    SLAM's likelihood sigma is DECOUPLED from sigma_db: its robust Gauss-Newton
    is tuned for a looser sigma_rssi (~4.5 dB) and chases noise if forced to the
    razor-thin sigma a high-SNR sim implies. fg_sigma_rssi pins SLAM's own value
    so every method runs at its best, rather than slaving SLAM to KMSR/PF's
    model noise. Defaults to EstConfig's tuned value when None.
    """
    fg_cfg = (EstConfig() if fg_sigma_rssi is None
              else EstConfig(sigma_rssi=fg_sigma_rssi))
    return {
        "factorgraph": ("Factor Graph (SLAM)",
                        lambda: TopologyEstimator(fg_cfg)),
        "kmsr": ("KMSR (mass-spring)",
                 lambda: KMSREstimator(
                     KMSRConfig(sigma_db=sigma_db, iterations=kmsr_iters))),
        "pf": ("Particle Filter",
               lambda: ParticleFilterEstimator(
                   PFConfig(sigma_db=sigma_db, num_particles=pf_particles,
                            iterations=pf_iters))),
    }


def window_of(log, window):
    end = max(range(window, len(log.times)),
              key=lambda i: len(log.ground_truth[i]))
    start = end - window
    return (log.beacons[start:end + 1], log.times[start:end + 1], end)


def evaluate(method_name, frames, times, log, end, min_obs=3, factories=None):
    """Run one estimator on the window; return (est_by_true, gt, adj_true, m)."""
    fac = factories or METHODS
    est_obj = fac[method_name][1]()
    res = est_obj.estimate(frames, times)
    tt = track_true_map(frames, res["assoc"])
    comp, adj = largest_component(frames, res["assoc"], min_obs=min_obs)
    est = {tt[tr]: p for tr, p in res["positions"].items()
           if tr in tt and tr in comp}
    gt = {tid: s[:2] for tid, s in log.ground_truth[end].items()}
    adj_true = {}
    for a, bs in adj.items():
        if a in tt:
            adj_true.setdefault(tt[a], set()).update(tt[b] for b in bs if b in tt)
    return est, gt, adj_true, eval_topology(est, gt)


# ----------------------------------------------------------------------- #
# headless figures
# ----------------------------------------------------------------------- #
def render_headless(results, methods, tag=""):
    """results: dict scenario -> dict method -> (est, gt, adj, m)."""
    import matplotlib.pyplot as plt
    from mesh_topo.viz import _align  # reuse the package's alignment

    scen_names = list(results)
    nrows, ncols = len(scen_names), len(methods)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(4.6 * ncols, 4.4 * nrows),
                             squeeze=False)
    for r, scen in enumerate(scen_names):
        for c, mth in enumerate(methods):
            ax = axes[r][c]
            est, gt, adj, m = results[scen][mth]
            if len(est) >= 2:
                common, Ea, G = _align(est, gt)
                if adj:
                    for a, bs in adj.items():
                        if a not in gt:
                            continue
                        for b in bs:
                            if b in gt and a < b:
                                pa, pb = gt[a], gt[b]
                                ax.plot([pa[0], pb[0]], [pa[1], pb[1]],
                                        color="0.85", lw=0.7, zorder=1)
                gx = np.array([gt[k] for k in common])
                ex = np.array([Ea[k] for k in common])
                for k in common:
                    ax.plot([gt[k][0], Ea[k][0]], [gt[k][1], Ea[k][1]],
                            color="tab:red", lw=0.9, alpha=0.5, zorder=2)
                ax.scatter(gx[:, 0], gx[:, 1], s=42, c="tab:blue",
                           edgecolor="k", zorder=3)
                ax.scatter(ex[:, 0], ex[:, 1], s=28, c="tab:orange",
                           marker="^", edgecolor="k", zorder=4)
            ax.set_aspect("equal", "datalim")
            ax.grid(alpha=0.2)
            ax.set_title(f"{METHODS[mth][0]}\n"
                         f"RMSE={m['rmse_rigid']:.0f}m  "
                         f"sRMSE={m['rmse_scaled']:.0f}m  "
                         f"scale={m['scale']:.2f}\n"
                         f"nbr@3={m['neighbor_overlap']:.2f}", fontsize=8)
            if c == 0:
                ax.set_ylabel(scen, fontsize=11, fontweight="bold")
    fig.suptitle("Reconstructed topology (orange ▲) vs ground truth "
                 "(blue ●), Umeyama-aligned — method comparison",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    path = _fig_path("common_panels", tag)
    fig.savefig(path, dpi=125)
    plt.close(fig)
    return path


def render_metric_bars(results, methods, tag=""):
    import matplotlib.pyplot as plt
    scen_names = list(results)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(scen_names))
    w = 0.8 / len(methods)
    for i, mth in enumerate(methods):
        rmse = [results[s][mth][3]["rmse_rigid"] for s in scen_names]
        srmse = [results[s][mth][3]["rmse_scaled"] for s in scen_names]
        nbr = [results[s][mth][3]["neighbor_overlap"] for s in scen_names]
        bars = ax1.bar(x + i * w, rmse, w, label=METHODS[mth][0])
        col = bars[0].get_facecolor()
        # scaled RMSE overlaid (hatched, scale removed): the gap rigid->scaled
        # is the share of error that is pure squash, not wrong shape.
        ax1.bar(x + i * w, srmse, w, facecolor="none", edgecolor="k",
                hatch="////", linewidth=0.6,
                label="(scale removed)" if i == 0 else None)
        ax2.bar(x + i * w, nbr, w, label=METHODS[mth][0])
    for ax, title in ((ax1, "RMSE (m) — solid=rigid, hatched=scale-removed; "
                            "lower is better"),
                      (ax2, "Neighbour overlap@3 — higher is better")):
        ax.set_xticks(x + 0.4 - w / 2)
        ax.set_xticklabels(scen_names)
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=8)
    ax2.set_ylim(0, 1.05)
    fig.tight_layout()
    path = _fig_path("common_metrics", tag)
    fig.savefig(path, dpi=125)
    plt.close(fig)
    return path


def render_airtime(tag=""):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 5))
    fleet = np.arange(2, 25)
    for k, interval in [(6, 1.0), (6, 5.0), (4, 5.0), (6, 10.0)]:
        air = lora_airtime_s(beacon_payload_bytes(k))
        ax.plot(fleet, fleet * air / interval * 100, marker="o", ms=3,
                label=f"K={k}, every {interval:.0f}s")
    ax.axhline(100, color="k", ls="--", lw=1)
    ax.text(2.2, 108, "channel saturated", fontsize=9)
    ax.set_yscale("log")
    ax.set_xlabel("audible vehicles in range")
    ax.set_ylabel("LoRa channel utilisation (%)  [SF9 / BW125]")
    ax.set_title("Airtime is the binding constraint on beacon rate")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    path = _fig_path("airtime", tag)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------- #
# main
# ----------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", default="factorgraph,kmsr,pf",
                   help="comma list: " + ",".join(METHODS))
    p.add_argument("--scenario", default="all",
                   help="all | " + " | ".join(SCENARIOS))
    p.add_argument("--vehicles", type=int, default=14)
    p.add_argument("--duration", type=float, default=70.0)
    p.add_argument("--window", type=int, default=22)
    p.add_argument("--seed", type=int, default=4)
    p.add_argument("--live", action="store_true",
                   help="animated dashboard instead of headless figures")
    # SNR control (radio noise in the simulator)
    p.add_argument("--shadow", type=float, default=None,
                   help="override shadowing sigma (dB); lower = higher SNR")
    p.add_argument("--fading", type=float, default=None,
                   help="override fast-fading sigma (dB); lower = higher SNR")
    p.add_argument("--sigma-db", type=float, default=None,
                   help="dB noise KMSR/PF assume (Gaussian range model); "
                        "defaults to sqrt(shadow^2+fading^2)")
    p.add_argument("--fg-sigma", type=float, default=None,
                   help="SLAM's likelihood sigma_rssi (dB), decoupled from "
                        "--sigma-db; defaults to its tuned EstConfig value")
    # 'overfit' knobs: give every method its best-case budget
    p.add_argument("--overfit", action="store_true",
                   help="best-case: short window + big PF + extra iters + high SNR")
    p.add_argument("--tuned", action="store_true",
                   help="apply per-scenario SLAM optima (window + k) from TUNED")
    p.add_argument("--pf-particles", type=int, default=120)
    p.add_argument("--pf-iters", type=int, default=1)
    p.add_argument("--kmsr-iters", type=int, default=60)
    return p.parse_args()


def main():
    args = parse_args()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in methods:
        if m not in METHODS:
            raise SystemExit(f"unknown method {m!r}; choose from {list(METHODS)}")

    if args.live:
        matplotlib.use("TkAgg") if matplotlib.get_backend() == "Agg" else None
        from common_dashboard import run_dashboard
        run_dashboard(methods=methods,
                      scenario=("intersection" if args.scenario == "all"
                                else args.scenario),
                      n_vehicles=args.vehicles, seed=args.seed)
        return

    matplotlib.use("Agg")

    # 'overfit' preset: best-case budget + high SNR for every method
    window = args.window
    duration = args.duration
    shadow, fading = args.shadow, args.fading
    pf_particles, pf_iters, kmsr_iters = (args.pf_particles, args.pf_iters,
                                          args.kmsr_iters)
    if args.overfit:
        # NOTE: a *short* window is the best-case for SLAM -- it assumes within-
        # window rigidity, and a long window spans a non-stationary scene
        # (vehicles move ~1km over 40 frames) which forces one rigid fit over
        # incompatible geometries and wrecks the topology. Verified: at high SNR
        # the intersection goes 5m/0.96 at win=12 vs 550m/0.26 at win=40. So the
        # overfit preset uses a short window, not a long one.
        window = 12
        duration = max(duration, 120.0)
        if shadow is None:
            shadow = 1.0            # high SNR (sharp ranges)
        if fading is None:
            fading = 0.5
        pf_particles = max(pf_particles, 600)
        pf_iters = max(pf_iters, 5)
        kmsr_iters = max(kmsr_iters, 200)

    # dB noise the estimators assume: match the (possibly overridden) sim noise
    sh_eff = shadow if shadow is not None else 4.0
    fa_eff = fading if fading is not None else 2.0
    sigma_db = (args.sigma_db if args.sigma_db is not None
                else float(np.hypot(sh_eff, fa_eff)))
    factories = make_factories(window=window, sigma_db=sigma_db,
                               fg_sigma_rssi=args.fg_sigma,
                               pf_particles=pf_particles, pf_iters=pf_iters,
                               kmsr_iters=kmsr_iters)
    fg_sig = args.fg_sigma if args.fg_sigma is not None else EstConfig().sigma_rssi

    print(f"[regime] window={window} duration={duration:.0f}s "
          f"shadow={sh_eff:.1f}dB fading={fa_eff:.1f}dB sigma_db={sigma_db:.2f} "
          f"fg_sigma={fg_sig:.2f} "
          f"pf={pf_particles}p/{pf_iters}it kmsr={kmsr_iters}it"
          + ("  (OVERFIT)" if args.overfit else ""))

    scen_keys = (list(SCENARIOS) if args.scenario == "all"
                 else [args.scenario])
    results = {}
    rows = []
    for sk in scen_keys:
        name, net_fn, extra = SCENARIOS[sk]
        # per-scenario tuned window + K override (best SLAM operating point)
        win_s = window
        if args.tuned and sk in TUNED:
            win_s = TUNED[sk]["window"]
            extra = {**extra, "k_neighbors": TUNED[sk]["k_neighbors"]}
        cfg = SimConfig(n_vehicles=args.vehicles, duration_s=duration,
                        seed=args.seed, **extra)
        log = simulate(net_fn(), cfg, shadow=shadow, fading=fading)
        frames, times, end = window_of(log, win_s)
        results[name] = {}
        for mth in methods:
            est, gt, adj, m = evaluate(mth, frames, times, log, end,
                                       factories=factories)
            results[name][mth] = (est, gt, adj, m)
            rows.append((name, factories[mth][0], m, log.airtime_util))

    # table
    #   RMSE   : rigid alignment (rotation+translation only) -- penalises a
    #            wrong overall scale, i.e. the "squash".
    #   sRMSE  : similarity alignment (also fits a global scale) -- shape error
    #            with the unknown radio gain divided out (a diagnostic; it uses
    #            ground truth and is NOT a deployable metric).
    #   scale  : the fitted est->GT scale. >1 means the estimate is squashed
    #            (smaller than reality) and the fit blows it back up.
    #   nbr@3  : neighbour-ranking overlap -- scale-invariant by construction.
    #   rRMSE  : best fit ALLOWING a mirror flip. A large RMSE->rRMSE drop means
    #            the estimate is reflected (chirality ambiguity); "mir" flags it.
    print("\n=== Common comparison (largest connected component) ===")
    print(f"{'scenario':16s} {'method':22s} {'N':>3} {'RMSE(m)':>9} "
          f"{'sRMSE(m)':>9} {'rRMSE(m)':>9} {'scale':>6} {'nbr@3':>7} "
          f"{'mir':>4} {'airtime':>8}")
    for name, label, m, util in rows:
        # flag mirroring when allowing a reflection cuts >=15% off rigid RMSE
        mir = (np.isfinite(m['rmse_reflect']) and
               m['rmse_reflect'] < 0.85 * m['rmse_rigid'])
        print(f"{name:16s} {label:22s} {m['n']:3d} {m['rmse_rigid']:9.1f} "
              f"{m['rmse_scaled']:9.1f} {m['rmse_reflect']:9.1f} "
              f"{m['scale']:6.2f} {m['neighbor_overlap']:7.2f} "
              f"{'  ▲' if mir else '   '} {util * 100:7.0f}%")

    # timestamp tag -> figures and history are kept per run, not overwritten
    from datetime import datetime
    tag = (f"{datetime.now():%Y%m%d_%H%M%S}"
           + ("_overfit" if args.overfit else ""))

    p1 = render_headless(results, methods, tag=tag)
    p2 = render_metric_bars(results, methods, tag=tag)
    p3 = render_airtime(tag=tag)
    print(f"\nfigures written (tag={tag}):\n  {p1}\n  {p2}\n  {p3}")

    # append every (run, scenario, method) row to a persistent history CSV
    import csv
    hist_path = os.path.join(OUT, "history.csv")
    new_file = not os.path.exists(hist_path)
    with open(hist_path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(["tag", "window", "sigma_db", "fg_sigma", "shadow",
                        "fading", "pf_particles", "pf_iters", "kmsr_iters",
                        "scenario", "method", "n", "rmse_rigid", "rmse_scaled",
                        "rmse_reflect", "scale", "nbr3", "airtime"])
        for name, label, m, util in rows:
            w.writerow([tag, window, f"{sigma_db:.3f}", f"{fg_sig:.3f}",
                        f"{sh_eff:.2f}", f"{fa_eff:.2f}", pf_particles, pf_iters,
                        kmsr_iters, name, label, m["n"],
                        f"{m['rmse_rigid']:.2f}", f"{m['rmse_scaled']:.2f}",
                        f"{m['rmse_reflect']:.2f}", f"{m['scale']:.3f}",
                        f"{m['neighbor_overlap']:.3f}", f"{util:.3f}"])
    print(f"  history appended -> {hist_path}")


if __name__ == "__main__":
    main()
