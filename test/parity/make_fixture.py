"""Generate beacon-window fixtures + reference evaluations for the C++ port.

For each HANDOFF_CPP_V2V.md section-7 parity case (freeroam, sigma_rssi=4.5,
20 m/s, 25% stationary) this writes:
  cpp/fixtures/case_n<N>_w<W>_s<S>.txt    beacon window the C++ CLI consumes
  cpp/fixtures/case_n<N>_w<W>_s<S>.json   ground truth + Python reference row

The fixture embeds the exact numpy-generated Stage-3 restart starts
(default_rng(0), sigma 120, 5 restarts) so the C++ solve explores the same
basins -- restart parity is the one place the two languages' RNGs differ.

Run from the repo root:  python3 cpp/make_fixture.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'sim'))
from freeroam import simulate_freeroam                     # noqa: E402
from freeroam_analyze import window_of                     # noqa: E402
from mesh_topo.estimator.association import TrackManager   # noqa: E402
from mesh_topo.estimator.estimator import (EstConfig,      # noqa: E402
                                           TopologyEstimator)
from mesh_topo.estimator.metrics import (eval_topology,    # noqa: E402
                                         track_true_map)

CASES = [(20, 10, 0), (20, 6, 4), (14, 6, 2), (10, 10, 3)]
CFG = EstConfig(sigma_rssi=4.5)


def n_tracks(frames, times):
    tm, tracks = TrackManager(), set()
    for t, fr in zip(times, frames):
        tracks |= set(tm.update(t, fr).values())
    return len(tracks)


def write_fixture(path, frames, times, starts):
    with open(path, "w") as fh:
        fh.write(f"CONFIG {CFG.A} {CFG.n} {CFG.sigma_rssi} {CFG.sigma_odom} "
                 f"{CFG.anchor_sigma} {CFG.weak_prior_sigma} {CFG.huber_delta}\n")
        fh.write(f"FRAMES {len(frames)}\n")
        for t, fr in zip(times, frames):
            fh.write(f"FRAME {t!r} {len(fr)}\n")
            for b in fr:
                fh.write(f"B {b.eid} {b.seq} {b.heading_deg!r} {b.speed_mps!r} "
                         f"{b.true_id} {len(b.neighbors)}\n")
                for o in b.neighbors:
                    fh.write(f"N {o.neighbor_eid} {o.rssi!r}\n")
        fh.write(f"STARTS {len(starts)} {starts[0].shape[0]}\n")
        for st in starts:
            for x, y in st:
                fh.write(f"{float(x)!r} {float(y)!r}\n")


def main():
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
    os.makedirs(outdir, exist_ok=True)
    for n, window, seed in CASES:
        log, _ = simulate_freeroam(n_agents=n, duration_s=120.0,
                                   k_neighbors=6, stationary_frac=0.25,
                                   seed=seed)
        frames, times, end = window_of(log, window)

        # the exact restart draws the Python estimator will use
        N = n_tracks(frames, times)
        rng = np.random.default_rng(0)
        starts = [rng.normal(0, 120.0, (N, 2)) for _ in range(5)]

        stem = os.path.join(outdir, f"case_n{n}_w{window}_s{seed}")
        write_fixture(stem + ".txt", frames, times, starts)

        # Python reference result + ground truth for the checker
        res = TopologyEstimator(CFG).estimate(frames, times)
        t2true = track_true_map(frames, res["assoc"])
        est_true = {int(t2true[tr]): res["positions"][tr].tolist()
                    for tr in res["positions"]}
        gt = {int(tid): [float(st[0]), float(st[1])]
              for tid, st in log.ground_truth[end].items()}
        m = eval_topology({k: np.array(v) for k, v in est_true.items()},
                          {k: np.array(v) for k, v in gt.items()})
        with open(stem + ".json", "w") as fh:
            json.dump({"case": [n, window, seed], "gt": gt,
                       "python": {"rmse_rigid": m["rmse_rigid"],
                                  "rmse_reflect": m["rmse_reflect"],
                                  "gap": m["rmse_rigid"] - m["rmse_reflect"],
                                  "cost": res["cost"]}}, fh, indent=1)
        print(f"{stem}.txt  tracks={N}  python rmse={m['rmse_rigid']:.1f} "
              f"gap={m['rmse_rigid'] - m['rmse_reflect']:.1f}")


if __name__ == "__main__":
    main()
