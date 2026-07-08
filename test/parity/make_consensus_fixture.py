"""Generate consensus-network fixtures + Python reference outputs for the C++
port of HANDOFF2_CPP_ALERTS.md. Witness assignments are recorded as an EVENT
schedule so the C++ replay needs no RNG.

Run from the repo root:  python3 cpp/make_consensus_fixture.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'sim'))
from mesh_topo.consensus import ConsensusConfig                 # noqa: E402
from mesh_topo.roads import RoadNetwork                         # noqa: E402
from mesh_topo.simulator import SimConfig, Simulator            # noqa: E402
from run_consensus import TARGET, run_consensus_pass            # noqa: E402

# (name, key_mode, rotation_s, switch, camps, n_decisions, target)
CASES = [
    ("eid_rot10",    "eid",    10.0, (60.0, 7), None,         10, TARGET),
    ("stitch_rot10", "stitch", 10.0, (60.0, 7), None,         10, TARGET),
    ("stitch_rot2",  "stitch",  2.0, (60.0, 7), None,         10, TARGET),
    # NOTE: target is what the PYTHON frac curve counted against (global
    # TARGET, even in binary space where it never occurs) -- the frac curve is
    # a parity signal here, the semantic check is the final decisions.
    ("binary_4v2",   "stitch", 10.0, None,      {1: 4, 0: 2},  1, TARGET),
]


def write_fixture(path, ccfg, target, log, events):
    with open(path, "w") as fh:
        fh.write(f"CCONFIG {ccfg.n_decisions} {ccfg.sigma_witness!r} "
                 f"{ccfg.sigma_uninformed!r} {ccfg.x_uninformed!r} "
                 f"{ccfg.sigma_consensus!r} {ccfg.cap_witness!r} "
                 f"{ccfg.cap_hearsay!r} {ccfg.lost_after_s!r} "
                 f"{ccfg.damping!r} "
                 f"{-1.0 if ccfg.robust_c is None else ccfg.robust_c!r} "
                 f"{1 if ccfg.key_mode == 'stitch' else 0} {target}\n")
        fh.write(f"FRAMES {len(log.beacons)}\n")
        for t, fr in zip(log.times, log.beacons):
            fh.write(f"FRAME {t!r} {len(fr)}\n")
            for b in fr:
                fh.write(f"B {b.eid} {b.seq} {b.heading_deg!r} "
                         f"{b.speed_mps!r} {b.true_id} {len(b.neighbors)}\n")
                for o in b.neighbors:
                    fh.write(f"N {o.neighbor_eid} {o.rssi!r}\n")
        for e in events:
            if e[0] == "switch":
                fh.write(f"EVENT {e[1]} SWITCH {e[2]}\n")
            else:
                fh.write(f"EVENT {e[1]} WITNESS {e[2]} {e[3]}\n")


def main():
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
    os.makedirs(outdir, exist_ok=True)
    for name, mode, rot, switch, camps, ndec, target in CASES:
        net = RoadNetwork.intersection(arm=450)
        log = Simulator(net, SimConfig(n_vehicles=15, duration_s=120.0,
                                       eid_rotation_s=rot, seed=0)).run()
        ccfg = ConsensusConfig(n_decisions=ndec, key_mode=mode)
        events: list = []
        frac, final = run_consensus_pass(log, ccfg,
                                         np.random.default_rng(1000),
                                         camps, switch, events=events)
        stem = os.path.join(outdir, f"consensus_{name}")
        write_fixture(stem + ".txt", ccfg, target, log, events)
        with open(stem + ".json", "w") as fh:
            json.dump({"frac": [round(float(v), 10) for v in frac],
                       "final": {str(k): int(v) for k, v in final.items()}},
                      fh)
        print(f"{stem}.txt  rounds={len(frac)}  events={len(events)}  "
              f"final_frac={frac[-1]:.2f}")


if __name__ == "__main__":
    main()
