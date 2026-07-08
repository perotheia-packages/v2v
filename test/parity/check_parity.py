"""Run the C++ estimator on every fixture and compare against the Python
reference (HANDOFF_CPP_V2V.md section 7 acceptance check).

Usage (from repo root, after building cpp/ and running make_fixture.py):
    python3 cpp/check_parity.py [path/to/mesh_estimate]
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'sim'))
from mesh_topo.estimator.metrics import eval_topology       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def read_fixture_true_ids(path):
    """frame -> eid -> true_id (evaluation-only mapping from the fixture)."""
    frames, f = [], -1
    with open(path) as fh:
        for line in fh:
            p = line.split()
            if p[0] == "FRAME":
                frames.append({})
                f += 1
            elif p[0] == "B":
                frames[f][p[1]] = int(p[5])
    return frames


def run_case(binary, stem):
    ref = json.load(open(stem + ".json"))
    gt_path = stem + "_gt.txt"
    with open(gt_path, "w") as fh:
        for tid, (x, y) in ref["gt"].items():
            fh.write(f"G {tid} {x!r} {y!r}\n")
    out = subprocess.run([binary, stem + ".txt", gt_path],
                         capture_output=True, text=True, check=True).stdout
    eid_true = read_fixture_true_ids(stem + ".txt")
    votes, pos, cost, cpp_metrics = {}, {}, float("nan"), None
    for line in out.splitlines():
        p = line.split()
        if p[0] == "MAP":
            f, eid, tr = int(p[1]), p[2], int(p[3])
            votes.setdefault(tr, Counter())[eid_true[f][eid]] += 1
        elif p[0] == "TRACK":
            pos[int(p[1])] = np.array([float(p[2]), float(p[3])])
        elif p[0] == "COST":
            cost = float(p[1])
        elif p[0] == "METRICS":       # C++ metrics port: rigid reflect scale nbr3
            cpp_metrics = [float(v) for v in p[1:]]
    est_true = {votes[tr].most_common(1)[0][0]: p for tr, p in pos.items()}

    gt = {int(k): np.array(v) for k, v in ref["gt"].items()}
    m = eval_topology(est_true, gt)
    return ref, {"rmse_rigid": m["rmse_rigid"],
                 "rmse_reflect": m["rmse_reflect"],
                 "gap": m["rmse_rigid"] - m["rmse_reflect"], "cost": cost,
                 # python metrics.py evaluated on the SAME C++ positions,
                 # to validate the C++ metrics port value-for-value
                 "py_on_cpp": [m["rmse_rigid"], m["rmse_reflect"],
                               m["scale"], m["neighbor_overlap"]],
                 "cpp_metrics": cpp_metrics}


def main():
    binary = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        HERE, "build", "mesh_estimate")
    stems = sorted(p[:-4] for p in glob.glob(os.path.join(HERE, "fixtures",
                                                          "case_*.txt"))
                   if not p.endswith("_gt.txt"))
    if not stems:
        sys.exit("no fixtures -- run cpp/make_fixture.py first")
    print(f"{'case':>18} | {'py rmse':>8} {'cpp rmse':>9} | "
          f"{'py gap':>7} {'cpp gap':>8} | {'py cost':>10} {'cpp cost':>10}")
    ok = True
    for stem in stems:
        ref, cpp = run_case(binary, stem)
        py = ref["python"]
        name = os.path.basename(stem)[5:]
        same_mirror = (py["gap"] > 20) == (cpp["gap"] > 20)
        close = abs(py["rmse_rigid"] - cpp["rmse_rigid"]) <= \
            max(0.02 * py["rmse_rigid"], 2.0)
        metrics_ok = cpp["cpp_metrics"] is not None and all(
            abs(a - b) <= 1e-6 * max(1.0, abs(a))
            for a, b in zip(cpp["py_on_cpp"], cpp["cpp_metrics"]))
        flag = "" if (close and same_mirror and metrics_ok) else "   <-- MISMATCH"
        ok &= close and same_mirror and metrics_ok
        print(f"{name:>18} | {py['rmse_rigid']:8.1f} {cpp['rmse_rigid']:9.1f} | "
              f"{py['gap']:7.1f} {cpp['gap']:8.1f} | "
              f"{py['cost']:10.1f} {cpp['cost']:10.1f} | "
              f"metrics {'ok' if metrics_ok else 'BAD'}{flag}")
    print("PARITY OK" if ok else "PARITY FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
