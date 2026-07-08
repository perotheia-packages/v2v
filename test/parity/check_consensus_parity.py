"""Compare the C++ consensus replay against the Python reference
(HANDOFF2_CPP_ALERTS.md section 7 acceptance check).

Usage:  python3 cpp/check_consensus_parity.py [path/to/mesh_consensus]
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    binary = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        HERE, "build", "mesh_consensus")
    stems = sorted(p[:-4] for p in glob.glob(
        os.path.join(HERE, "fixtures", "consensus_*.txt")))
    if not stems:
        sys.exit("no fixtures -- run cpp/make_consensus_fixture.py first")
    print(f"{'case':>14} | {'max |dfrac|':>11} | {'final decisions':>16}")
    ok = True
    for stem in stems:
        ref = json.load(open(stem + ".json"))
        out = subprocess.run([binary, stem + ".txt"], capture_output=True,
                             text=True, check=True).stdout
        frac, final = {}, {}
        for line in out.splitlines():
            p = line.split()
            if p[0] == "FRAC":
                frac[int(p[1])] = float(p[2])
            elif p[0] == "DEC":
                final[p[1]] = int(p[2])
        dmax = max(abs(frac[i] - v) for i, v in enumerate(ref["frac"]))
        same = final == ref["final"]
        good = dmax <= 0.08 and same
        ok &= good
        name = os.path.basename(stem)[10:]
        print(f"{name:>14} | {dmax:11.4g} | "
              f"{'identical' if same else 'DIFFER':>16}"
              f"{'' if good else '   <-- MISMATCH'}")
    print("CONSENSUS PARITY OK" if ok else "CONSENSUS PARITY FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
