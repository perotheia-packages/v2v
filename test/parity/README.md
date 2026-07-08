# meshtopo C++ port

C++17 port of the v2v components — the relative-topology estimator
(`HANDOFF_CPP_V2V.md`) and the alert-consensus module
(`HANDOFF2_CPP_ALERTS.md`) — following `up/ASSESSMENT.md` ("Concrete
recommendation", option 3): direct, dependency-free ports of the Python
references — dense Huber-LM, no Ceres/GTSAM/Eigen.

**Parity status (all acceptance checks pass):**
- Estimator: RMSE, mirror gap, and solver cost identical to Python on all
  four HANDOFF §7 cases, at ~90x the speed (0.2 s vs 19.4 s for the
  n=20/window=10 window, single core).
- Metrics (Umeyama rigid/reflect/scale + 3-NN overlap, closed-form 2x2 SVD):
  matches `metrics.py` to 1e-6 on the same positions. The rigid-vs-reflect
  gap is the runtime mirror detector HANDOFF §6 asks for in telemetry.
- Consensus: per-round fraction-correct curves match to ~3e-11 and final
  decisions are identical across all four fixture cases (eid/stitch keying,
  2 s/10 s rotation, 10-way with mid-run switch, binary 4-vs-2 vote).

## Layout

| file | ports | notes |
|---|---|---|
| `include/meshtopo/beacons.hpp` | `beacons.py` | input contract (HANDOFF §2) |
| `include/meshtopo/association.hpp` | `association.py` | Stage 1 track stitching (shared) |
| `include/meshtopo/graph.hpp` | `factors.py` + `graph.py` | 3 factors + dense Huber-LM |
| `include/meshtopo/estimator.hpp` | `estimator.py` | Stages 2–5b pipeline |
| `include/meshtopo/metrics.hpp` | `metrics.py` | Umeyama + mirror detector + nbr overlap |
| `include/meshtopo/consensus.hpp` | `consensus.py` | HANDOFF2 §3 alert consensus |
| `include/meshtopo/linalg.hpp` | — | Vec2 + pivoted Gaussian elimination |
| `tools/estimate_main.cpp` | — | estimator fixture CLI (`[gt.txt]` adds METRICS) |
| `tools/consensus_main.cpp` | — | consensus network replay CLI |
| `make_fixture.py` / `check_parity.py` | — | estimator+metrics acceptance harness |
| `make_consensus_fixture.py` / `check_consensus_parity.py` | — | consensus acceptance harness |

## Build & verify

```bash
cd cpp && cmake -B build && make -C build     # -> build/mesh_estimate, build/mesh_consensus
cd ..
python3 cpp/make_fixture.py                   # estimator fixtures + reference
python3 cpp/check_parity.py                   # PARITY OK expected
python3 cpp/make_consensus_fixture.py         # consensus fixtures + reference
python3 cpp/check_consensus_parity.py         # CONSENSUS PARITY OK expected
```

## Parity notes (read before "fixing" a mismatch)

- **Ordering matters.** Python iterates dicts in insertion order; with a
  fresh-per-window tracker that equals ascending track id, which is what the
  C++ `std::map` iteration reproduces. `anchor = max(present, key=len)` takes
  the FIRST maximum in that order — mirrored by a strictly-greater scan.
- **Restart RNG.** Stage 3's 5 Gaussian restarts come from numpy
  `default_rng(0)` in the reference; C++ cannot reproduce that stream. The
  fixture embeds the exact draws (`STARTS` block) and the CLI uses them; a
  standalone run falls back to a seeded `std::mt19937` (deterministic, but a
  different stream — multi-basin cases may then differ from Python).
- **Two Huber conventions, both intentional.** The Stage-3 offset solve caps
  the squared residual (`min(r², δ²)`) and weights H by `w²`; the Stage-5
  graph uses true Huber cost and weights both H and g by `w`. This mirrors
  the reference exactly — do not "unify" them.
- The mirrored parity cases validate identical *chirality behaviour*, not
  correctness of the mirror itself (HANDOFF §6/§7).

- **Consensus witness schedule.** The consensus parity fixtures embed the
  witness recruitment/switch schedule as EVENT lines (Python's recruitment
  uses numpy shuffling); the C++ replay applies them verbatim — in the fleet
  stack, witness status comes from the vehicle's own sensors instead.

## Everything from both handoffs is now ported

Integration left to the fleet stack: wire `TopologyEstimator` +
`ConsensusNode` to the real radio/beacon layer, share one `TrackManager`
per vehicle between them, retune `A`/`n` to the real radios (HANDOFF §5),
and surface the `metrics.hpp` rigid-vs-reflect gap as the mirror-validity
telemetry flag (HANDOFF §6).
