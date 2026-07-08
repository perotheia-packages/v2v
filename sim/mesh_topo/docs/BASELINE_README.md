# mesh_topo — privacy-preserving traffic topology from anonymous LoRa beacons

A simulator + factor-graph estimator for reconstructing *local relative traffic
topology* from anonymous Meshtastic/LoRa beacons that carry **no GPS, no
position, no identity** — only a rotating ephemeral ID, heading, speed, and RSSI
to the strongest-K neighbours.

The core formulation is **decentralised range-only relative-pose SLAM**: each
RSSI reading is a noisy range, the shared compass heading gives per-vehicle
odometry in a common frame, and the whole thing is solved as a factor graph.

## What's here

```
mesh_topo/
  roads.py        arc-length lane geometry + scenario builders
  vehicles.py     IDM car-following (convoys emerge, not hand-placed)
  radio.py        log-distance path loss + shadowing/fading/loss/sensitivity
  beacons.py      rotating ephemeral IDs + anonymous neighbour observations
  simulator.py    orchestration, ground-truth log, LoRa airtime accounting
  viz.py          aligned ground-truth-vs-estimate figures
  estimator/
    association.py  lift rotating EIDs -> persistent tracks (velocity stitching)
    factors.py      prior / odometry / RSSI-range factors (+ analytic Jacobians)
    graph.py        sparse Gauss-Newton / LM with Huber robust kernel
    estimator.py    beacons -> tracks -> factor graph -> relative topology
    metrics.py      Umeyama alignment, RMSE, neighbour-ranking, connectivity
run_demo.py       runs three scenarios + airtime sweep, writes figures
```

Run it:

```
python run_demo.py        # writes out/topology_panels.png, out/airtime.png
```

Pure NumPy/SciPy/Matplotlib — no GTSAM dependency. The factor interface maps
directly onto GTSAM/iSAM2 if an incremental backend is wanted later.

## How the estimator works

1. **Association.** Rotating EIDs are lifted into persistent tracks. With
   rotation off this is the identity; with rotation on, a newly-appeared EID is
   stitched to a recently-lost track by continuity of the *global-frame velocity
   vector* (heading+speed) — the cue that survives rotation.

2. **Reduced offset initialisation.** Within a track, integrating heading+speed
   gives the trajectory *shape and orientation exactly*, so the only unknowns
   are one 2D offset per track (~2N, not 2·N·F). These offsets are solved with a
   restarted, Huber-robust Gauss-Newton on the RSSI residuals. Because the
   shapes are fixed in the global frame, this problem is **not** rotation-
   invariant, so orientation stays pinned — which is what tames the range-only
   non-convexity that wrecks a naive initialisation.

3. **Full factor graph.** A per-`(track,frame)` position graph is then refined:
   odometry factors chain each track (and pin global rotation), RSSI factors in
   **dB space** couple tracks each frame (never inverting RSSI to a point
   distance), and a single anchor prior fixes the leftover translation gauge. A
   guard reverts to the offset solution if refinement increases the range cost.

4. **Evaluation** Umeyama-aligns the gauge-free estimate to ground truth and
   reports rigid RMSE plus K-nearest-neighbour overlap, restricted to the
   largest connected component of the observation graph (the locally
   recoverable neighbourhood).

## Results (largest connected component)

| scenario          |  N | rigid RMSE | nbr-overlap@3 | airtime @1 Hz |
|-------------------|----|-----------|---------------|---------------|
| Intersection      | 11 |   ~23 m   |    1.00       |   ~470 %      |
| Highway (chain)   | 14 |  ~305 m   |    0.95       |   ~470 %      |
| Urban grid        |  8 |  ~240 m   |    0.75       |   ~550 %      |

The figures (`out/topology_panels.png`) show the estimate (orange ▲) over
ground truth (blue ●) after alignment, with the observation graph in grey.

## Findings

**Airtime is the binding constraint, not estimation.** At 1 Hz with K=6 on
SF9/BW125, the channel saturates at ~3 audible vehicles and runs 4–8× over for
realistic fleets (`out/airtime.png`). Collision-grade (1 Hz) beaconing simply
does not fit the channel; usable operating points need longer intervals
(≥5–10 s) and/or smaller K, which in turn bounds the achievable update rate of
the topology estimate. This should drive the protocol design, not be an
afterthought.

**Observability is geometry-limited, and the failure modes are the expected
ones.** The estimator recovers metric topology cleanly where the observation
graph is dense and rigid (the intersection's funnelled crossing: ~23 m, perfect
ranking). Where it isn't, it degrades exactly as range-only SLAM should:

- *Highway* is a near-1D chain. Longitudinal ordering and spacing are recovered
  essentially perfectly, but lateral lane offset is barely observable (a few
  metres of separation over tens of metres of range), and absolute error
  accumulates along the chain. In the figure the error vectors are almost purely
  lateral — a direct visual confirmation of the observability analysis.
- *Grid* is rigidity-limited: spread over an area with a ~600 m radio horizon,
  K=6 is only marginally rigid (Laman-style edge deficiency) and neighbour
  ranking sits near chance; raising K to 8 lifts it to ~0.75. More independent
  range edges per node, not lower noise, is what buys observability here.

**Neighbour ranking is the meaningful metric; metric RMSE is loose by design.**
For collision/convoy/congestion the *ordering* of nearby vehicles matters more
than absolute coordinates, and ranking stays high (0.75–1.0) even where global
RMSE drifts into the hundreds of metres.

## Deliberate simplifications / next steps

- **Association under rotation** is v1 (velocity-continuity Hungarian). It is the
  central coupled problem and the main hardening target; the rotation *period*
  is the privacy/utility knob and deserves a dedicated sweep.
- **Privacy has no metric yet.** The claim needs a threat model and a
  de-anonymisation score (e.g. re-identification rate vs rotation period) to be
  more than an assertion.
- **Calibration.** The estimator currently uses the true path-loss `(A, n)`;
  real use needs online calibration, and RSSI shadowing is spatially correlated
  in ways a per-link Gaussian only crudely captures.
- **Backend.** Batch LM per window is fine for these sizes; iSAM2 (GTSAM) is the
  drop-in for incremental, real-time updates over long windows.
- **Method B.** A Rao-Blackwellised / factored particle filter would be the
  natural comparison point against this factor-graph estimator.
