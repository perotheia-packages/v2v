# Handoff: Relative-Topology SLAM → C++ V2V stack

**Audience:** C++ engineer integrating the mesh-topology estimator into the v2v stack.
**Source of truth:** `mesh_topo/estimator/` (Python reference). This document is the
contract + algorithm spec to port from. The Python is the *behavioural reference*;
match its math, not its data structures.

**Status:** baseline is clean, tuned, and verified. There is **one known, accepted
limitation** (residual local mirroring) that is a fundamental property of the input
data — NOT a bug to fix in the port. See §6.

---

## 1. What this component does

Each vehicle periodically broadcasts a **beacon**: its own ephemeral id, heading,
speed, and a list of `(neighbor_id, RSSI)` it currently hears. The estimator
consumes a **sliding time window** of all beacons heard and reconstructs the **2D
relative positions** of every vehicle (a "track") in a shared **local frame** — no
GPS, no global coordinates. Output is per-track latest-frame position + velocity.

- Input: ranges are **only** implied by RSSI (a log-distance path-loss model).
- There is **no absolute reference**: the solution is gauge-free up to a global
  rotation + translation, both pinned internally (heading odometry fixes rotation,
  an anchor prior fixes translation).
- It is a **batch solve over a window**, re-run each step on the latest window. It
  is NOT an incremental filter. Porting as "rebuild + solve per window" is correct
  and matches the reference.

## 2. Input data contract

Port these structs (see `mesh_topo/beacons.py`). Field names map 1:1.

```cpp
struct NeighborObs {
    std::string neighbor_eid;   // ephemeral id of a heard neighbor
    double      rssi;           // dBm, as measured
};
struct Beacon {
    double      t;              // timestamp (s)
    std::string eid;            // sender ephemeral id (may rotate over time, see §3)
    uint64_t    seq;            // sender sequence no. (not used by estimator math)
    double      heading_deg;    // global-frame heading (deg). REQUIRED, see note.
    double      speed_mps;      // speed (m/s). REQUIRED.
    std::vector<NeighborObs> neighbors;
    // true_id: simulator-only ground truth. DO NOT pass to the estimator.
};
```

**Critical input assumptions (must hold in the real v2v stack):**
- `heading_deg` + `speed_mps` are in a **shared global frame** (e.g. true north /
  compass). The whole approach hinges on this: per-vehicle velocity is what pins
  global rotation and stitches rotating ids. If your radios only have relative
  heading, this estimator does not apply as-is.
- RSSI is a usable range proxy under the path-loss model `rssi = A - 10·n·log10(d)`.
  Defaults `A = -40 dBm`, `n = 2.8`. **These must be re-tuned to your real radios**
  (see §5). Wrong A/n ⇒ a global scale error (everything uniformly too big/small).

## 3. Pipeline (port these stages in order)

Reference: `mesh_topo/estimator/estimator.py::TopologyEstimator.estimate()`.

### Stage 1 — Association (ephemeral id → persistent track)
`association.py::TrackManager`. Ephemeral ids may rotate for privacy. A vanished
id is **stitched** to a newly-appeared one by **velocity-vector continuity**
(heading+speed): greedy nearest assignment, gate `|Δv| ≤ 6 m/s`, a track is
"lost" after `3 s` unseen. With id-rotation off this is the identity map.
- Output: per-frame `map<eid, track_id>`.
- If your stack already has stable vehicle ids, you may replace this with the
  identity map — but keep the interface, the rest of the pipeline keys on `track_id`.

### Stage 2 — Odometry shapes
`_odom_shapes()`. For each track, integrate its own velocity across the window to
get a per-frame displacement `shape[track][f]` relative to that track's first
frame. This is the per-track motion path; it is **fixed in the global frame**
(because heading is global) and is what makes the offset solve well-conditioned.
- `vel = speed_mps · (cos(heading), sin(heading))`, midpoint integration:
  `shape[b] = shape[a] + 0.5·(v_a + v_b)·dt`.

### Stage 3 — Initial offsets (the core nonlinear solve)
`_solve_offsets()`. Reduced parameterization: **one 2D offset per track**, with
`position(track,f) = offset[track] + shape[track][f]`. Solve for the offsets that
best fit all RSSI ranges. This is far better conditioned than solving every
per-frame point because orientation is already pinned by the shapes.
- **Cost:** for each observed edge `(i,j,frame,rssi)`,
  `r = (A − 10·n·log10(d) − rssi) / sigma_rssi`, `d = ‖pos_i − pos_j‖` (clamp `d ≥ 1`),
  robustified by a **Huber cap** at `huber_delta = 6` (cost contribution
  `min(r², huber_delta²)`).
- **Optimizer:** Levenberg-Marquardt on the `2N` offset vector. Analytic Jacobian
  of the range residual w.r.t. a point:
  `dr/dx_i = (−10·n / ln10) · (x_i − x_j) / d² / sigma_rssi`  (and `−` that for `x_j`).
- **Translation anchor:** add `I/anchor_sigma²` to the most-observed track's
  diagonal block and pull it toward its current value (pins the free translation).
- **Multiple restarts:** 1 zero start + 5 Gaussian starts (`sigma = 120 m`, fixed
  RNG seed `0` for determinism), each anchored to origin; keep the **lowest-cost**
  result. The restarts guard the residual non-convexity. Determinism matters for
  reproducibility — use a fixed seed in C++ too.

### Stage 4 — Global reflection resolution
`_resolve_reflection()`. Range cost is **reflection-invariant** (it only sees
pairwise distances), so Stage 3 can land in the mirror-image basin. Mirror all
offsets about the anchor's x-axis and keep whichever of {layout, mirror} has the
lower range residual. This resolves a **global** flip only (see §6 for the limit).

### Stage 5 — Full per-frame factor-graph refinement
`graph.py::FactorGraph`, built in `estimate()`. Promote to a full graph with one
2D variable **per (track, frame)**, initialized from `offset + shape`, and solve
with the same Huber LM. Three factor types (`factors.py`):
- **PriorFactor** — soft pull to a target. Used as a weak prior (`sigma = 1e3`,
  keeps isolated nodes numerically sane) on every variable, and as the strong
  anchor (`sigma = anchor_sigma = 0.5`) on the anchor's first frame at origin.
  `residual = (x − target)/sigma`, `J = I/sigma`.
- **OdometryFactor** — between two consecutive frames of one track:
  `residual = ((x_b − x_a) − delta)/sigma`, `delta = v·dt`,
  `sigma = sigma_odom · max(dt,1)`, `sigma_odom = 1.5`. Jacobians `±I/sigma`.
  This is what pins **global rotation** across the window.
- **RangeRSSIFactor** — the dB-space range residual from Stage 3, now per-frame.
  Mutual observations (i hears j AND j hears i) add two factors → stronger.

### Stage 5b — Refinement guard (do not skip)
After the full solve, if the per-frame refinement **increased** the range residual
by >5% vs the Stage-3 offset init, **discard it** and keep `offset + shape`. The
full solve has many more DOF and can overfit noise; this guard makes the refinement
strictly non-harmful. (`if range_cost(full) > range_cost(init)·1.05: use init`.)

### Output
Per track: latest-frame position (`sol[(track, last_frame)]`) and velocity
(`v` at the last frame). Plus the full per-(track,frame) solution if you need
trajectories.

## 4. Config (EstConfig) — tuned values, port as defaults

| param | value | meaning |
|---|---|---|
| `A` | −40.0 | path-loss intercept (dBm at 1 m) — **re-tune to real radio** |
| `n` | 2.8 | path-loss exponent — **re-tune to real radio** |
| `sigma_rssi` | 4.5 | RSSI noise (dB); range-factor whitening |
| `sigma_odom` | 1.5 | per-step odometry trust (m) |
| `anchor_sigma` | 0.5 | translation anchor strength (m) |
| `weak_prior_sigma` | 1e3 | weak prior on every var (numerical) |
| `huber_delta` | 6.0 | robust cap on all residuals |

Plus association: `gate_vel = 6.0 m/s`, `lost_after_s = 3.0 s`.

## 5. Tuning notes for real radios (important)
- **`A`, `n` set the scale.** Calibrate from real RSSI-vs-distance data
  (`A` = mean RSSI at 1 m, `n` = slope of RSSI vs `log10 d`). Getting these wrong
  shows up as a **global scale error**, easy to spot against any known distance.
- **`sigma_rssi`** should match the real fading std. A separate fact worth knowing
  (recorded in repo notes): the SLAM accuracy is most sensitive to using a **short
  window**, not to `sigma_rssi`/neighbor-count — long windows hurt topology because
  the constellation moves too much within them (non-stationarity). Start with a
  short window and only grow it if connectivity is too sparse.

## 6. KNOWN LIMITATION — residual mirroring (accepted, do NOT try to "fix" in C++)

After a good solve some runs show a **local mirror**: a weakly-constrained
sub-group of vehicles is folded (reflected) relative to the rest, while the bulk is
correct. **This is a fundamental limit of range + heading/speed data, not a bug.**

Why: pairwise distances are mirror-invariant, so range cost cannot distinguish a
sub-group from its reflection. The only signal that *could* break it is the
tangential (which-way-it-swings) component of relative motion — and it was measured
to be **at the information floor** for these scenarios: the per-window chirality
vote is below 50% correct on most cases and is temporally autocorrelated, so it
cannot be reweighted, accumulated across windows (Bayesian), or fed into the solver
without making good cases *worse*. This was established exhaustively (range-rate,
angular, swept-area, in-solver basin-shaping, multi-window Bayes, window sweep —
all fail a ground-truth sign check).

**Implication for the port:**
- Do **not** spend effort adding mirror-resolution heuristics from heading/speed —
  it has been tried and does not work. The Python `_resolve_reflection` (global flip
  only) is the correct, complete behaviour to match.
- The estimator already exposes the right gauge (`umeyama` rigid-vs-reflect RMSE in
  `metrics.py`) to **detect** when a result is mirrored — wire that into telemetry
  if downstream consumers need a confidence/validity flag.
- The **only** real fix is a new observable the radios would have to provide:
  **angle-of-arrival** (or per-antenna phase). If/when the v2v hardware can supply a
  bearing to neighbors, that breaks chirality directly and is the path to pursue.
  Until then, treat local mirroring as a known failure mode and gate on the
  rigid-vs-reflect detector.

## 7. Validation parity (how to know your port is correct)
Reproduce these reference numbers from the Python (`freeroam_analyze.py`,
`sigma_rssi=4.5`, window=10, 20 m/s, 25% stationary). RMSE is after rigid Umeyama
alignment to ground truth; `gap` = rigid − reflect RMSE (large gap ⇒ mirrored):

| n | window | seed | RMSE (m) | mirror gap (m) |
|---|---|---|---|---|
| 20 | 10 | 0 | 482.4 | 154.6 (mirrored) |
| 20 | 6  | 4 | 602.8 | 177.8 (mirrored) |
| 14 | 6  | 2 | 346.1 | 0.0 (clean) |
| 10 | 10 | 3 | 284.9 | 0.0 (clean) |

The mirrored rows are **expected** (see §6) — they validate that your port has the
same chirality behaviour, not that it's broken. Match the clean rows tightly; the
mirrored rows confirm the global-flip resolver behaves identically.

## 8. Suggested C++ stack
- Factor graph + LM: **GTSAM** or **Ceres**. The three factors in §5 map directly to
  custom Ceres cost functions / GTSAM factors. The Huber kernel is built-in to both.
- The Stage-3 reduced offset solve can be its own small Ceres problem (2 params per
  track) — keep it separate from the Stage-5 full graph; the two-stage structure is
  load-bearing for conditioning, don't collapse it into one solve.
- Keep the **fixed RNG seed** for restarts so results are reproducible across runs.

## 9. File map (Python reference)
- `estimator/estimator.py` — pipeline + offset solve + reflection (275 lines, START HERE)
- `estimator/factors.py` — the 3 factor residuals + Jacobians
- `estimator/graph.py` — generic Huber LM factor-graph solver
- `estimator/association.py` — ephemeral-id → track stitching
- `estimator/metrics.py` — evaluation only (Umeyama align, rigid/reflect RMSE,
  neighbor overlap). The rigid-vs-reflect RMSE is the **mirror detector** from §6.
- `freeroam_analyze.py`, `run_common.py` — drivers / how a window is selected & scored.
