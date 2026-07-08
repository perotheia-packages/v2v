# Method comparison — Factor-Graph SLAM vs KMSR vs Particle Filter

One simulator (anonymous LoRa beacon stream, no GPS/identity), three estimators
on identical data. Reconstruct *local relative traffic topology*. This document
keeps the history of the comparison and the metaparameter findings.

Run it:

```
python run_common.py                     # default regime, figures + table
python run_common.py --overfit           # best-case (short window, high SNR)
python run_common.py --overfit --tuned   # + per-scenario SLAM optima (HEADLINE)
python run_common.py --shadow 1 --fading 0.5 --window 12   # manual regime
```

Every run writes timestamped figures `out/<stem>_<YYYYmmdd_HHMMSS>[_overfit].png`
and appends one row per (scenario, method) to `out/history.csv`. Nothing is
overwritten — runs accumulate.

## Metrics

| column | meaning |
|--------|---------|
| `RMSE`  | rigid (rotation+translation) Umeyama RMSE. Penalises a wrong global scale (the "squash"). |
| `sRMSE` | similarity (also fits scale) RMSE. Shape error with the unknown radio gain divided out. **Diagnostic only — uses GT, not deployable.** |
| `rRMSE` | best fit *allowing a mirror*. A large `RMSE→rRMSE` drop ⇒ the estimate is reflected. `mir ▲` flags it. |
| `scale` | fitted est→GT scale. `>1` ⇒ estimate squashed (smaller than reality). |
| `nbr@3` | neighbour-ranking overlap (Jaccard of 3-NN sets). **Scale-invariant by construction — the metric that matters** for collision/convoy/congestion. |

## Results by regime

### Default regime (window 22, shadow/fading 4.0/2.0 dB, σ_db≈4.5)

| scenario | method | RMSE | sRMSE | rRMSE | scale | nbr@3 | mir |
|----------|--------|-----:|------:|------:|------:|------:|:---:|
| Intersection | **SLAM** | 390 | 245 | 330 | 0.07 | **0.61** | ▲ |
| Intersection | KMSR | 239 | 235 | 239 | 2.56 | 0.16 | |
| Intersection | PF   | 239 | 239 | 239 | 1.26 | 0.11 | |
| Highway | **SLAM** | 139 | 109 | 139 | 1.23 | **0.96** | |
| Highway | KMSR | 464 | 422 | 464 | 5.83 | 0.19 | |
| Highway | PF   | 480 | 478 | 480 | 0.56 | 0.14 | |
| Grid | **SLAM** | 336 | 251 | 336 | 0.40 | **0.30** | |
| Grid | KMSR | 287 | 287 | 279 | 1.49 | 0.20 | |
| Grid | PF   | 288 | 284 | 273 | 0.60 | 0.19 | |

### Best-case + TUNED regime (`--overfit --tuned`: high SNR 1.0/0.5 dB, per-scenario SLAM window/K, σ decoupled at 4.5) — **HEADLINE**

| scenario | method | RMSE | nbr@3 | window | K |
|----------|--------|-----:|------:|:------:|:--:|
| Intersection | **SLAM** | **9.5** | **1.00** | 10 | 6 |
| Intersection | KMSR | 180 | 0.16 | | |
| Intersection | PF   | 177 | 0.11 | | |
| Highway | **SLAM** | **44.2** | **1.00** | 10 | 6 |
| Highway | KMSR | 429 | 0.24 | | |
| Highway | PF   | 445 | 0.04 | | |
| Grid | **SLAM** | 302 | **0.49** | 12 | 12 |
| Grid | KMSR | 268 | 0.21 | | |
| Grid | PF   | 284 | 0.15 | | |

**SLAM hits perfect neighbour ranking (1.00) on intersection and highway with
sub-50 m RMSE and no mirroring.** The grid is observability-capped at ~0.49
(below), and pushing K to 12 to chase it drives airtime to **695%** — the fix
runs straight into the channel wall.

### Earlier "overfit" (long window 40) — kept to show what NOT to do

A long window *wrecks* SLAM (non-stationarity): intersection
`5 m/0.96 (win 12) → 399 m/0.61 (win 22) → 550 m/0.26 (win 40)`. The overfit
preset was corrected to a short window after this.

## Findings

**1. SLAM is the method; its ceiling is near-perfect in its regime.** At short
window + high SNR it reaches **5 m / 0.96 ranking** at the intersection and
**47 m / 1.00 ranking** on the highway — recovering the baseline's tuned claim.

**2. Window length is SLAM's critical knob, and the obvious "overfit" (long
window) is backwards.** At high SNR the intersection goes
`5 m/0.96 (win 12) → 399 m/0.61 (win 22) → 550 m/0.26 (win 40)`. SLAM builds one
rigid constellation per window; a long window spans a non-stationary scene
(vehicles move ~1 km over 40 frames) and forces one rigid fit over incompatible
geometries. **More data hurts.** Use a short window.

**3. The intersection "mirroring" is SNR-driven, not a solver bug.** The range
cost is reflection-invariant, so the offset solve can land in the mirror basin.
A chirality resolver (`_resolve_reflection`) flips *offsets-only* mirrors using
the range cost itself (mirroring offsets while keeping odometry shapes is
self-inconsistent, so the cost rejects it). A *full* mirror that genuinely fits
the noisy ranges cannot — and should not — be flipped post-hoc. Lowering radio
noise clears the flag entirely (`4/2 dB → mirror; ≤2/1 dB → none`).

**4. The Gaussian range model helped KMSR, definitively.** Replacing the
median-RSSI→point-distance inversion with an inverse-variance Gaussian range
likelihood (σ derived from the dB noise) lifted KMSR's ranking into 0.16–0.28
and fixed a long-window divergence (added force normalisation + step clamp).
Still well below SLAM.

**5. The PF is model-limited, not compute-limited.** 600 particles × 5 resample
passes × Gaussian likelihood → still 0.07–0.26. It only constrains each track's
*radius* from a local origin (no bearing, no joint frame), so more compute on a
structurally blind filter stays blind. Needs a bearing/joint-frame redesign.

**6. Airtime is the binding constraint** (unchanged from baseline): 4.6–5.5×
channel saturation at 1 Hz; the estimator is never the bottleneck.

## Metaparameter tuning

`tune_sweep.py` sweeps SLAM at high SNR. **The decisive knob is the window
length (stationarity), not σ_rssi, huber, or K.** Per-scenario optima:

| scenario | k | window | nbr@3 | RMSE |
|----------|--:|-------:|------:|-----:|
| intersection | 6 | **10** | **1.00** | 9.5 m |
| highway | 6 | **10** | **1.00** | 44 m |
| grid | 12 | 12 | 0.49 | 302 m |

Window sweeps (high SNR):

```
grid:          k=8/w12 .464  k=12/w12 .493  k=12/w16 .214  k=12/w18 .143
intersection:  w10 1.000   w12 .964   w14 .857
highway:       w10 1.000   w12 1.000  w14 .964
```

Reading:
- **Short window dominates everywhere.** w10–12 ≫ w16–18. Longer windows span a
  non-stationary scene and collapse the topology (grid .49 → .14 from w12→w18).
- **K is a minor knob** except on the rigidity-limited grid, where K=12 nudges
  .46 → .49 — but at 695% airtime. Not a real win.
- **The grid is genuinely hard (~0.49 ceiling),** not under-tuned. Vehicles
  spread beyond the ~600 m radio horizon, so the observation graph fragments
  into weakly-coupled clusters. This is an observability limit; the only honest
  fixes are more vehicles (denser graph) or a larger radio horizon — both of
  which the airtime budget bounds.

These optima are baked into `TUNED` in `run_common.py` and applied with
`--tuned`.

## Free-roaming off-road trust analysis

`freeroam.py` + `freeroam_analyze.py`: agents move as a correlated random walk
in an open box (no roads), capped at 20 m/s, with 25% held **stationary** (zero
odometry). Density swept by varying N in fixed boxes (1000/1500/2500 m). Goal:
confirm the window off-road and find where SLAM can be **trusted** vs. where a
node is only *presence-detected*. All multi-seed (seeds 4–6).

**Window 10 confirmed off-road.** Sparse low-density free-roam reaches 5–8 m /
nbr@3 1.00 with no road geometry — the short-window rule is not a road artifact.

**Trust is governed by connected-component size, not by distance or local
graph-rigidity.** Averaged over seeds:

| resolvable component size | glob nbr@3 | median err |
|---------------------------|-----------:|-----------:|
| ≤ ~6 audible agents       | **1.00**   | 7–93 m     |
| ~8–12                     | 0.62–0.73  | 117–253 m  |
| ≥ ~20                     | ~0.61      | mixed, mirror-prone |

So **the practical SLAM-trustworthy unit is a small, mutually-audible cluster of
≲ 6–7 agents**, resolved to single-digit–tens-of-metres error and perfect
ranking. Past that, growing components accumulate global/partial reflection and
gauge ambiguities and per-node trust falls toward ~0.6. Agents beyond the
cluster (degree ≤ 1) are **presence-only**: heard, 780–1000 m error, 0.20
ranking — exactly the "far target, not topologically resolvable" case.

**Stationary agents resolve fine *inside* a trustworthy cluster.** Zero-odometry
nodes appear in the perfectly-resolved bins (~30% of them). SLAM's heading
constraint fixes the *global frame*; an individual stationary node is then
pinned by its neighbours' ranges. Useful for mixed-mobility fleets.

**Two tempting hypotheses were tested and REJECTED** (kept here so they are not
re-attempted):
- *"Local Laman rigidity (slack ≥ 3) predicts per-node trust."* It looked clean
  when pooling sparse + dense boxes, but **within a fixed dense regime it does
  not** — error vs. slack is non-monotonic. The pooled signal was rigidity
  proxying for density, not a node-level law.
- *"There is a ~300 m metric-radius gate."* Radius was confounded with
  rigidity/density; no clean independent threshold survived multi-seed checks.

The dominant per-node error source in *large* dense components is the
reflection/partial-mirror ambiguity (a component-level property), which is why
trust tracks component size rather than any per-node geometric quantity.

## Practical beacon envelope (`envelope.py`)

Fix the trustworthy unit (6–7 free-roaming agents) and sweep their spatial
**radius** (half the spawn box) from 10 m to 1000 m, high SNR, window 10, 20 m/s,
seeds 4–7. nbr@3 + reflection-robust RMSE per radius:

| radius | 6-agent nbr@3 / err | 7-agent nbr@3 / err | regime |
|-------:|--------------------:|--------------------:|--------|
| 10 m   | 0.72 / 4.7 m | 0.72 / 3.7 m | too tight — ranking degenerate |
| 50 m   | 0.74 / 8.9 m | 0.84 / 13 m  | warming up |
| **100–300 m** | **0.86–0.98 / 12–45 m** | **0.86–0.98 / 9–21 m** | **PLATEAU — trustworthy** |
| 400 m  | 0.96 / 27 m  | 0.79 / 79 m  | edge of plateau (seed-dependent) |
| 500 m  | 0.70 / 255 m | 0.91 / 81 m  | breaking up — error spikes |
| 650 m  | n/a (71% res) | 0.89 / 38 m (82% res) | fragmenting |
| ≥800 m | n/a (57–62% res) | n/a (57–68% res) | fragmented — no longer one cluster |

**Envelope = ~75 m to ~450 m cluster spread.** It is a *band*, bounded:
- **below (~75 m)** by RSSI range-resolution — agents packed within range noise
  have indistinguishable neighbour distances, so ranking is degenerate even
  though absolute RMSE is tiny (a few metres). Information starvation, not SLAM
  failure.
- **above (~450–500 m)** by the ~600 m radio horizon — edges lengthen, become
  numerically weak, the rigid solve destabilises (error 27 → 255 m), and past
  ~650 m the agents can no longer all hear each other so the cluster physically
  **fragments** (only 57–82% co-resolve). Beyond that = presence-only.

Sweet spot is **100–300 m spread**: nbr@3 0.86–0.98, error 4–15% of the spread,
robust across both cluster sizes and all seeds. More agents (7 vs 6) buy a little
more reach at the upper wall (more redundant edges).

NOTE: the script's auto "divergence knee" print is unreliable — it trips on the
lower tight-cluster degeneracy, not the upper wall. Read the curve, not the flag.

## Change log (code)

- `kmsr.py` — Gaussian inverse-variance range model (`_window_edges` returns a
  fused distance + σ); KMSR uses 1/σ² spring weights with normalised force and a
  per-step clamp; PF uses a Gaussian likelihood + multi-pass resampling.
- `metrics.py` — `rmse_reflect` (reflection-allowed fit) + fitted `scale`.
- `estimator.py` — `_resolve_reflection` chirality disambiguation.
- `run_common.py` — `--overfit`, `--shadow/--fading/--sigma-db/--fg-sigma`,
  `--tuned`, decoupled SLAM σ, timestamped figures, `out/history.csv`.
- `freeroam.py` — off-road correlated-random-walk beacon sim (20 m/s cap,
  stationary mix); emits a SimLog-compatible object.
- `freeroam_analyze.py` — density sweep + per-node trust analysis
  (component size / rigidity / degree / metric radius), reflection-robust align.
