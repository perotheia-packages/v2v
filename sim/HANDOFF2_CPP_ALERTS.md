# Handoff 2: Cooperative-Alert Consensus → C++ V2V stack

**Audience:** C++ engineer extending the v2v fleet stack from
`HANDOFF_CPP_V2V.md` (the topology estimator). Read that first — this
component shares its beacon input and its Stage-1 association module.
**Source of truth:** `mesh_topo/consensus.py` (Python reference, ~140 lines)
and `run_consensus.py` (the experiments double as acceptance tests). Match the
math, not the data structures.

**Status:** validated in simulation across scenarios, EID rotation periods,
witness counts, beacon loss, and the deployable LoRa beacon rate. The
algorithm was deliberately *simplified* during validation (see §5.3) — do not
re-add complexity from GBP literature that the reference no longer contains.

**Provenance note:** the mechanism is a clean-room implementation of the
consensus idea published in the DANCeRS paper (Patwardhan & Davison, ICRA
2026), heavily adapted (broadcast medium, provenance caps, binary topics).
No DANCeRS code was used or may be used — its license is non-commercial.

---

## 1. What this component does

Distributed agreement on **binary alert topics** ("hazard on topic k:
present/absent") across an anonymous vehicle mesh — no coordinator, no
identities, no positions. Each vehicle holds, **per topic**, one scalar belief
`x ∈ [0,1]` as a Gaussian `(mu, lam)` (lam = precision = 1/variance). A
vehicle that directly observes the topic ("witness") carries a tight prior at
0 or 1; everyone else a weak prior at 0.5. Beliefs ride the existing beacon
(~5 B/topic); each receiver fuses heard beliefs as Gaussian messages.
Agreement emerges in a few beacon rounds; the network re-converges when
witnesses change their observation.

It does NOT need the topology estimator's output. It reuses only:
- the beacon transport (one broadcast per vehicle per interval), and
- the Stage-1 association (`TrackManager`) to key neighbours across EID
  rotation (recommended, not load-bearing — see §7 E1).

Everything is scalar arithmetic. No Eigen, no solver, no factor graph.

## 2. Data contract — beacon extension

```cpp
struct AlertBelief {
    uint8_t topic;     // topic id; one independent consensus instance per topic
    // wire format: 2 x f16 + 1 flag bit (~5 B with the topic id)
    float   mu;        // sender's belief mean over [0,1]
    float   lam;       // sender's belief precision (1/variance)
    bool    witness;   // sender DIRECTLY observes this topic right now
};
// Beacon (handoff 1 §2) gains:  std::vector<AlertBelief> alerts;
```

- The `witness` provenance bit is **load-bearing** (§5.1), not telemetry.
- Airtime: +5 B/topic ≈ +5–6% on the 52 B baseline beacon (+30% for 4 topics).
  The binding channel constraint is the baseline beacon itself, not this
  payload (§6.1).

## 3. Algorithm (per vehicle, per topic)

State: prior `(eta0, lam0)`; a per-neighbour store
`key -> {eta, lam, t_last}`; nothing else. Information form throughout:
`eta = lam * mu`.

**3.1 Own observation → prior.**
Witness observing present/absent: `mu0 = 1.0 / 0.0`, `sigma = 0.05`
(`lam0 = 400`). Uninformed: `mu0 = 0.5`, `sigma = 2.0` (`lam0 = 0.25`).
When the observation changes, overwrite the prior — nothing else to reset.

**3.2 Neighbour key.** For each beacon heard, key its sender by the
persistent track from the association module (handoff 1 §3 Stage 1, one
instance per vehicle fed with the beacons *it* hears), with
`lost_after = 3 x beacon_interval`. Fallback: raw EID (costs ~25% slower
re-convergence, still correct — §7 E1).

**3.3 Incoming message.** For each heard `AlertBelief (s_mu, s_lam, s_wit)`:

```
lam_m = 1 / (1/s_lam + sigma_c^2)        # through the smoothness potential
eta_m = lam_m * s_mu                     # sigma_c = 0.1
cap   = s_wit ? cap_witness : cap_hearsay      # 300 / 30  (see §5.1)
if lam_m > cap: eta_m *= cap/lam_m; lam_m = cap
store[key] = 0.5 * (eta_m, lam_m) + 0.5 * store[key]   # damping EMA (0.5)
store[key].t_last = now                  # first sighting: no EMA, store as-is
```

**3.4 Belief, decision, broadcast.** After processing a round:

```
(eta, lam) = (eta0, lam0) + sum of store entries with now - t_last <= lost_after
mu = eta / lam
decision  = (mu > 0.5)                   # threshold IS the majority vote
broadcast = AlertBelief{topic, mu, lam, witness = am_i_a_witness}
```

Prune store entries older than `4 x lost_after` (bounded memory; entries
between 1x and 4x are kept but excluded from the belief sum, so a returning
neighbour resumes its EMA).

That is the whole algorithm.

## 4. Config — tuned values, port as defaults

| param | value | meaning |
|---|---|---|
| `sigma_witness` | 0.05 | witness prior sigma (lam 400) |
| `sigma_uninformed` | 2.0 | uninformed prior sigma at 0.5 |
| `sigma_consensus` | 0.1 | smoothness potential; also ceils any message at lam 100 |
| `cap_witness` | 300 | witness-message precision cap (smoothness ceiling of 100 binds first) |
| `cap_hearsay` | 30 | relayed-message precision cap — see §5.1 |
| `damping` | 0.5 | EMA weight of the new message |
| `lost_after` | 3 x beacon interval | message expiry (and association lost_after) |
| prune | 4 x lost_after | drop store entries entirely |

The reference also has `robust_c` (Huber weight on disagreeing messages).
Leave it **off**: it does not fix anything binary topics don't already fix,
and it protects a wrong crowd average when misused on N-ary scalars (§5.2).

## 5. Load-bearing design decisions — do NOT change these

**5.1 The provenance caps are what make the network able to change its
mind.** Without them, relayed confidence inflates through graph cycles until
the crowd's echo (~10 live neighbours x message precision) outweighs the
witnesses' actual observations — the network converges once and then can
never re-converge (we measured exactly this: `re-conv = never` at every
rotation period, even with rotation off). Invariant to preserve if you retune:
`(expected live neighbours) x cap_hearsay < witness prior lam` (here
10 x 30 < 400). A crowd of any size must lose to one direct observation.

**5.2 One binary consensus per topic — never one scalar over N alert types.**
Gaussian consensus *averages*: on a 10-way scalar, camps at decision 2 and 7
settle on a meaningless 3–4 (and a Huber kernel protects the wrong average
rather than breaking it — measured, §7 E2). On a binary topic,
averaging + threshold is a precision-weighted majority vote and the 4-vs-2
conflict resolves majority-correct 27/27 (§7 E3). Alert types are categorical;
give each its own instance.

**5.3 No echo cancellation.** Textbook broadcast-GBP subtracts the receiver's
own reflected contribution from each incoming belief (per-edge divide-out).
We implemented it, ablated it, and **removed** it: with the provenance caps in
place it only added transients (initial convergence 9 s with, 1 s without;
re-convergence unchanged). Do not reintroduce it — the caps are the echo
control.

**5.4 Timeouts scale with the beacon interval.** `lost_after` and the
association window are in *rounds*, not seconds. At the deployable 6 s
interval, a fixed 3 s expiry would silently kill every neighbour entry
between rounds.

**5.5 A lone witness cannot flip the network — leave it that way.** One
witness converges an empty network but cannot overturn an established
consensus (final 0.29, §7 E5). That is the spoof/fault containment: a single
malicious or faulty "witness" bit cannot move the fleet. Two concurring
witnesses can. Do not "fix" single-witness latency by raising caps.

## 6. Known limitations (accepted)

1. **Latency is channel-bound, not algorithm-bound.** At SF9/125k the 52 B
   baseline beacon alone is 329 ms — 15 vehicles at 1 Hz is 493% channel
   utilisation; even SF7 is 154%. Deployable ≈ SF7 with ~6 s intervals
   (~25% util). At that rate: converge ~6 s, re-converge ~170 s (§7 E7). If
   alert latency matters, send alerts as their own tiny packet (~31 ms at
   SF7) at a higher rate instead of widening the topology beacon.
2. **Alerts reach the radio-connected component only** (a 2.5 km highway
   with ~600 m radio horizon re-converges in 32 s but new far-away joiners
   learn the alert only as they approach — usually the wanted semantics for
   local hazards).
3. Robust to 75% extra per-link beacon loss (re-convergence degrades
   27 s → 33 s at 1 Hz); no cliff was found below that.

## 7. Validation parity (how to know your port is correct)

Reproduce with `python3 run_consensus.py --seeds 3` (deterministic, seeds
0..2; intersection, 15 vehicles with churn, 3 witnesses unless stated; alert
flips at t = 60 s; times to 90% of uninformed vehicles at the currently
correct decision):

| experiment | expected |
|---|---|
| E1 keying x rotation {off..2 s} | converge 1 s everywhere; re-converge 27–29 s (stitch keying) vs 33–41 s (raw EID); final ≥ 0.99 in all 10 cells |
| E2 10-way scalar, camps 4 x d2 vs 2 x d7 | uninformed all land on 3–4 (the averaging failure this design forbids; Huber identical) |
| E3 binary topic, 4 present vs 2 absent | majority wins 27/27 |
| E5 witnesses 1 / 2 / 3 / 5 | final 0.29 / 1.00 / 1.00 / 1.00; re-conv never-ish / 37 s / 27 s / 20 s |
| E6 extra drop 0.25 / 0.50 / 0.75 | re-conv 29 / 30 / 33 s, final 1.00 |
| E7 6 s beacons, 600 s, flip at 300 s | converge 6 s, re-converge 168 s, final 1.00 |

E2 is a *negative* control: it validates that your scalar machinery reproduces
the averaging pathology — production only ever instantiates binary topics.

## 8. Suggested C++ shape

- A self-contained module: `AlertConsensus { topic -> {prior, store} }`, plain
  `double`s, no external deps. Everything in §3 is ~100 lines.
- One association (`TrackManager`) instance per vehicle serves both this and
  the topology estimator — share it, keyed by the same heard-beacon stream.
- Per-topic memory: ~3 doubles + timestamp per live neighbour, bounded by the
  prune rule. Real-time cost is negligible next to the estimator's solves.
- Wire encoding: f16 is plenty for `mu` (in [0,1]) and `lam` (≤ ~1000).

## 9. File map (Python reference)

- `mesh_topo/consensus.py` — the algorithm (§3), START HERE
- `run_consensus.py` — experiments E1–E7 + airtime table = acceptance tests
- `mesh_topo/estimator/association.py` — the shared Stage-1 track stitching
- `up/ASSESSMENT.md` — why this design: DANCeRS evaluation, the confidence-
  inflation failure, the echo-cancellation ablation, all measured findings
- `out/consensus_*.png` — reference figures (rotation sweep; generality)
