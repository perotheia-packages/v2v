"""Cooperative-alert consensus under rotating ephemeral ids ("rotating groups").

Runs the broadcast-GBP best-of-N consensus (mesh_topo/consensus.py) on top of
the anonymous beacon simulator and stress-tests the one thing the mechanism's
bookkeeping depends on: stable neighbour identity. Sweep the EID rotation
period against the two neighbour-keying modes (naive eid vs velocity-stitched
tracks), on a scenario with population churn (vehicles leave and join).

  python run_consensus.py               # rotation sweep + camps probe + figure
  python run_consensus.py --seeds 5     # more seeds per cell

Outputs: out/consensus_<ts>.png + a printed table.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mesh_topo.consensus import ConsensusConfig, ConsensusNode, decision_to_x
from mesh_topo.roads import RoadNetwork
from mesh_topo.simulator import (SimConfig, Simulator, beacon_payload_bytes,
                                 lora_airtime_s)

TARGET = 2          # the "true" alert decision witnesses observe
N_DECISIONS = 10
N_WITNESS = 3


# ---------------------------------------------------------------------- #
def run_consensus_pass(log, ccfg: ConsensusConfig, rng: np.random.Generator,
                       camps: dict[int, int] | None = None,
                       switch: tuple[float, int] | None = None,
                       drop_p: float = 0.0, record: list | None = None,
                       events: list | None = None):
    """Replay a beacon log through per-vehicle consensus nodes.

    camps: {decision: n_witnesses}; default {TARGET: N_WITNESS}. Witness count
    per camp is held constant: when a witness despawns, the newest arrival is
    promoted (the hazard stays observed by whoever is passing it).
    switch: (t_switch, new_decision) -- at t_switch every witness re-observes
    and re-primes its prior to new_decision (the hazard state changed).
    record: optional list; if given, one viewer frame per round is appended
    (see mesh_topo/consensus_viz.py for the frame schema).
    Returns (frac_correct_per_round, final_decisions_of_uninformed).
    """
    camps = dict(camps or {TARGET: N_WITNESS})
    nodes: dict[int, ConsensusNode] = {}
    witness_of: dict[int, int] = {}          # true_id -> camp decision
    frac_correct = []
    switched = False

    for r, (t, beacons) in enumerate(zip(log.times, log.beacons)):
        present = [b.true_id for b in beacons]
        if switch is not None and not switched and t >= switch[0]:
            switched = True
            new_d = switch[1]
            if events is not None:
                events.append(("switch", r, new_d))
            camps = {new_d: sum(camps.values())}
            sig = ccfg.sigma_witness
            for i in list(witness_of):
                witness_of[i] = new_d
                if i in nodes:
                    x = decision_to_x(new_d, ccfg.n_decisions)
                    nodes[i].prior_eta, nodes[i].prior_lam = x / sig**2, 1 / sig**2
        target_now = switch[1] if (switch is not None and switched) else TARGET
        # keep each camp's witness headcount constant despite churn
        alive = {d: sum(1 for i in present if witness_of.get(i) == d) for d in camps}
        for d, want in camps.items():
            recruits = [i for i in present if i not in witness_of and i not in nodes]
            rng.shuffle(recruits)
            for i in recruits[: max(want - alive[d], 0)]:
                witness_of[i] = d
                if events is not None:
                    events.append(("witness", r, i, d))
        for b in beacons:
            if b.true_id not in nodes:
                nodes[b.true_id] = ConsensusNode(ccfg, witness_of.get(b.true_id))

        by_eid = {b.eid: b for b in beacons}
        bcast = {b.eid: (nodes[b.true_id].bcast_eta, nodes[b.true_id].bcast_lam,
                         nodes[b.true_id].witness)
                 for b in beacons}                      # simultaneous snapshot
        for b in beacons:
            heard = [(by_eid[o.neighbor_eid], *bcast[o.neighbor_eid])
                     for o in b.neighbors if o.neighbor_eid in by_eid
                     and (drop_p == 0.0 or rng.random() >= drop_p)]
            nodes[b.true_id].step(t, heard)

        ok = sum(1 for b in beacons
                 if nodes[b.true_id].decision(t) == target_now
                 and b.true_id not in witness_of)
        n_plain = sum(1 for b in beacons if b.true_id not in witness_of)
        frac_correct.append(ok / max(n_plain, 1))

        if record is not None:
            idx = {b.true_id: k for k, b in enumerate(beacons)}
            vs = []
            for b in beacons:
                st = log.ground_truth[r][b.true_id]
                rot = (r > 0 and b.true_id in log.eid_of[r - 1]
                       and log.eid_of[r][b.true_id] != log.eid_of[r - 1][b.true_id])
                d = nodes[b.true_id].decision(t)
                vs.append({"x": round(float(st[0]), 1), "y": round(float(st[1]), 1),
                           "d": d, "w": b.true_id in witness_of,
                           "ok": d == target_now, "rot": rot})
            edges = [[idx[b.true_id], idx[by_eid[o.neighbor_eid].true_id]]
                     for b in beacons for o in b.neighbors
                     if o.neighbor_eid in by_eid]
            record.append({"t": t, "gt": target_now,
                           "fc": round(frac_correct[-1], 3), "v": vs, "e": edges})

    final = {b.true_id: nodes[b.true_id].decision(log.times[-1])
             for b in log.beacons[-1] if b.true_id not in witness_of}
    return np.array(frac_correct), final


def one_cell(rotation_s: float, key_mode: str, seed: int,
             camps=None, switch=None, robust_c=None, n_decisions=N_DECISIONS,
             net_fn=None, drop_p=0.0, beacon_interval_s=1.0, duration_s=120.0,
             lost_after_s=3.0, record=None):
    net = (net_fn or (lambda: RoadNetwork.intersection(arm=450)))()
    scfg = SimConfig(n_vehicles=15, duration_s=duration_s,
                     beacon_interval_s=beacon_interval_s,
                     eid_rotation_s=rotation_s, seed=seed)
    log = Simulator(net, scfg).run()
    ccfg = ConsensusConfig(n_decisions=n_decisions, key_mode=key_mode,
                           robust_c=robust_c, lost_after_s=lost_after_s)
    rng = np.random.default_rng(seed + 1000)
    return run_consensus_pass(log, ccfg, rng, camps, switch, drop_p, record)


def mean_curve(runs):
    m = min(len(c) for c in runs)
    return np.mean([c[:m] for c in runs], axis=0)


def curve_stats(curve, t_switch, dt=1.0):
    above = np.nonzero(curve >= 0.9)[0]
    t90 = f"{above[0] * dt:.0f}" if len(above) else "never"
    re_above = np.nonzero(curve[int(t_switch / dt):] >= 0.9)[0]
    reconv = f"{re_above[0] * dt:.0f}" if len(re_above) else "never"
    return t90, reconv, curve[-20:].mean()


# ---------------------------------------------------------------------- #
SCENARIOS = {"intersection": lambda: RoadNetwork.intersection(arm=450),
             "highway": lambda: RoadNetwork.straight_highway(n_lanes=3, length=2500),
             "grid": lambda: RoadNetwork.grid(blocks=2, block=300)}


def record_scenario(name: str, seed: int = 0, rotation_s: float = 10.0,
                    switch=(60.0, 7)):
    """One representative run (stitch keying) with viewer frames recorded.
    Returns (lane_polylines, frames, switch_round_index, subtitle)."""
    frames: list = []
    one_cell(rotation_s, "stitch", seed, switch=switch,
             net_fn=SCENARIOS[name], record=frames)
    lanes = [l.pts.tolist() for l in SCENARIOS[name]().lanes.values()]
    sub = (f"{name} | 15 vehicles, {N_WITNESS} witnesses, EID rotation "
           f"{rotation_s:.0f} s, stitch keying, alert D{TARGET} -> "
           f"D{switch[1]} at t={switch[0]:.0f} s, seed {seed}")
    return lanes, frames, int(switch[0]), sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--view", choices=list(SCENARIOS),
                    help="open the interactive pygame replay for a scenario")
    ap.add_argument("--html", choices=list(SCENARIOS) + ["all"],
                    help="write a self-contained HTML replay for a scenario")
    ap.add_argument("--seed", type=int, default=0, help="seed for --view/--html")
    args = ap.parse_args()

    if args.view or args.html:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        if args.html:
            from mesh_topo.consensus_viz import write_html
            for name in (list(SCENARIOS) if args.html == "all" else [args.html]):
                lanes, frames, sw, sub = record_scenario(name, args.seed)
                path = f"out/consensus_demo_{name}_{stamp}.html"
                write_html(path, f"Alert consensus - {name}", sub, lanes,
                           frames, sw, N_DECISIONS)
                print(f"wrote {path}")
        if args.view:
            from mesh_topo.consensus_pygame import Viewer
            lanes, frames, sw, sub = record_scenario(args.view, args.seed)
            print(f"viewer: {sub}")
            Viewer(f"Alert consensus - {args.view}", lanes, frames, sw).run()
        return

    rotations = [(1e9, "off"), (30.0, "30 s"), (10.0, "10 s"),
                 (5.0, "5 s"), (2.0, "2 s")]
    modes = ["eid", "stitch"]

    # ---- E1: rotation sweep x keying mode, with a mid-run alert change ----
    # Steady-state consensus is rotation-proof (double-counting an agreeing
    # neighbour changes nothing); rotation bites when the answer must CHANGE
    # while stale messages still argue for the old one. Witnesses switch to
    # decision 7 at t=60 s; correctness tracks the current truth.
    SWITCH = (60.0, 7)
    curves = {}   # (mode, label) -> mean frac-correct curve
    print(f"E1: rotation sweep with alert change at t={SWITCH[0]:.0f}s "
          f"({args.seeds} seeds/cell; frac of uninformed vehicles at the "
          f"currently-correct decision)")
    print(f"{'mode':>8} {'rotation':>9} {'t>90% (s)':>10} {'re-conv (s)':>12} {'final':>7}")
    for mode in modes:
        for rot, label in rotations:
            runs = [one_cell(rot, mode, s, switch=SWITCH)[0]
                    for s in range(args.seeds)]
            m = min(len(c) for c in runs)
            curve = np.mean([c[:m] for c in runs], axis=0)
            curves[(mode, label)] = curve
            above = np.nonzero(curve >= 0.9)[0]
            t90 = f"{above[0]:.0f}" if len(above) else "never"
            i_sw = int(SWITCH[0])   # 1 Hz rounds
            re_above = np.nonzero(curve[i_sw:] >= 0.9)[0]
            reconv = f"{re_above[0]:.0f}" if len(re_above) else "never"
            print(f"{mode:>8} {label:>9} {t90:>10} {reconv:>12} {curve[-20:].mean():7.2f}")

    # ---- E2: conflicting camps (majority 4 vs minority 2): plain Gaussian
    # consensus averages the camps; Huber-weighted messages should let the
    # majority win (best-of-N semantics). --------------------------------
    print("\nE2: conflicting witness camps 4x d=2 vs 2x d=7 (stitch, rot 10 s);"
          "\n    uninformed-vehicle decision histogram, bins 0..10")
    for robust_c in (None, 2.0):
        finals = []
        for s in range(args.seeds):
            _, final = one_cell(10.0, "stitch", s,
                                camps={TARGET: 4, 7: 2}, robust_c=robust_c)
            finals += list(final.values())
        hist = np.bincount(np.array(finals), minlength=N_DECISIONS + 1)
        lab = "plain " if robust_c is None else f"huber{robust_c}"
        print(f"  {lab}  {list(hist)}")

    # ---- E3: same conflict recast as a BINARY vote on one topic ----------
    # Alert types are categorical, not ordinal: best-of-N should be N binary
    # consensus variables (one per topic), where Gaussian averaging +
    # thresholding IS a weighted majority vote. 4 witnesses say "present",
    # 2 say "absent" (n_decisions=1 -> bins {0,1}).
    print("\nE3: binary topic vote 4x present vs 2x absent (stitch, rot 10 s);"
          "\n    uninformed histogram, bins {absent, present}")
    finals = []
    for s in range(args.seeds):
        _, final = one_cell(10.0, "stitch", s, camps={1: 4, 0: 2},
                            n_decisions=1)
        finals += list(final.values())
    hist = np.bincount(np.array(finals), minlength=2)
    print(f"  majority-of-witnesses wins for {hist[1]}/{hist.sum()} vehicles")

    # ---- E4: scenario generality (stitch, rot 10 s, alert change) --------
    nets = SCENARIOS
    scen_curves = {}
    print("\nE4: scenarios (stitch, rot 10 s, alert change at 60 s)")
    print(f"{'scenario':>14} {'t>90% (s)':>10} {'re-conv (s)':>12} {'final':>7}")
    for name, fn in nets.items():
        runs = [one_cell(10.0, "stitch", s, switch=SWITCH, net_fn=fn)[0]
                for s in range(args.seeds)]
        scen_curves[name] = mean_curve(runs)
        t90, reconv, fin = curve_stats(scen_curves[name], SWITCH[0])
        print(f"{name:>14} {t90:>10} {reconv:>12} {fin:7.2f}")

    # ---- E5: witness count (intersection, stitch, rot 10 s) --------------
    wit_curves = {}
    print("\nE5: witness count")
    print(f"{'witnesses':>10} {'t>90% (s)':>10} {'re-conv (s)':>12} {'final':>7}")
    for w in (1, 2, 3, 5):
        runs = [one_cell(10.0, "stitch", s, camps={TARGET: w}, switch=SWITCH)[0]
                for s in range(args.seeds)]
        wit_curves[w] = mean_curve(runs)
        t90, reconv, fin = curve_stats(wit_curves[w], SWITCH[0])
        print(f"{w:>10} {t90:>10} {reconv:>12} {fin:7.2f}")

    # ---- E6: extra beacon loss on top of the radio model ------------------
    drop_curves = {}
    print("\nE6: extra per-link beacon drop probability")
    print(f"{'drop':>6} {'t>90% (s)':>10} {'re-conv (s)':>12} {'final':>7}")
    for p in (0.0, 0.25, 0.5, 0.75):
        runs = [one_cell(10.0, "stitch", s, switch=SWITCH, drop_p=p)[0]
                for s in range(args.seeds)]
        drop_curves[p] = mean_curve(runs)
        t90, reconv, fin = curve_stats(drop_curves[p], SWITCH[0])
        print(f"{p:>6.2f} {t90:>10} {reconv:>12} {fin:7.2f}")

    # ---- E7: the DEPLOYABLE beacon rate ------------------------------------
    # The airtime table below shows 1 Hz is fantasy on LoRa: ~6 s intervals is
    # what SF7 sustains at ~25% util for 15 vehicles. Re-run the alert-change
    # test at that rate (timeouts scaled to the interval, 10-min run,
    # change at t=300 s).
    print("\nE7: deployable rate: 6 s beacons, lost_after 18 s, 600 s run, "
          "alert change at 300 s (stitch, rot 10 s)")
    runs = [one_cell(10.0, "stitch", s, switch=(300.0, 7), duration_s=600.0,
                     beacon_interval_s=6.0, lost_after_s=18.0)[0]
            for s in range(args.seeds)]
    c = mean_curve(runs)
    t90, reconv, fin = curve_stats(c, 300.0, dt=6.0)
    print(f"  converge {t90} s | re-converge {reconv} s | final {fin:.2f}")

    # ---- airtime: piggyback cost and the channel ceiling ------------------
    # One alert topic = belief (2 x f16) + topic/provenance byte = 5 B. The
    # binding constraint is the BASELINE beacon, not the consensus payload:
    # channel util for 15 vehicles at 1 Hz, and the beacon interval that keeps
    # 15 vehicles under 25% util.
    print("\nAirtime (125 kHz, K=6 neighbours; util = 15 vehicles at 1 Hz)")
    print(f"{'sf':>4} {'topics':>7} {'beacon (ms)':>12} {'delta':>7} "
          f"{'util 15v@1Hz':>13} {'interval @25%':>14}")
    for sf in (9, 7):
        base = lora_airtime_s(beacon_payload_bytes(6), sf=sf)
        for m in (0, 1, 4):
            a = lora_airtime_s(beacon_payload_bytes(6) + 5 * m, sf=sf)
            print(f"{sf:>4} {m:>7} {a*1e3:12.0f} {100*(a/base-1):6.1f}% "
                  f"{15*a:12.0%} {15*a/0.25:12.1f} s")

    # ---- figure -----------------------------------------------------------
    # ordinal sequential ramp (light -> dark with rotation harshness)
    ramp = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    titles = {"eid": "naive: keyed by raw EID",
              "stitch": "stitched: velocity-continuity tracks"}
    for ax, mode in zip(axes, modes):
        ax.axvline(SWITCH[0], color="#9a9a96", lw=1, ls="--")
        for (rot, label), col in zip(rotations, ramp):
            c = curves[(mode, label)]
            ax.plot(np.arange(len(c)), c, color=col, lw=2, label=f"rotate {label}")
        ax.set_title(titles[mode], fontsize=11)
        ax.set_xlabel("time (s)")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("uninformed vehicles at current correct decision")
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("Broadcast-GBP alert consensus vs EID rotation - alert value "
                 f"changes at t={SWITCH[0]:.0f}s ({args.seeds}-seed mean, "
                 f"intersection, 15 vehicles, {N_WITNESS} witnesses)",
                 fontsize=12)
    fig.tight_layout()
    stem = time.strftime("out/consensus_%Y%m%d_%H%M%S")
    fig.savefig(f"{stem}.png", dpi=140)
    print(f"\nwrote {stem}.png")

    # ---- figure 2: scenarios / witness count / beacon loss ----------------
    cat = {"intersection": "#2a78d6", "highway": "#1baf7a", "grid": "#eda100"}
    ord4 = ["#86b6ef", "#5598e7", "#2a78d6", "#184f95"]
    fig2, ax2 = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax in ax2:
        ax.axvline(SWITCH[0], color="#9a9a96", lw=1, ls="--")
        ax.set_xlabel("time (s)")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25, lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for name, c in scen_curves.items():
        ax2[0].plot(np.arange(len(c)), c, color=cat[name], lw=2, label=name)
    ax2[0].set_title("scenario (3 witnesses)", fontsize=11)
    ax2[0].legend(frameon=False, fontsize=9, loc="lower right")
    for (w, c), col in zip(wit_curves.items(), ord4):
        ax2[1].plot(np.arange(len(c)), c, color=col, lw=2,
                    label=f"{w} witness{'es' if w > 1 else ''}")
    ax2[1].set_title("witness count (intersection)", fontsize=11)
    ax2[1].legend(frameon=False, fontsize=9, loc="lower right")
    for (p, c), col in zip(drop_curves.items(), ord4):
        ax2[2].plot(np.arange(len(c)), c, color=col, lw=2,
                    label=f"drop {p:.0%}")
    ax2[2].set_title("extra beacon loss (intersection)", fontsize=11)
    ax2[2].legend(frameon=False, fontsize=9, loc="lower right")
    ax2[0].set_ylabel("uninformed vehicles at current correct decision")
    fig2.suptitle("Alert consensus generality - stitch keying, EID rotation "
                  f"10 s, alert change at t={SWITCH[0]:.0f}s "
                  f"({args.seeds}-seed mean)", fontsize=12)
    fig2.tight_layout()
    fig2.savefig(f"{stem}_generality.png", dpi=140)
    print(f"wrote {stem}_generality.png")


if __name__ == "__main__":
    main()
