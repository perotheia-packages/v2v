"""Robot library: drive the v2v package's OsiV2v node via artheia.probe.

The probe binds a CLIENT identity and speaks OsiV2v's V2vCtlIf over real TIPC —
the "node impersonated by a probe" port connector, so the estimator + consensus
are exercised in ISOLATION with no mesh transport (packages.meshtastic) in the
executable. The probe injects witness beacons the radio would otherwise deliver
(InjectBeacon) and reads back the FC's converged decision (GetAlertDecision).

Skips cleanly when OsiV2v isn't bound (hermetic lane / no `theia start`).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from robot.api import logger
from robot.api.deco import keyword, library

# test/v2v_lib.py → package repo root.
_WS = Path(__file__).resolve().parents[1]
# OsiV2v's TIPC service type (packages.v2v OsiV2v = 0x800100A0).
_NODE_TIPC_DEC = 0x800100A0
# The alert topic the probe drives consensus on.
_TOPIC = 0


@library(scope="SUITE")
class V2vProbeLib:
    ROBOT_LIBRARY_SCOPE = "SUITE"

    @keyword("Require OsiV2v Listening")
    def require_listening(self) -> None:
        import subprocess
        try:
            out = subprocess.run(["tipc", "nametable", "show"],
                                 capture_output=True, text=True, timeout=10).stdout
        except (FileNotFoundError, subprocess.SubprocessError):
            logger.info("`tipc` unavailable — deferring to the probe's own gate.")
            return
        if str(_NODE_TIPC_DEC) not in out:
            from robot.api import SkipExecution
            raise SkipExecution(
                "OsiV2v not bound (TIPC %s absent) — `theia start` first."
                % hex(_NODE_TIPC_DEC))

    @keyword("Run V2v Consensus Probe")
    def run_consensus_probe(self) -> None:
        """Inject WITNESS beacons from distinct neighbours over several rounds,
        then assert OsiV2v's binary-consensus decision converges to TRUE."""
        # allow artheia (sibling of the package repo root) onto the path.
        sys.path.insert(0, str(_WS.parent))
        sys.path.insert(0, str(_WS.parent / "artheia"))
        from artheia.gen_server.probe import ArtheiaContext

        # Parse the PACKAGE .art (where OsiV2v is a real NodeDecl carrying the
        # tipc address + V2vCtlIf ports) — NOT the app composition.art, which
        # only prototypes OsiV2v (imported) and has no NodeDecl for the probe's
        # RemoteRef namespace to bind.
        art = _WS / "packages" / "v2v" / "package.art"
        proto = _WS / "proto"
        ctx = ArtheiaContext(str(art), proto_root=str(proto))
        # CRITICAL: bind the probe's OWN source at a UNIQUE instance, NOT OsiV2v's
        # declared instance (0). `ctx.probe("OsiV2v")` with no instance override
        # IMPERSONATES the node — it binds 0x800100A0:0, the SAME address the live
        # OsiV2v mux listens on. TIPC name binds are anycast, so the probe's own
        # connect then load-balances onto its OWN listen socket instead of the
        # node's mux → the call frame never reaches OsiV2v and times out. A
        # pid-derived source instance (the same trick tdb_client uses for TdbSup)
        # gives the probe a distinct address; replies still route by TYPE. Only
        # impersonate the node's exact address when the node is NOT running.
        import os
        probe_inst = (os.getpid() & 0x7FFF) | 0x8000
        try:
            probe = ctx.probe("OsiV2v", instance=probe_inst).start()
        except Exception as e:  # noqa: BLE001
            from robot.api import SkipExecution
            raise SkipExecution("OsiV2v not reachable — `theia start` first (%s)" % e)

        try:
            # Three neighbours, each broadcasting a WITNESS (present) belief on the
            # topic across 6 rounds. Each InjectBeacon lands in the FC's solve
            # window; pace by the beacon interval so consensus steps between them.
            for round_i in range(6):
                for nb in range(3):
                    beacon = {
                        "t": float(round_i),
                        "eid": "probe_nb%d" % nb,
                        "seq": round_i,
                        "heading_deg": 0.0,
                        "speed_mps": 20.0,
                        "neighbors": [],
                        "alerts": [{"topic": _TOPIC, "mu": 1.0, "lam": 400.0,
                                    "witness": True}],
                    }
                    rep = probe.call("OsiV2v", "InjectBeacon", beacon=beacon)
                    accepted = getattr(rep, "accepted",
                                       rep.get("accepted") if isinstance(rep, dict) else True)
                    if not accepted:
                        raise AssertionError("InjectBeacon rejected at round %d nb %d"
                                             % (round_i, nb))
                time.sleep(6.0)   # >= one beacon interval → the FC steps consensus

            dec_rep = probe.call("OsiV2v", "GetAlertDecision", topic=_TOPIC)
            mu = getattr(dec_rep, "mu",
                         dec_rep.get("mu") if isinstance(dec_rep, dict) else 0.5)
            decision = getattr(dec_rep, "decision",
                               dec_rep.get("decision") if isinstance(dec_rep, dict) else False)
            logger.info("OsiV2v GetAlertDecision → mu=%.3f decision=%s" % (mu, decision))
            if not decision:
                raise AssertionError(
                    "consensus did not converge to a positive decision "
                    "(mu=%.3f) after 6 rounds of witness beacons" % mu)
        finally:
            probe.stop()
