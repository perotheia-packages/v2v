*** Settings ***
Documentation     v2v package probe — drives the live OsiV2v node in isolation.
...
...               Runs the Python probe (test/v2v_lib.py) which binds a client
...               identity via artheia.probe and speaks OsiV2v's V2vCtlIf over
...               TIPC (the "node impersonated by a probe" port connector). The
...               probe injects the witness beacons the mesh transport would
...               deliver (InjectBeacon) and asserts the FC's binary consensus
...               converges to a positive alert decision (GetAlertDecision) — the
...               estimator + consensus exercised with NO mesh transport
...               (packages.meshtastic) in the executable.
...
...               Needs the node up (`theia start`); SKIPS cleanly otherwise.
Library           ${CURDIR}/v2v_lib.py

Force Tags        package-v2v    live    probe


*** Test Cases ***
OsiV2v Consensus Converges On Witness Beacons
    [Documentation]    Inject witness beacons from 3 neighbours over 6 rounds;
    ...                assert GetAlertDecision converges to decision=true.
    Require OsiV2v Listening
    Run V2v Consensus Probe
