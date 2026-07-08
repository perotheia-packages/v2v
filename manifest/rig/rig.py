"""v2v BOOTSTRAP rig — one machine ("central") running this workspace's apps.

The smoke-test target for a FRESH workspace: it lets `theia manifest bootstrap
&& theia install && theia start` run before you have any real deploy targets,
so you can verify the toolchain end to end on a clean scaffold. Addressed as
`bootstrap` because it lives at manifest/bootstrap/rig.py (manifest.<target>.rig);
the real per-target rigs (manifest/single/rig.py, …) come later and sit beside
it, never replacing it.

A :class:`DeploymentLayer` on the orthogonal-ARA engine
(:mod:`artheia.manifest.deployment`). It combines the workspace's generated
apps manifest (the BASE — open machines) with a deploy delta: one machine and
every process bound to it. `theia manifest bootstrap` reads the RIG export.

The apps manifest is gen-manifest output. Until you run it the import fails, so
it is guarded — a fresh workspace resolves to an EMPTY deployment (one machine,
no processes), which is enough to verify the toolchain. As you add compositions
to system/apps/component.art and regenerate (`artheia gen-manifest
system/apps/component.art manifest/apps/manifest.py`), the processes +
applications flow in automatically.

See $THEIA_ROOT/docs/skills/theia/references/deployment.md.
"""
from __future__ import annotations

from artheia.manifest.algebra import Append, Explicit
from artheia.manifest.deployment import (
    ApplicationLayer,
    ApplicationSetLayer,
    DeploymentLayer,
    ExecutionLayer,
    MachineLayer,
    MachineSetLayer,
    ProcessLayer,
)

# The generated apps manifest (a base DeploymentLayer with machines left open).
# Not present until the first `gen-manifest` — guard the import so a fresh
# workspace still imports + serializes (an empty deployment).
try:
    from manifest.apps.manifest import DEPLOYMENT as _APPS
except Exception:               # not generated yet → empty workspace
    _APPS = DeploymentLayer()

# Every process the apps base declares (bind each to the one machine below).
from artheia.manifest.deployment import _members as _set_members
_PROCESS_NAMES = sorted(p.name for p in _set_members(_APPS.execution.processes))

# The deploy delta: one machine "central"; every app process bound to it; one
# AA ("apps") grouping them on that host. Combined onto the apps base.
RIG = _APPS.combine(DeploymentLayer(
    machines=MachineSetLayer(machines={
        MachineLayer(name="central", arch=Explicit("x86_64"),
                     cores={0, 1, 2, 3}, machine_states={"Startup", "Running"}),
    }),
    execution=ExecutionLayer(processes={
        Append(ProcessLayer(name=n, machine=Explicit("central")))
        for n in _PROCESS_NAMES
    }),
    applications=ApplicationSetLayer(applications={
        Append(ApplicationLayer(name="apps", host_machine=Explicit("central"))),
    }),
))

# Optional supervisor sidecar (gen-manifest writes manifest/apps/executor.py).
# serialize-manifest reads SUPERVISORS off this module if present.
try:
    from manifest.apps.executor import SUPERVISORS
except Exception:
    SUPERVISORS = []

# Per-process node/module metadata for the executor.json worker leaves.
# gen-manifest emits PROCESS_NODES onto manifest.apps.manifest.
try:
    from manifest.apps.manifest import PROCESS_NODES
except Exception:
    PROCESS_NODES = {}

# Static params defaults (params{} declared in .art) for config/<fc>.json.
try:
    from manifest.apps.manifest import PROCESS_PARAMS
except Exception:
    PROCESS_PARAMS = {}

# Etcd config-defaults (config{} declared values + digest) for first-boot seed.
try:
    from manifest.apps.manifest import PROCESS_CONFIG_DEFAULTS
except Exception:
    PROCESS_CONFIG_DEFAULTS = {}
