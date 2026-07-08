"""v2v BOOTSTRAP rig — one machine: the ARA services + this workspace's apps.

The smoke-test target for a fresh WITH-SERVICES workspace, addressed as
`bootstrap` (manifest/bootstrap/rig.py): `theia manifest bootstrap && theia
install && theia start` verifies the toolchain before real deploy targets exist.

A :class:`DeploymentLayer` (orthogonal-ARA engine) built by combining the
framework's services manifest (the full FC set: com/log/per/sm/ucm/shwa…) with
this workspace's generated apps manifest, then a deploy delta binding everything
to one machine ("central"). `theia install` builds the FC binaries + the
supervisor; `theia start` runs the whole service tree with your apps under it.

As you add compositions to system/apps/component.art and regenerate
(`artheia gen-manifest system/apps/component.art manifest/apps/manifest.py`),
the app processes + applications flow in automatically.

See $THEIA_ROOT/docs/skills/theia/references/deployment.md.
"""
from __future__ import annotations

import importlib.util as _ilu
import os as _os
import sys as _sys

from artheia.manifest.algebra import Append, Explicit
from artheia.manifest.deployment import (
    ApplicationLayer,
    ApplicationSetLayer,
    DeploymentLayer,
    ExecutionLayer,
    MachineLayer,
    MachineSetLayer,
    ProcessLayer,
    _members as _set_members,
)


def _load_services_manifest(mod):
    """Load the framework's services manifest module (``manifest.py`` /
    ``executor.py``) by PATH from $THEIA_ROOT/manifest/services/ — NOT via a
    generic top-level ``manifest`` package on PYTHONPATH. The framework ships
    this tree at /opt/theia/manifest (or the source checkout's manifest/), so
    nothing pollutes the user's global import namespace. Returns the module, or
    None if the framework has no services manifest (a bare, no-services rig)."""
    root = _os.environ.get("THEIA_ROOT")
    if not root:
        return None
    path = _os.path.join(root, "manifest", "services", mod + ".py")
    if not _os.path.isfile(path):
        return None
    name = "_theia_services_" + mod
    spec = _ilu.spec_from_file_location(name, path)
    m = _ilu.module_from_spec(spec)
    _sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


_svc_manifest = _load_services_manifest("manifest")
_svc_executor = _load_services_manifest("executor")

# The framework's ARA services manifest (a base DeploymentLayer, machines open).
_SERVICES = _svc_manifest.DEPLOYMENT if _svc_manifest else DeploymentLayer()

# This workspace's generated apps manifest (empty until you add apps). Guarded:
# a fresh workspace has no manifest/apps/manifest.py yet → services-only.
# manifest.apps is the WORKSPACE's own package (this dir is on sys.path when the
# rig runs), so a plain import is correct — no global-namespace concern.
try:
    from manifest.apps.manifest import DEPLOYMENT as _APPS
except Exception:               # not generated yet → services-only
    _APPS = DeploymentLayer()

# The assembled base: services ⊕ apps (machines still open).
_BASE = _SERVICES.combine(_APPS)
_PROCESS_NAMES = sorted(p.name for p in _set_members(_BASE.execution.processes))

# The deploy delta: one machine "central"; every process bound to it; two AAs
# (the platform services + this workspace's apps) hosted on it.
RIG = _BASE.combine(DeploymentLayer(
    machines=MachineSetLayer(machines={
        MachineLayer(name="central", arch=Explicit("x86_64"),
                     cores={0, 1, 2, 3}, machine_states={"Startup", "Running"}),
    }),
    execution=ExecutionLayer(processes={
        Append(ProcessLayer(name=n, machine=Explicit("central")))
        for n in _PROCESS_NAMES
    }),
    applications=ApplicationSetLayer(applications={
        Append(ApplicationLayer(name="services", host_machine=Explicit("central"))),
        Append(ApplicationLayer(name="apps", host_machine=Explicit("central"))),
    }),
))

# Merged supervisor sidecar (services + apps executor trees under one root).
# Read by serialize-manifest off this module if present.
try:
    from artheia.manifest.supervisor import RestartStrategy, SupervisorNode
    _SVC_SUP = _svc_executor.SUPERVISORS if _svc_executor else []
    try:
        from manifest.apps.executor import SUPERVISORS as _APP_SUP
    except Exception:
        _APP_SUP = []
    _SUBTREES = [n for n in (_SVC_SUP + _APP_SUP) if n.name != "root"]
    SUPERVISORS = [
        SupervisorNode(name="root", strategy=RestartStrategy.ONE_FOR_ALL,
                       children=[n.name for n in _SUBTREES]),
        *_SUBTREES,
    ]
except Exception:
    SUPERVISORS = []

# Merged per-process node/module metadata (services ⊕ apps) for the
# executor.json worker leaves.
try:
    _SVC_NODES = _svc_manifest.PROCESS_NODES if _svc_manifest else {}
    try:
        from manifest.apps.manifest import PROCESS_NODES as _APP_NODES
    except Exception:
        _APP_NODES = {}
    PROCESS_NODES = {**_SVC_NODES, **_APP_NODES}
except Exception:
    PROCESS_NODES = {}

# Static params defaults (services ⊕ apps) for config/<fc>.json.
try:
    _SVC_PARAMS = _svc_manifest.PROCESS_PARAMS if _svc_manifest else {}
    try:
        from manifest.apps.manifest import PROCESS_PARAMS as _APP_PARAMS
    except Exception:
        _APP_PARAMS = {}
    PROCESS_PARAMS = {**_SVC_PARAMS, **_APP_PARAMS}
except Exception:
    PROCESS_PARAMS = {}

# Etcd config-defaults (services ⊕ apps) for first-boot seed.
try:
    _SVC_CD = _svc_manifest.PROCESS_CONFIG_DEFAULTS if _svc_manifest else {}
    try:
        from manifest.apps.manifest import PROCESS_CONFIG_DEFAULTS as _APP_CD
    except Exception:
        _APP_CD = {}
    PROCESS_CONFIG_DEFAULTS = {**_SVC_CD, **_APP_CD}
except Exception:
    PROCESS_CONFIG_DEFAULTS = {}
