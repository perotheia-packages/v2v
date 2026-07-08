# v2v — a Theia package

A composable Theia PACKAGE (nodes + protocol + impl) a workspace consumes.

## Dev/test loop (runs unmodified after `theia init --kind package`)

This repo holds TWO .art packages, modelling the ROS import/link relationship:

- `system/v2v/package.art` (`package system.v2v`) — the package: messages +
  interfaces + node(s), built ONCE into a linkable lib under `src/`.
- `system/v2v_tester/component.art` (`package system.v2v_tester`) — a dev/test
  app that IMPORTS `system.v2v` and prototypes its node, exactly as an external
  workspace would. It LINKS the prebuilt `//src/lib:v2v_lib` (the imported node
  is NOT regenerated) — this in-repo tester proves the cross-package link.

```sh
source local_setup.sh
# 1. the PACKAGE (node/lib) — system/v2v source → src/{lib,impl}:
artheia gen-app --kind package system/v2v/package.art --out src --proto-out proto --ns ara::v2v
# 2. the TESTER app — imports system.v2v, links //src/lib:v2v_lib (apps/ gitignored):
artheia gen-app --kind fc      system/v2v_tester/component.art --out apps --proto-out proto
# 3. manifest + install + run:
artheia gen-manifest system/v2v_tester/component.art manifest/apps/manifest.py
theia manifest rig && theia install rig && theia start
# 4. probe test the node in isolation:
robot test/v2v.robot
```

## Consuming this package from another workspace

Clone this repo next to your workspace and depend on its bazel module; the
package resolves as `//packages/v2v/src/lib:v2v_lib`. In your app's
`.art`:  `import system.v2v.*`  then prototype `V2vCtrl` in a composition —
gen-app links the prebuilt lib, it is never regenerated in your tree.
