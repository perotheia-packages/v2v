# v2v — a Theia package

A composable Theia PACKAGE (nodes + protocol + impl) a workspace consumes.

## Dev/test loop (runs unmodified after `theia init --kind package`)

```sh
source local_setup.sh
# 1. impl lib from the schema:
artheia gen-app --kind package packages/v2v/package.art --out packages/v2v --proto-out proto --ns ara::v2v
# 2. runnable app from the composition (apps/ is gitignored):
artheia gen-app --kind fc      system/apps/component.art --out apps --proto-out proto
# 3. manifest + install + run:
artheia gen-manifest system/apps/component.art manifest/apps/manifest.py
theia manifest rig && theia install rig && theia start
# 4. probe test the node in isolation:
robot test/v2v.robot
```

## Consuming this package from a workspace

```sh
cd ~/my_ws
ln -s ~/repo/theia_pkgs/v2v packages/v2v
ln -s ../../packages/v2v system/packages/v2v
# then in your app component.art:  import packages.v2v.*  +  prototype V2vNode ...
```
