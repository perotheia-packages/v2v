"""Evaluation: Umeyama alignment, RMSE, neighbour-ranking, connectivity.

The estimate lives in a gauge-free local frame, so every metric is computed
AFTER aligning the estimate to ground truth (rigid by default; scaled variant
reported too). track_true_map / largest_component use the simulator's true_id
on beacons -- for evaluation ONLY; the estimator itself never reads it.
"""
from __future__ import annotations

from collections import Counter

import numpy as np


# ----------------------------------------------------------------------- #
# Alignment
# ----------------------------------------------------------------------- #
def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = False):
    """Best similarity/rigid transform mapping src -> dst (least squares).

    Returns (s, R, t) with dst ~= s * (R @ src.T).T + t.
    """
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    sc = src - mu_s
    dc = dst - mu_d
    C = (dc.T @ sc) / len(src)
    U, D, Vt = np.linalg.svd(C)
    S = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1.0
    R = U @ S @ Vt
    if with_scale:
        var_s = (sc ** 2).sum() / len(src)
        s = float((D * np.diag(S)).sum() / max(var_s, 1e-12))
    else:
        s = 1.0
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def _aligned_rmse(est_by_key, gt_by_key, with_scale: bool):
    common = [k for k in est_by_key if k in gt_by_key]
    if len(common) < 2:
        return float("nan"), float("nan"), common
    E = np.array([est_by_key[k] for k in common])
    G = np.array([gt_by_key[k] for k in common])
    s, R, t = umeyama(E, G, with_scale=with_scale)
    Ea = (s * (R @ E.T).T) + t
    rmse = float(np.sqrt(np.mean(np.sum((Ea - G) ** 2, axis=1))))
    return rmse, float(s), common


def _aligned_rmse_reflect(est_by_key, gt_by_key):
    """RMSE under the best similarity transform that MAY include a reflection.

    Umeyama forbids reflections (it pins det(R)=+1), so a mirror-image estimate
    aligns poorly. Comparing this against the rigid RMSE isolates how much of the
    error is a chirality/reflection flip rather than genuine shape error: a large
    rigid->reflect drop means the estimate is (partly) mirrored.
    """
    common = [k for k in est_by_key if k in gt_by_key]
    if len(common) < 2:
        return float("nan"), common
    E = np.array([est_by_key[k] for k in common], dtype=float)
    G = np.array([gt_by_key[k] for k in common], dtype=float)
    mu_s, mu_d = E.mean(0), G.mean(0)
    sc, dc = E - mu_s, G - mu_d
    C = (dc.T @ sc) / len(E)
    U, _D, Vt = np.linalg.svd(C)
    R = U @ Vt                      # orthogonal, reflection allowed (no det fix)
    Ea = (R @ E.T).T + (mu_d - (R @ mu_s))
    rmse = float(np.sqrt(np.mean(np.sum((Ea - G) ** 2, axis=1))))
    return rmse, common


# ----------------------------------------------------------------------- #
# Topology metrics
# ----------------------------------------------------------------------- #
def neighbor_overlap(est_by_key, gt_by_key, k: int = 3) -> float:
    """Mean Jaccard overlap of each node's k nearest neighbours (est vs gt)."""
    common = [n for n in est_by_key if n in gt_by_key]
    if len(common) <= k:
        return float("nan")
    E = {n: np.asarray(est_by_key[n]) for n in common}
    G = {n: np.asarray(gt_by_key[n]) for n in common}

    def knn(P, node):
        ds = sorted(((np.linalg.norm(P[node] - P[o]), o)
                     for o in common if o != node))
        return {o for _, o in ds[:k]}

    accs = []
    for n in common:
        ne, ng = knn(E, n), knn(G, n)
        accs.append(len(ne & ng) / len(ne | ng) if (ne | ng) else 1.0)
    return float(np.mean(accs))


def eval_topology(est_by_key, gt_by_key, k: int = 3) -> dict:
    rmse_rigid, _, common = _aligned_rmse(est_by_key, gt_by_key, with_scale=False)
    rmse_scaled, scale, _ = _aligned_rmse(est_by_key, gt_by_key, with_scale=True)
    rmse_reflect, _ = _aligned_rmse_reflect(est_by_key, gt_by_key)
    return {
        "n": len(common),
        "rmse_rigid": rmse_rigid,
        "rmse_scaled": rmse_scaled,
        # best fit allowing a mirror flip; a large rigid->reflect drop means the
        # estimate is mirrored (chirality / reflection ambiguity), not just noisy.
        "rmse_reflect": rmse_reflect,
        # similarity scale mapping estimate->GT: s>1 means the estimate is
        # squashed (smaller than ground truth) and the fit blows it back up.
        "scale": scale,
        "neighbor_overlap": neighbor_overlap(est_by_key, gt_by_key, k=k),
    }


# ----------------------------------------------------------------------- #
# Track <-> true-id bookkeeping (evaluation only)
# ----------------------------------------------------------------------- #
def track_true_map(frames, assoc) -> dict:
    """Majority-vote true id for each track over the window (eval only)."""
    votes: dict[int, Counter] = {}
    for fr, m in zip(frames, assoc):
        for b in fr:
            tr = m.get(b.eid)
            if tr is None:
                continue
            votes.setdefault(tr, Counter())[b.true_id] += 1
    return {tr: c.most_common(1)[0][0] for tr, c in votes.items()}


def largest_component(frames, assoc, min_obs: int = 3):
    """Largest connected component of the observation graph (over tracks).

    An edge (ti,tj) is kept if it was observed at least `min_obs` times in the
    window. Returns (component_set_of_tracks, adjacency dict over tracks).
    """
    edge_count: Counter = Counter()
    nodes = set()
    for fr, m in zip(frames, assoc):
        for b in fr:
            ti = m.get(b.eid)
            if ti is None:
                continue
            nodes.add(ti)
            for ob in b.neighbors:
                tj = m.get(ob.neighbor_eid)
                if tj is None or tj == ti:
                    continue
                edge_count[(min(ti, tj), max(ti, tj))] += 1

    adj: dict[int, set] = {n: set() for n in nodes}
    for (a, b), c in edge_count.items():
        if c >= min_obs:
            adj[a].add(b)
            adj[b].add(a)

    # connected components by BFS
    seen, best = set(), set()
    for start in nodes:
        if start in seen:
            continue
        stack, comp = [start], set()
        while stack:
            u = stack.pop()
            if u in comp:
                continue
            comp.add(u)
            seen.add(u)
            stack.extend(adj[u] - comp)
        if len(comp) > len(best):
            best = comp
    sub_adj = {u: (adj[u] & best) for u in best}
    return best, sub_adj
