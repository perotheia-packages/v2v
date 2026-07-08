"""Visualization of reconstructed topology vs ground truth.

Everything is plotted AFTER Umeyama alignment, since the estimate lives in a
gauge-free local frame. Error vectors and the observation graph are overlaid so
the rigid core vs floppy periphery is visible at a glance.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .estimator.metrics import umeyama, eval_topology


def _align(est_by_true, gt_by_true, with_scale=False):
    common = [k for k in est_by_true if k in gt_by_true]
    E = np.array([est_by_true[k] for k in common])
    G = np.array([gt_by_true[k] for k in common])
    s, R, t = umeyama(E, G, with_scale=with_scale)
    Ea = (s * (R @ E.T).T) + t
    return common, {k: Ea[i] for i, k in enumerate(common)}, G


def plot_topology(est_by_true, gt_by_true, adj_true=None, title="", path=None,
                  true_to_track=None):
    common, Ea, G = _align(est_by_true, gt_by_true)
    m = eval_topology(est_by_true, gt_by_true)
    fig, ax = plt.subplots(figsize=(7.5, 7.0))

    # observation edges (in ground-truth frame) show the graph the estimator saw
    if adj_true:
        for a, bs in adj_true.items():
            if a not in gt_by_true:
                continue
            for b in bs:
                if b in gt_by_true and a < b:
                    pa, pb = gt_by_true[a], gt_by_true[b]
                    ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color="0.85",
                            lw=0.8, zorder=1)

    gx = np.array([gt_by_true[k] for k in common])
    ex = np.array([Ea[k] for k in common])
    # error vectors
    for k in common:
        ax.plot([gt_by_true[k][0], Ea[k][0]], [gt_by_true[k][1], Ea[k][1]],
                color="tab:red", lw=1.0, alpha=0.6, zorder=2)
    ax.scatter(gx[:, 0], gx[:, 1], s=70, c="tab:blue", edgecolor="k",
               label="ground truth", zorder=3)
    ax.scatter(ex[:, 0], ex[:, 1], s=45, c="tab:orange", marker="^",
               edgecolor="k", label="estimate (aligned)", zorder=4)

    ax.set_aspect("equal", "datalim")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title(f"{title}\nN={m['n']}  rigid RMSE={m['rmse_rigid']:.1f} m  "
                 f"nbr-overlap@3={m['neighbor_overlap']:.2f}", fontsize=11)
    ax.set_xlabel("local x (m)"); ax.set_ylabel("local y (m)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
        plt.close(fig)
    return m


def plot_scenarios(panels, path):
    """panels: list of (title, est_by_true, gt_by_true, adj_true). Grid of plots."""
    n = len(panels)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 5.0 * rows),
                             squeeze=False)
    for idx, (title, est, gt, adj) in enumerate(panels):
        ax = axes[idx // cols][idx % cols]
        common, Ea, G = _align(est, gt)
        m = eval_topology(est, gt)
        if adj:
            for a, bs in adj.items():
                if a not in gt:
                    continue
                for b in bs:
                    if b in gt and a < b:
                        pa, pb = gt[a], gt[b]
                        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color="0.85",
                                lw=0.7, zorder=1)
        gx = np.array([gt[k] for k in common]); ex = np.array([Ea[k] for k in common])
        for k in common:
            ax.plot([gt[k][0], Ea[k][0]], [gt[k][1], Ea[k][1]], color="tab:red",
                    lw=0.9, alpha=0.55, zorder=2)
        ax.scatter(gx[:, 0], gx[:, 1], s=45, c="tab:blue", edgecolor="k", zorder=3)
        ax.scatter(ex[:, 0], ex[:, 1], s=30, c="tab:orange", marker="^",
                   edgecolor="k", zorder=4)
        ax.set_aspect("equal", "datalim"); ax.grid(alpha=0.2)
        ax.set_title(f"{title}\nRMSE={m['rmse_rigid']:.0f} m  "
                     f"nbr@3={m['neighbor_overlap']:.2f}", fontsize=10)
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.suptitle("Reconstructed traffic topology (orange ▲) vs ground truth "
                 "(blue ●), Umeyama-aligned; grey = observation graph",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=130)
    plt.close(fig)
