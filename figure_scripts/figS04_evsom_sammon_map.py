"""
Supplementary Figure S4 — Sammon Map of Evolution SOM

Single-panel figure showing the Sammon projection of the 2×2 evSOM.
Nodes are colored by the U-matrix (mean Euclidean weight-space distance to
the 4 grid neighbors) and sized by
hit frequency (number of FFEs assigned). Topology-preserving neighbor edges
are drawn as faint gray lines.

Usage:
    python -m figure_scripts.figS04_evsom_sammon_map
"""

import os

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

from som_analysis.config import EVSOM_HOURS, FIGS_DIR, FIGURES_DIR, setup_plotting
from som_analysis.helpers import node_label, sammon_map, u_matrix

# ── Paths ─────────────────────────────────────────────────────────────────────
OUT_DIR = os.path.join(FIGURES_DIR, "figS04")
os.makedirs(OUT_DIR, exist_ok=True)

CACHE_PATH = os.path.join(
    FIGS_DIR,
    f"Z500-and-thetae-evSOM-{EVSOM_HOURS}h",
    ".cache",
    "som_results.npz",
)

# ── Figure parameters ──────────────────────────────────────────────────────────
XDIM, YDIM = 2, 2
FIG_WIDTH = 3.5
FIG_HEIGHT = 3.6  # room for the hit-frequency legend below the map
DPI_RASTER = 300

# Marker size range (points²)
S_MIN, S_MAX = 80, 320


def main():
    setup_plotting()

    # ── Load cache ────────────────────────────────────────────────────────────
    print(f"Loading cache from {CACHE_PATH} ...")
    cached = np.load(CACHE_PATH)
    weights = cached["weights"]  # (n_nodes, n_features), node = i*YDIM+j
    hit_map = cached["hit_map"]  # (ydim, xdim)
    # True Sammon projection (the cached "coords" are metric MDS; used as the
    # initial guess) and a 4-neighbour mean-distance U-matrix.
    coords, stress = sammon_map(weights, init=cached["coords"])
    print(f"Sammon stress: {stress:.4f}")
    U = u_matrix(weights, XDIM, YDIM)

    # Flatten in same order as node = i*YDIM+j
    U_flat = U.reshape(-1)
    hits_flat = hit_map.T.reshape(-1)
    hits_norm = hits_flat / hits_flat.max()
    sizes = S_MIN + (S_MAX - S_MIN) * hits_norm

    # ── Build figure ──────────────────────────────────────────────────────────
    fig, ax = plt.subplots(
        figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=DPI_RASTER, constrained_layout=True
    )

    # Neighbor edges
    for i in range(XDIM):
        for j in range(YDIM):
            node = i * YDIM + j
            for di, dj in [(0, 1), (1, 0)]:
                ni, nj = i + di, j + dj
                if ni < XDIM and nj < YDIM:
                    nbr = ni * YDIM + nj
                    ax.plot(
                        [coords[node, 0], coords[nbr, 0]],
                        [coords[node, 1], coords[nbr, 1]],
                        color="0.70",
                        lw=0.8,
                        zorder=1,
                    )

    # Scatter
    sc = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=U_flat,
        s=sizes,
        cmap="RdYlBu_r",
        edgecolors="k",
        linewidths=0.4,
        zorder=3,
    )

    # Node labels
    for idx, (x, y) in enumerate(coords):
        ix, iy = divmod(idx, YDIM)
        ax.text(
            x,
            y,
            node_label(ix, iy),
            fontsize=7.5,
            ha="center",
            va="center",
            zorder=5,
            path_effects=[
                pe.withStroke(linewidth=2.0, foreground="white"),
            ],
        )

    ax.axis("off")

    # Colorbar
    cbar = fig.colorbar(sc, ax=ax, shrink=0.75, pad=0.02, aspect=22)
    cbar.set_label("U-matrix (mean distance to grid neighbors)", fontsize=7.5)
    cbar.ax.tick_params(labelsize=6.5)

    # Size legend — round hit counts spanning observed range (14–42 FFEs)
    hit_vals = [15, 25, 40]
    legend_handles = []
    for hv in hit_vals:
        s = S_MIN + (S_MAX - S_MIN) * (hv / hits_flat.max())
        h = ax.scatter(
            [],
            [],
            s=s,
            c="0.55",
            edgecolors="k",
            linewidths=0.4,
            label=f"{hv:d} episodes",
        )
        legend_handles.append(h)
    # Below the map, outside the axes, so it never covers a node.
    fig.legend(
        handles=legend_handles,
        title="Hit frequency",
        title_fontsize=6,
        fontsize=5.5,
        loc="outside lower center",
        ncol=len(hit_vals),
        frameon=False,
        handletextpad=1.2,
        columnspacing=1.8,
        borderpad=0.6,
    )

    # ── Save ─────────────────────────────────────────────────────────────────
    base = os.path.join(OUT_DIR, "figS04_evsom_sammon_map")
    fig.savefig(f"{base}.pdf")
    fig.savefig(f"{base}.png", dpi=DPI_RASTER)
    fig.savefig(f"{base}.tiff", dpi=DPI_RASTER)
    print(f"Saved to {OUT_DIR}/")
    plt.close()


if __name__ == "__main__":
    main()
