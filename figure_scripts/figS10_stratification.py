"""
Fig. S10: Moisture and upstream troughing by flash-flood extent and intensity
(R1 Major 3).

Episodes with Stage IV coverage (2002-2025) are split at the median of
  * extent:    regional area with Stage IV rate >= 25 mm/h within +/-6 h of onset
               (localized vs widespread), and
  * intensity: Stage IV peak hourly rate over NYC within +/-6 h (modest vs heavy).
Panels: (a) NYC theta_e,850 anomaly at onset, (b) upstream Z500 anomaly at onset,
(c) share of episodes by sign combination, (d) evSOM node mix.

Reads results/d2/d2_events.csv written by som_analysis.stratification (run it
first) under NYCFF_OUTPUT_ROOT, and writes figures/figS10/figS10_stratification.*.

Usage (from the project root):
    NYCFF_OUTPUT_ROOT=/mnt/drive2/SOM_runs/final NYCFF_INTERMEDIATE=v2 \
    NYCFF_EVSOM_HOURS=48 python -m figure_scripts.figS10_stratification
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from som_analysis.config import FIGURES_DIR, RESULTS_DIR  # noqa: E402
from som_analysis.stratification import (  # noqa: E402
    PRIMARY_AREA,
    build_splits,
    mwu,
    node_mix_test,
)

OUT_DIR = os.path.join(FIGURES_DIR, "figS10")
DPI_RASTER = 300

# Same node colors as Fig. S9.
NODE_COLORS = {"A1": "tab:blue", "A2": "tab:green", "B1": "tab:orange", "B2": "tab:red"}
# Sign combinations: moist (blue shades) vs dry (warm/gray).
COMBO = [
    ("moist_trough", "Moist + trough", "#1f5fa8"),
    ("moist_only", "Moist, no trough", "#9cc3ea"),
    ("dry_trough", "Dry + trough", "#e8955f"),
    ("dry_only", "Neither", "#bdbdbd"),
]
SPLITS = [
    (f"area{PRIMARY_AREA}_median", "Rain area", ("Localized", "Widespread")),
    ("s4_rate_median", "NYC peak rate", ("Modest", "Heavy")),
]
XPOS = [0.0, 1.0, 2.6, 3.6]


def groups(df):
    """[(x, label, mask)] for the four groups and the split masks."""
    sp = build_splits(df)
    out = []
    for k, (key, _, labs) in enumerate(SPLITS):
        s = sp[key]
        valid, hi = s["valid"].values, s["high"].values
        for j, m in enumerate((valid & ~hi, valid & hi)):
            out.append((XPOS[2 * k + j], labs[j], m))
    return out


def fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.2f}"


def bracket(ax, x0, x1, y, text):
    ax.plot([x0, x0, x1, x1], [y - 0.08, y, y, y - 0.08], color="0.25", lw=0.7)
    ax.text((x0 + x1) / 2, y + 0.05, text, ha="center", va="bottom", fontsize=7)


def strip_panel(ax, df, grp, col, positive, ylabel, rng):
    vals = [df.loc[m, col].dropna().values for _, _, m in grp]
    for (x, _, _), v in zip(grp, vals, strict=True):
        jit = rng.uniform(-0.18, 0.18, len(v))
        ax.scatter(x + jit, v, s=8, color="0.55", alpha=0.75, lw=0, zorder=2)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([x - 0.3, x + 0.3], [med, med], color="k", lw=1.8, zorder=3)
        ax.plot([x, x], [q1, q3], color="k", lw=0.9, zorder=3)
    ax.axhline(0, color="k", lw=0.6, zorder=1)
    top = max(np.max(v) for v in vals)
    bot = min(np.min(v) for v in vals)
    for k in range(2):
        r = mwu(vals[2 * k + 1], vals[2 * k])
        bracket(ax, XPOS[2 * k], XPOS[2 * k + 1], top + 0.35, fmt_p(r["p"]))
    # Reserved band below the data for the share of episodes with the favorable sign.
    band = bot - 0.45
    for (x, _, _), v in zip(grp, vals, strict=True):
        share = np.mean(v > 0) if positive else np.mean(v < 0)
        ax.text(
            x,
            band,
            f"{100 * share:.0f}%",
            ha="center",
            va="center",
            fontsize=7,
            color="0.15",
        )
    ax.text(
        -0.55,
        band,
        "> 0:" if positive else "< 0:",
        ha="left",
        va="center",
        fontsize=6.5,
        color="0.35",
    )
    ax.set_ylim(band - 0.35, top + 0.9)
    ax.set_ylabel(ylabel, fontsize=8)


def style_x(ax, grp, df):
    ax.set_xticks([x for x, _, _ in grp])
    ax.set_xticklabels([f"{lab}\n(n={int(m.sum())})" for _, lab, m in grp], fontsize=7)
    for k, (_, title, _) in enumerate(SPLITS):
        ax.text(
            (XPOS[2 * k] + XPOS[2 * k + 1]) / 2,
            -0.2,
            title,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=7.5,
            fontweight="bold",
        )
    ax.set_xlim(-0.6, 4.2)
    ax.tick_params(axis="y", labelsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def stacked(ax, grp, cats, colors):
    """cats: list of boolean arrays per category (same length as df)."""
    for x, _, m in grp:
        base = 0.0
        n = m.sum()
        for c, col in zip(cats, colors, strict=True):
            h = 100 * np.sum(c & m) / n
            ax.bar(x, h, 0.62, bottom=base, color=col, edgecolor="white", lw=0.8)
            base += h
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of episodes (%)", fontsize=8)


def main():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "d2", "d2_events.csv"))
    grp = groups(df)
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.0), constrained_layout=True)

    strip_panel(
        axs[0, 0],
        df,
        grp,
        "thetae_T0",
        True,
        r"NYC $\theta_{e,850}$ anomaly at onset ($\sigma$)",
        rng,
    )
    strip_panel(
        axs[0, 1],
        df,
        grp,
        "z500_T0",
        False,
        r"Upstream $Z_{500}$ anomaly at onset ($\sigma$)",
        rng,
    )

    moist, trough = df["thetae_T0"] > 0, df["z500_T0"] < 0
    cats = [moist & trough, moist & ~trough, ~moist & trough, ~moist & ~trough]
    stacked(axs[1, 0], grp, cats, [c for _, _, c in COMBO])
    axs[1, 0].legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in COMBO],
        labels=[lab for _, lab, _ in COMBO],
        fontsize=6.5,
        ncol=2,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
    )

    nodes = list(NODE_COLORS)
    stacked(
        axs[1, 1],
        grp,
        [(df["evsom"] == n).values for n in nodes],
        list(NODE_COLORS.values()),
    )
    axs[1, 1].legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in NODE_COLORS.values()],
        labels=[f"evSOM {n}" for n in nodes],
        fontsize=6.5,
        ncol=2,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
    )
    sp = build_splits(df)
    for k, (key, _, _) in enumerate(SPLITS):
        s = sp[key]
        v = s["valid"].values
        p = node_mix_test(s["high"].values[v], df["evsom"].values[v])["p_mc"]
        axs[1, 1].text(
            (XPOS[2 * k] + XPOS[2 * k + 1]) / 2,
            101,
            fmt_p(p),
            ha="center",
            va="bottom",
            fontsize=7,
        )
    axs[1, 1].set_ylim(0, 108)
    axs[1, 1].set_yticks(range(0, 101, 20))
    axs[1, 0].set_yticks(range(0, 101, 20))
    axs[1, 0].set_ylim(0, 108)

    for ax, letter in zip(axs.flat, "abcd", strict=True):
        style_x(ax, grp, df)
        ax.text(
            -0.16,
            1.0,
            f"({letter})",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    os.makedirs(OUT_DIR, exist_ok=True)
    base = os.path.join(OUT_DIR, "figS10_stratification")
    fig.savefig(f"{base}.pdf")
    fig.savefig(f"{base}.png", dpi=DPI_RASTER)
    plt.close(fig)
    print(f"Saved {base}.pdf/.png")


if __name__ == "__main__":
    main()
