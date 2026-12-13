"""
Phase 4 (D5) methods-sensitivity analyses for the GRL revision.

  times      R1 m4: window-end hours for the last event and the event nearest
             the episode midpoint of each SOM event's SED episode
             -> /mnt/drive2/SOM_phase4/times_{last,mid}.csv
  first      R1 m4: first- vs last- vs mid-episode event. (a) the alternative
             fields projected onto the final SOMs (node agreement), (b) the
             static SOM and evSOM retrained on them (robustness stage 7; ARI
             vs the baseline ensemble), (c) the all-days risk table with the
             alternative flash-flood days.
  moisture   R1 m5: final SOMs retrained with IVT / TCWV / q850 in place of
             theta_e (robustness stage 8): conclusion-level metrics.
  grid       R1 m6: grid sweep (robustness stages 3a and 6): QE, TE, seed ARI,
             true-Sammon folding, persistence of the key results, and whether
             larger evSOMs subdivide the 2x2 archetypes.

Every result uses the final configuration (v2 intermediates, preonset
flash-flood days, 48-h evSOM). Outputs: <OUT>/<analysis>/{*.json, *.md}, with
OUT = /mnt/drive2/SOM_phase4 (copied to results/phase4/ in the repo).

Usage (from the project root):
    python -m som_analysis.phase4_sensitivity times
    OMP_NUM_THREADS=1 python -m som_analysis.phase4_sensitivity first|moisture|grid
"""

import os

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import adjusted_rand_score as ari  # noqa: E402

from som_analysis.config import SOM_INTERMEDIATE_PATH_V2 as P  # noqa: E402
from som_analysis.helpers import load_moist_var, node_label  # noqa: E402
from som_analysis.moisture_forcing_metrics import NYC_BOX, UPSTREAM_BOXES  # noqa: E402
from som_analysis.timeutils import (  # noqa: E402
    ff_day,
    ff_event_hours_utc,
    load_sed,
)

OUT = "/mnt/drive2/SOM_phase4"
FINAL_ROOT = "/mnt/drive2/SOM_runs/final"
RUNS = "/mnt/drive2/SOM_robustness/runs"
CACHE = {
    "alldays": f"{FINAL_ROOT}/figs/Z500-and-thetae-alldays-SOM/.cache/som_results.npz",
    "static": f"{FINAL_ROOT}/figs/Z500-and-thetae-SOM/.cache/som_results.npz",
    "evsom": f"{FINAL_ROOT}/figs/Z500-and-thetae-evSOM-48h/.cache/som_results.npz",
}
UP_BOX = UPSTREAM_BOXES["trough_T0"]  # evSOM A1/B1 trough at onset (as D3)
# name -> (intermediate prefix, variable in file)
MOIST = {
    "thetae": ("era5_thetae", "theta_e"),
    "IVT": ("era5_ivt", "ivt"),
    "tcwv": ("era5_tcwv", "tcwv"),
    "q850": ("era5_q850", "q"),
}


# ── Shared helpers ────────────────────────────────────────────────────────────


def _box(da, box):
    n, s, w, e = box
    return da.sel(latitude=slice(n, s), longitude=slice(w, e)).mean(
        ["latitude", "longitude"]
    )


def _load(path, var):
    return load_moist_var(path, var) if var != "z" else xr.load_dataarray(path)


def daily_box_series():
    """UTC-day standardized-anomaly box means (unweighted v2 anomalies) for
    all 5520 warm-season days: NYC moisture for each variable, upstream Z500."""
    path = os.path.join(OUT, "cache", "daily_boxes.csv")
    have = [
        mv
        for mv, (pfx, _) in MOIST.items()
        if os.path.exists(f"{P}{pfx}_norm_daily.nc")
    ]
    if os.path.exists(path):
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        if all(f"{mv}_nyc" in df for mv in have):
            return df
    cols = {}
    z = xr.load_dataarray(f"{P}era5_Z500_norm_daily.nc")
    cols["z500_up"] = _box(z, UP_BOX).values
    idx = pd.DatetimeIndex(z["valid_time"].values)
    for mv, (pfx, v) in MOIST.items():
        f = f"{P}{pfx}_norm_daily.nc"
        if not os.path.exists(f):
            continue
        m = load_moist_var(f, v)
        assert (pd.DatetimeIndex(m["valid_time"].values) == idx).all()
        cols[f"{mv}_nyc"] = _box(m, NYC_BOX).values
    df = pd.DataFrame(cols, index=idx)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path)
    return df


def event_box_series(tag="first"):
    """Per-event box means of the unweighted standardized anomalies at T0 and
    T-24 h, from the 48-h window files (tag: first = SOM events, last, mid)."""
    path = os.path.join(OUT, "cache", f"event_boxes_{tag}.csv")
    sfx = "" if tag == "first" else f"_{tag}"
    have = [
        mv
        for mv, (pfx, _) in MOIST.items()
        if os.path.exists(f"{P}{pfx}_norm_ffe_evsom48h{sfx}.nc")
    ]
    if os.path.exists(path):
        df = pd.read_csv(path)
        if all(f"{mv}_nyc_T0" in df for mv in have):
            return df
    cols = {}
    z = xr.open_dataarray(f"{P}era5_Z500_norm_ffe_evsom48h{sfx}.nc")
    for h in (0, -24):
        cols[f"z500_up_T{h}"] = _box(z.sel(hour_offset=h), UP_BOX).values
    t = pd.DatetimeIndex(z["event_time"].values)
    for mv, (pfx, v) in MOIST.items():
        f = f"{P}{pfx}_norm_ffe_evsom48h{sfx}.nc"
        if not os.path.exists(f):
            continue
        ds = xr.open_dataset(f)
        m = ds[v] if v in ds else ds[list(ds.data_vars)[0]]
        assert (pd.DatetimeIndex(m["event_time"].values) == t).all()
        for h in (0, -24):
            cols[f"{mv}_nyc_T{h}"] = _box(m.sel(hour_offset=h), NYC_BOX).values
    df = pd.DataFrame(cols).assign(event_time=t)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    return df


def bmu(X, W):
    """Best-matching node (Euclidean) of each row of X for weights W."""
    d = (W**2).sum(1)[None] - 2 * X @ W.T
    return d.argmin(1)


def flat(bmus, ydim):
    return bmus[:, 0] * ydim + bmus[:, 1]


def final_labels(kind):
    z = np.load(CACHE[kind])
    ydim = z["hit_map"].shape[0]
    return flat(z["bmus"], ydim), z


def runs_index():
    """{json(config without seed): {seed: path}} for all robustness runs."""
    idx = {}
    for f in sorted(os.listdir(RUNS)):
        c = json.loads(str(np.load(os.path.join(RUNS, f))["config"]))
        seed = c.pop("seed")
        idx.setdefault(json.dumps(c, sort_keys=True), {})[seed] = os.path.join(RUNS, f)
    return idx


def find_runs(idx, **want):
    """Runs whose config matches `want` on every given key (with the
    robustness DEFAULTS filled in): {seed: path}."""
    from som_analysis.robustness_experiment import full

    out = {}
    for key, seeds in idx.items():
        c = full(json.loads(key))
        if all(c.get(k) == v for k, v in want.items()):
            if out:
                raise ValueError(f"ambiguous run selection {want}")
            out = seeds
    return out


BASE = dict(init="random", mode="random", sigma2=1.0, inter="v2", length=5)
BASE_2X2 = dict(BASE, lr1=0.5, lr2=0.02, xdim=None, ydim=None)
BASE_ALLDAYS = dict(BASE, kind="alldays", lr1=0.3, lr2=0.02)


def node_stats(labels, nn, values):
    """Node means of per-sample diagnostics: {name: array(nn)}."""
    cnt = np.bincount(labels, minlength=nn)
    return {
        k: np.bincount(labels, weights=np.asarray(v), minlength=nn) / np.maximum(cnt, 1)
        for k, v in values.items()
    }


def alldays_metrics(labels, nn, ydim, is_ff, days, moist="thetae"):
    """Conclusion-level metrics of an all-days SOM partition.

    Node character comes from node-mean UTC-day anomalies over NYC (theta_e,
    and the training moisture variable) and over the upstream trough box (Z500),
    so it is comparable across moisture variables and grids."""
    tot = np.bincount(labels, minlength=nn)
    ff = np.bincount(labels[is_ff], minlength=nn)
    p0 = is_ff.mean()
    rr = np.where(tot > 0, ff / np.maximum(tot, 1), np.nan) / p0
    vals = {"thetae": days["thetae_nyc"].values, "z500": days["z500_up"].values}
    if moist != "thetae":
        vals["train"] = days[f"{moist}_nyc"].values
    ns = node_stats(labels, nn, vals)
    top = int(np.nanargmax(rr))
    moist_node = ns["thetae"] > 0
    trough_node = ns["z500"] < 0
    ok = tot > 0
    out = dict(
        top_node=node_label(*divmod(top, ydim)),
        top_rr=float(rr[top]),
        top_ff_days=int(ff[top]),
        top_thetae=float(ns["thetae"][top]),
        top_z500=float(ns["z500"][top]),
        top_is_trough_moist=bool(moist_node[top] and trough_node[top]),
        n_nodes_rr_ge2=int((rr >= 2).sum()),
        rr_ge2_all_trough_moist=bool(
            all(moist_node[k] and trough_node[k] for k in np.flatnonzero(rr >= 2))
        ),
        # ≥2× nodes that are not trough+moist: (FF days, days, RR, θe, Z500 up)
        rr_ge2_other=[
            (
                int(ff[k]),
                int(tot[k]),
                float(rr[k]),
                float(ns["thetae"][k]),
                float(ns["z500"][k]),
            )
            for k in np.flatnonzero(rr >= 2)
            if not (moist_node[k] and trough_node[k])
        ],
        empty_ff_nodes=int((ff[ok] == 0).sum()),
        rho_rr_thetae=float(spearmanr(rr[ok], ns["thetae"][ok])[0]),
        rho_rr_z500=float(spearmanr(rr[ok], ns["z500"][ok])[0]),
        ff_in_moist_nodes=float(moist_node[labels[is_ff]].mean()),
        days_in_moist_nodes=float(moist_node[labels].mean()),
        ff_in_trough_nodes=float(trough_node[labels[is_ff]].mean()),
        days_in_trough_nodes=float(trough_node[labels].mean()),
        ff_in_trough_moist_nodes=float(
            (moist_node & trough_node)[labels[is_ff]].mean()
        ),
    )
    if moist != "thetae":
        out["top_train_moist"] = float(ns["train"][top])
        out["rho_rr_train_moist"] = float(spearmanr(rr[ok], ns["train"][ok])[0])
    return out


# Trough-type node of a flash-flood-only SOM: node-mean upstream Z500 anomaly at
# T0 below -0.5 sigma (final 48-h evSOM: A1 -1.48, B1 -0.82, A2 -0.57; B2 +0.37,
# so 76 of 118 episodes are in trough-type nodes).
TROUGH_SIGMA = -0.5


def event_metrics(labels, nn, ev, ref=None, moist="thetae"):
    """Conclusion-level metrics of a flash-flood-only partition (static or
    evSOM): trough-type nodes (node-mean upstream Z500 at T0 < TROUGH_SIGMA),
    whether every
    node is moist at T0 (NYC theta_e > 0), node shares, ARI vs `ref`."""
    vals = {"thetae": ev["thetae_nyc_T0"].values, "z500": ev["z500_up_T0"].values}
    if moist != "thetae":
        vals["train"] = ev[f"{moist}_nyc_T0"].values
    ns = node_stats(labels, nn, vals)
    cnt = np.bincount(labels, minlength=nn)
    trough = ns["z500"] < TROUGH_SIGMA
    occ = cnt > 0
    out = dict(
        node_counts=cnt.tolist(),
        top2_share=float(np.sort(cnt)[-2:].sum() / len(labels)),
        share_in_trough_nodes=float(trough[labels].mean()),
        n_trough_nodes=int((trough & occ).sum()),
        min_node_thetae_T0=float(ns["thetae"][occ].min()),
        all_nodes_moist_T0=bool((ns["thetae"][occ] > 0).all()),
    )
    if moist != "thetae":
        out["min_node_train_moist_T0"] = float(ns["train"][occ].min())
    if ref is not None:
        out["ari_vs_final"] = float(ari(ref, labels))
    return out


def pairwise_ari(labs):
    return [float(ari(a, b)) for a, b in itertools.combinations(labs, 2)]


def q(x):
    """median [min-max] summary of a list."""
    x = np.asarray(x, dtype=float)
    return dict(median=float(np.median(x)), min=float(x.min()), max=float(x.max()))


def fmt(d, nd=2):
    return f"{d['median']:.{nd}f} [{d['min']:.{nd}f}–{d['max']:.{nd}f}]"


def write(name, metrics, md):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{name}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1, default=float)
    with open(os.path.join(d, f"{name}_summary.md"), "w") as f:
        f.write(md)
    print(md)
    print(f"Wrote {d}")


# ── R1 m4: alternative event hours ────────────────────────────────────────────


def som_events():
    """The SOM's flash-flood events: one row per event (= SED episode), in the
    order of the intermediates, with the episode's first/last/mid event hour."""
    sed = load_sed()
    first = sed.drop_duplicates("EPISODE_ID", keep="first").copy()
    first["hour"] = first["BEGIN_UTC"].dt.floor("h")
    hours = ff_event_hours_utc()
    first = first[first["hour"].isin(hours)]
    first = first[~first["hour"].dt.normalize().duplicated(keep="first")]
    rows = []
    for _, r in first.iterrows():
        ep = sed[sed["EPISODE_ID"] == r["EPISODE_ID"]].sort_values("BEGIN_UTC")
        b = ep["BEGIN_UTC"]
        mid_t = b.min() + (b.max() - b.min()) / 2
        # Event nearest the midpoint of the episode's onsets (earlier on ties)
        mid = b.iloc[int(np.argmin(np.abs((b - mid_t).dt.total_seconds().values)))]
        rows.append(
            dict(
                episode=r["EPISODE_ID"],
                first=r["hour"],
                first_exact=r["BEGIN_UTC"],
                last=b.max().floor("h"),
                mid=mid.floor("h"),
                n_events=len(ep),
                span_h=(b.max() - b.min()).total_seconds() / 3600,
            )
        )
    return pd.DataFrame(rows)


def cmd_times():
    import xarray as xr

    from som_analysis.config import SOM_INTERMEDIATE_PATH_V2

    df = som_events()
    # Order of the 48-h evSOM intermediates (= every SOM's event order)
    ref = xr.open_dataarray(
        f"{SOM_INTERMEDIATE_PATH_V2}era5_Z500_norm_weighted_ffe_evsom48h.nc"
    )
    order = pd.DatetimeIndex(ref["event_time"].values)
    df = df.set_index("first").loc[order].rename_axis("first").reset_index()
    assert len(df) == 118, len(df)
    os.makedirs(OUT, exist_ok=True)
    for tag in ("last", "mid"):
        df[["first", tag]].rename(columns={tag: "time"}).to_csv(
            os.path.join(OUT, f"times_{tag}.csv"), index=False
        )
    df.to_csv(os.path.join(OUT, "episodes.csv"), index=False)
    multi = df[df["n_events"] > 1]
    print(f"{len(df)} events; {len(multi)} from multi-event episodes")
    print(
        f"span (first -> last onset) in multi-event episodes: median "
        f"{multi['span_h'].median():.2f} h, p90 {multi['span_h'].quantile(0.9):.2f} h, "
        f"> 3 h: {(multi['span_h'] > 3).sum()}, > 6 h: {(multi['span_h'] > 6).sum()}"
    )
    for tag in ("last", "mid"):
        print(f"{tag}: hour differs from first for {(df[tag] != df['first']).sum()}")


def cmd_first():
    from som_analysis.robustness_experiment import load_X

    eps = pd.read_csv(
        os.path.join(OUT, "episodes.csv"), parse_dates=["first", "last", "mid"]
    )
    multi = eps["n_events"] > 1
    idx = runs_index()
    metrics = dict(
        n_events=len(eps),
        n_multi_event_episodes=int(multi.sum()),
        span_h_median=float(eps.loc[multi, "span_h"].median()),
        span_h_p90=float(eps.loc[multi, "span_h"].quantile(0.9)),
        span_gt3h=int((eps.loc[multi, "span_h"] > 3).sum()),
        span_gt6h=int((eps.loc[multi, "span_h"] > 6).sum()),
    )
    ev_first = event_box_series("first")
    lines = [
        "# R1 m4: first- vs last- vs mid-episode event (final SOMs)\n",
        f"{len(eps)} events; {multi.sum()} from multi-event episodes; first→last onset "
        f"span median {metrics['span_h_median']:.2f} h, p90 {metrics['span_h_p90']:.2f} h, "
        f"> 3 h: {metrics['span_gt3h']}, > 6 h: {metrics['span_gt6h']}.\n",
    ]
    # (a) projection onto the final static SOM / evSOM
    lines.append("## (a) Alternative fields projected onto the final SOMs\n")
    lines.append(
        "| SOM | variant | events with a different hour | same node (all 118) | same node (changed only) | ARI |"
    )
    lines.append("|---|---|---|---|---|---|")
    for kind in ("static", "evsom"):
        base, z = final_labels(kind)
        W = z["weights"]
        hours = 48
        Xb = load_X(kind, "v2", hours, "thetae", "first")
        pb = bmu(Xb, W)
        assert (pb == base).all(), f"{kind}: projection does not reproduce the cache"
        for tag in ("last", "mid"):
            Xa = load_X(kind, "v2", hours, "thetae", tag)
            pa = bmu(Xa, W)
            ch = (eps[tag] != eps["first"]).values
            m = dict(
                n_changed=int(ch.sum()),
                agree_all=float((pa == base).mean()),
                agree_changed=float((pa[ch] == base[ch]).mean()),
                ari=float(ari(base, pa)),
                moved=[
                    f"{node_label(*divmod(int(a), 2))}->{node_label(*divmod(int(b), 2))}"
                    for a, b in zip(base[pa != base], pa[pa != base], strict=True)
                ],
            )
            metrics[f"projection_{kind}_{tag}"] = m
            lines.append(
                f"| {kind} | {tag} | {m['n_changed']} | {m['agree_all']:.1%} | "
                f"{m['agree_changed']:.1%} | {m['ari']:.2f} |"
            )
    # (b) retrained on the alternative hours vs the baseline ensemble, same seeds
    lines.append(
        "\n## (b) Retrained (up to 10 seeds; n per row) vs the baseline ensemble\n"
    )
    lines.append(
        "ARI between the alternative-hour SOM and the baseline SOM of the same seed, "
        "vs baseline seed-vs-seed ARI (seeds 0–9), and conclusion-level metrics of the "
        "alternative-hour SOMs (trough-type nodes: node-mean upstream Z500 < −0.5σ at T0).\n"
    )
    lines.append(
        "| SOM | variant | n seeds | ARI alt vs base (same seed) | base seed-vs-seed ARI | share in trough nodes | all nodes moist at T0 |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for kind in ("static", "evsom"):
        want = dict(
            BASE_2X2, kind=kind, hours=48 if kind == "evsom" else 24, moist="thetae"
        )
        base_runs = find_runs(idx, **want, events="first")
        bl = {s: np.load(p)["labels"] for s, p in base_runs.items() if s < 10}
        ref, _ = final_labels(kind)
        bmet = [event_metrics(lab, 4, ev_first, ref) for lab in bl.values()]
        metrics[f"retrain_{kind}_base"] = dict(
            seed_ari=q(pairwise_ari(list(bl.values()))),
            share_in_trough_nodes=q([m["share_in_trough_nodes"] for m in bmet]),
        )
        for tag in ("last", "mid"):
            alt = find_runs(idx, **want, events=tag)
            if not alt:
                lines.append(f"| {kind} | {tag} | 0 | (not run) | | | |")
                continue
            ev_alt = event_box_series(tag)
            pair = [
                float(ari(bl[s], np.load(p)["labels"]))
                for s, p in alt.items()
                if s in bl
            ]
            am = [
                event_metrics(np.load(p)["labels"], 4, ev_alt, ref)
                for p in alt.values()
            ]
            m = dict(
                n=len(alt),
                ari_alt_vs_base_same_seed=q(pair),
                ari_alt_vs_final=q([x["ari_vs_final"] for x in am]),
                share_in_trough_nodes=q([x["share_in_trough_nodes"] for x in am]),
                all_nodes_moist_T0=float(
                    np.mean([x["all_nodes_moist_T0"] for x in am])
                ),
            )
            metrics[f"retrain_{kind}_{tag}"] = m
            lines.append(
                f"| {kind} | {tag} | {m['n']} | {fmt(m['ari_alt_vs_base_same_seed'])} | "
                f"{fmt(metrics[f'retrain_{kind}_base']['seed_ari'])} | "
                f"{fmt(m['share_in_trough_nodes'])} (base "
                f"{fmt(metrics[f'retrain_{kind}_base']['share_in_trough_nodes'])}) | "
                f"{m['all_nodes_moist_T0']:.0%} of seeds |"
            )
    # (c) all-days risk with the alternative flash-flood days
    lines.append(
        "\n## (c) All-days SOM (final 5×3) with alternative flash-flood days\n"
    )
    lab, z = final_labels("alldays")
    days = daily_box_series()
    is_ff = z["is_ff"].astype(bool)
    assert is_ff.sum() == 118
    assert (days.index.isin(ff_day(pd.DatetimeIndex(eps["first"]))) == is_ff).all()
    base_m = alldays_metrics(lab, 15, 3, is_ff, days)
    metrics["alldays_first"] = base_m
    lines.append(
        "| variant | FF days changed | top node (RR) | nodes ≥ 2× | top trough+moist | ρ(RR, θe NYC) | ρ(RR, Z500 up) |"
    )
    lines.append("|---|---|---|---|---|---|---|")

    def row(name, n_ch, m):
        lines.append(
            f"| {name} | {n_ch} | {m['top_node']} ({m['top_rr']:.2f}×) | {m['n_nodes_rr_ge2']} | "
            f"{m['top_is_trough_moist']} | {m['rho_rr_thetae']:.2f} | {m['rho_rr_z500']:.2f} |"
        )

    row("first (final)", 0, base_m)
    for tag in ("last", "mid"):
        d_alt = pd.DatetimeIndex(ff_day(pd.DatetimeIndex(eps[tag])))
        d_base = pd.DatetimeIndex(ff_day(pd.DatetimeIndex(eps["first"])))
        alt_ff = days.index.isin(d_alt)
        assert alt_ff.sum() == len(d_alt.unique())
        m = alldays_metrics(lab, 15, 3, alt_ff, days)
        m["ff_days_changed"] = int((d_alt != d_base).sum())
        m["n_ff_days"] = int(alt_ff.sum())
        metrics[f"alldays_{tag}"] = m
        row(tag, m["ff_days_changed"], m)
    write("first_event", metrics, "\n".join(lines) + "\n")


def _auc(x, is_ff):
    from scipy.stats import mannwhitneyu

    u = mannwhitneyu(x[is_ff], x[~is_ff]).statistic
    return float(u / (is_ff.sum() * (~is_ff).sum()))


def _agg_alldays(ms, moist):
    out = dict(
        n=len(ms),
        top_is_trough_moist=float(np.mean([m["top_is_trough_moist"] for m in ms])),
        rr_ge2_all_trough_moist=float(
            np.mean([m["rr_ge2_all_trough_moist"] for m in ms])
        ),
        top_rr=q([m["top_rr"] for m in ms]),
        n_nodes_rr_ge2=q([m["n_nodes_rr_ge2"] for m in ms]),
        empty_ff_nodes=q([m["empty_ff_nodes"] for m in ms]),
        rho_rr_thetae=q([m["rho_rr_thetae"] for m in ms]),
        rho_rr_z500=q([m["rho_rr_z500"] for m in ms]),
        ff_in_moist_nodes=q([m["ff_in_moist_nodes"] for m in ms]),
        days_in_moist_nodes=q([m["days_in_moist_nodes"] for m in ms]),
        ff_in_trough_nodes=q([m["ff_in_trough_nodes"] for m in ms]),
        days_in_trough_nodes=q([m["days_in_trough_nodes"] for m in ms]),
        ff_in_trough_moist_nodes=q([m["ff_in_trough_moist_nodes"] for m in ms]),
    )
    if moist != "thetae":
        out["rho_rr_train_moist"] = q([m["rho_rr_train_moist"] for m in ms])
    return out


def _agg_events(ms, labs):
    return dict(
        n=len(ms),
        seed_ari=q(pairwise_ari(labs)),
        ari_vs_final=q([m["ari_vs_final"] for m in ms]),
        top2_share=q([m["top2_share"] for m in ms]),
        share_in_trough_nodes=q([m["share_in_trough_nodes"] for m in ms]),
        n_trough_nodes=q([m["n_trough_nodes"] for m in ms]),
        all_nodes_moist_T0=float(np.mean([m["all_nodes_moist_T0"] for m in ms])),
    )


def cmd_moisture():
    idx = runs_index()
    days = daily_box_series()
    ev = event_box_series("first")
    ad_lab, z = final_labels("alldays")
    is_ff = z["is_ff"].astype(bool)
    metrics = {"som_independent_auc_daily": {}}
    # SOM-independent: how well each NYC moisture anomaly (UTC-day mean on the
    # flash-flood day) separates FF days from all warm-season days, vs Z500 up.
    for c in days.columns:
        x = days[c].values * (-1 if c == "z500_up" else 1)
        metrics["som_independent_auc_daily"][c] = _auc(x, is_ff)
    refs = {k: final_labels(k)[0] for k in ("static", "evsom")}
    lines = [
        "# R1 m5: moisture variable (final SOMs retrained with θe replaced)\n",
        "Seeds 0–9 per variable (θe = the final ensemble, same seeds). Node character "
        "from node-mean UTC-day anomalies: NYC θe850 (moist node: > 0) and upstream "
        "Z500 in the trough_T0 box (trough node: < 0), so nodes are comparable across "
        "variables.\n",
        "SOM-independent AUC (FF day vs all warm-season days, UTC-day box means; Z500 "
        "sign-flipped): "
        + ", ".join(
            f"{k} {v:.2f}" for k, v in metrics["som_independent_auc_daily"].items()
        )
        + "\n",
        "## All-days SOM (5×3)\n",
        "| moisture var | n | top node trough+moist | all ≥2× nodes trough+moist | top RR | ρ(RR, θe NYC) | ρ(RR, own var NYC) | ρ(RR, Z500 up) | FF in moist nodes (all days) | FF in trough nodes (all days) | seed ARI | ARI vs final θe |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    ev_rows = []
    for mv in ("thetae", "IVT", "tcwv", "q850"):
        ad = find_runs(
            idx, **BASE_ALLDAYS, xdim=5, ydim=3, hours=24, moist=mv, events="first"
        )
        ad = {s: p for s, p in ad.items() if s < 10}
        if not ad:
            lines.append(f"| {mv} | (not run yet) |" + " |" * 10)
            continue
        labs = [np.load(p)["labels"].astype(int) for p in ad.values()]
        ms = [alldays_metrics(lab, 15, 3, is_ff, days, mv) for lab in labs]
        a = _agg_alldays(ms, mv)
        a["seed_ari"] = q(pairwise_ari(labs))
        a["ari_vs_final"] = q([ari(ad_lab, lab) for lab in labs])
        metrics[f"alldays_{mv}"] = a
        own = (
            fmt(a["rho_rr_train_moist"]) if mv != "thetae" else fmt(a["rho_rr_thetae"])
        )
        lines.append(
            f"| {mv} | {a['n']} | {a['top_is_trough_moist']:.0%} | {a['rr_ge2_all_trough_moist']:.0%} | "
            f"{fmt(a['top_rr'])} | {fmt(a['rho_rr_thetae'])} | {own} | {fmt(a['rho_rr_z500'])} | "
            f"{fmt(a['ff_in_moist_nodes'])} ({fmt(a['days_in_moist_nodes'])}) | "
            f"{fmt(a['ff_in_trough_nodes'])} ({fmt(a['days_in_trough_nodes'])}) | "
            f"{fmt(a['seed_ari'])} | {fmt(a['ari_vs_final'])} |"
        )
        for kind in ("static", "evsom"):
            want = dict(BASE_2X2, kind=kind, hours=48 if kind == "evsom" else 24)
            r = find_runs(idx, **want, moist=mv, events="first")
            r = {s: p for s, p in r.items() if s < 10}
            if not r:
                ev_rows.append(f"| {kind} | {mv} | (not run yet) |" + " |" * 6)
                continue
            labs = [np.load(p)["labels"].astype(int) for p in r.values()]
            e = _agg_events(
                [event_metrics(lab, 4, ev, refs[kind], mv) for lab in labs], labs
            )
            metrics[f"{kind}_{mv}"] = e
            ev_rows.append(
                f"| {kind} | {mv} | {e['n']} | {fmt(e['seed_ari'])} | {fmt(e['ari_vs_final'])} | "
                f"{fmt(e['share_in_trough_nodes'])} | {fmt(e['n_trough_nodes'], 0)} | "
                f"{e['all_nodes_moist_T0']:.0%} | {fmt(e['top2_share'])} |"
            )
    lines += [
        "\n## Flash-flood-only SOMs (2×2; evSOM 48 h)\n",
        "Trough node: node-mean upstream Z500 at T0 < −0.5σ. 'All nodes moist': every node "
        "has a positive mean NYC θe850 anomaly at T0.\n",
        "| SOM | moisture var | n | seed ARI | ARI vs final θe SOM | share in trough nodes | trough nodes | all nodes moist (seeds) | top-2 share |",
        "|---|---|---|---|---|---|---|---|---|",
        *ev_rows,
    ]
    write("moisture_var", metrics, "\n".join(lines) + "\n")


def cmd_grid():
    from sklearn.manifold import MDS
    from sklearn.metrics import pairwise_distances

    from som_analysis.helpers import sammon_map
    from som_analysis.robustness_experiment import edge_crossings, grid_edges

    idx = runs_index()
    days = daily_box_series()
    ev = event_box_series("first")
    _, z = final_labels("alldays")
    is_ff = z["is_ff"].astype(bool)
    ev_ref, _ = final_labels("evsom")
    metrics = {}
    lines = [
        "# R1 m6: grid-size sweep (final training settings, v2, preonset FF days)\n",
        "Seeds 0–9 per grid. Folding = crossing grid edges in a 2-D projection of the "
        "node weights (true Sammon / metric MDS), median [max] over seeds.\n",
        "## All-days SOM\n",
        "| grid | QE | TE | seed ARI | Sammon / MDS crossings | top node trough+moist | top RR | nodes ≥2× | all ≥2× trough+moist | empty FF nodes | ρ(RR, θe) | ρ(RR, Z500) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    grids = [
        (3, 3),
        (4, 3),
        (4, 4),
        (5, 3),
        (5, 4),
        (6, 4),
        (5, 5),
        (6, 5),
        (7, 4),
        (7, 5),
    ]
    for xd, yd in grids:
        r = find_runs(
            idx,
            **BASE_ALLDAYS,
            xdim=xd,
            ydim=yd,
            hours=24,
            moist="thetae",
            events="first",
        )
        r = {s: p for s, p in r.items() if s < 10}
        if not r:
            lines.append(f"| {xd}×{yd} | (not run yet) |" + " |" * 10)
            continue
        zs = [np.load(p) for p in r.values()]
        labs = [zz["labels"].astype(int) for zz in zs]
        ms = [alldays_metrics(lab, xd * yd, yd, is_ff, days) for lab in labs]
        a = _agg_alldays(ms, "thetae")
        edges = grid_edges(xd, yd)
        cs, cm = [], []
        for zz in zs:
            W = zz["weights"].astype(np.float64)
            Y, _ = sammon_map(W, n_restarts=5, seed=0)
            cs.append(edge_crossings(Y, edges))
            Ym = MDS(
                n_components=2, dissimilarity="precomputed", random_state=0, n_init=4
            ).fit_transform(pairwise_distances(W))
            cm.append(edge_crossings(Ym, edges))
        a.update(
            qe=q([float(zz["qe"]) for zz in zs]),
            te=q([float(zz["te"]) for zz in zs]),
            seed_ari=q(pairwise_ari(labs)),
            sammon_crossings=q(cs),
            mds_crossings=q(cm),
        )
        a["rr_ge2_other"] = [[s, *o] for s, m in zip(r, ms) for o in m["rr_ge2_other"]]
        metrics[f"alldays_{xd}x{yd}"] = a
        lines.append(
            f"| {xd}×{yd} | {a['qe']['median']:.1f} | {a['te']['median']:.3f} | {fmt(a['seed_ari'])} | "
            f"{a['sammon_crossings']['median']:.0f} [{a['sammon_crossings']['max']:.0f}] / "
            f"{a['mds_crossings']['median']:.0f} [{a['mds_crossings']['max']:.0f}] | "
            f"{a['top_is_trough_moist']:.0%} | {fmt(a['top_rr'])} | {fmt(a['n_nodes_rr_ge2'], 0)} | "
            f"{a['rr_ge2_all_trough_moist']:.0%} | {fmt(a['empty_ff_nodes'], 0)} | "
            f"{fmt(a['rho_rr_thetae'])} | {fmt(a['rho_rr_z500'])} |"
        )
    other = [
        (g, *o)
        for g, a in metrics.items()
        if g.startswith("alldays_")
        for o in a["rr_ge2_other"]
    ]
    one = [o for o in other if o[5] > 0 or o[6] < -0.5]  # moist, or a trough
    lines += [
        "\n### Nodes ≥2× that are not trough+moist\n",
        f"{len(other)} nodes over all grids and seeds; {len(one)} have one ingredient "
        "(NYC θe > 0, or upstream Z500 < −0.5σ).\n",
        "| grid | seed | FF days | days | RR | θe NYC | Z500 up |",
        "|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {g.split('_')[1]} | {s} | {f} | {d} | {rr:.2f} | {t:.2f} | {z:.2f} |"
        for g, s, f, d, rr, t, z in other
    ]
    lines += [
        "\n## evSOM\n",
        "Purity vs the final 48-h 2×2 evSOM: share of events in the majority final node of "
        "their node (1 = the larger grid only subdivides the 2×2 archetypes). Trough "
        "nodes: node-mean upstream Z500 at T0 < −0.5σ.\n",
        "| window | grid | QE | TE | seed ARI | Sammon / MDS crossings | purity vs final 2×2 | ARI vs final 2×2 | share in trough nodes | all nodes moist (seeds) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for h, (xd, yd) in itertools.product((24, 48, 72), [(2, 2), (3, 2), (3, 3)]):
        want = dict(BASE_2X2, kind="evsom", hours=h, moist="thetae", events="first")
        if (xd, yd) != (2, 2):
            want.update(xdim=xd, ydim=yd)
        r = {s: p for s, p in find_runs(idx, **want).items() if s < 10}
        if not r:
            lines.append(f"| {h} h | {xd}×{yd} | (not run yet) |" + " |" * 7)
            continue
        zs = [np.load(p) for p in r.values()]
        labs = [zz["labels"].astype(int) for zz in zs]
        nn = xd * yd
        ms = [event_metrics(lab, nn, ev, ev_ref) for lab in labs]
        e = _agg_events(ms, labs)
        pur, cs, cm = [], [], []
        for lab, zz in zip(labs, zs, strict=True):
            ct = np.zeros((nn, 4), int)
            np.add.at(ct, (lab, ev_ref), 1)
            pur.append(ct.max(1).sum() / len(lab))
            if nn > 4:
                W = zz["weights"].astype(np.float64)
                Y, _ = sammon_map(W, n_restarts=5, seed=0)
                cs.append(edge_crossings(Y, grid_edges(xd, yd)))
                Ym = MDS(
                    n_components=2,
                    dissimilarity="precomputed",
                    random_state=0,
                    n_init=4,
                ).fit_transform(pairwise_distances(W))
                cm.append(edge_crossings(Ym, grid_edges(xd, yd)))
        e.update(
            qe=q([float(zz["qe"]) for zz in zs]),
            te=q([float(zz["te"]) for zz in zs]),
            purity_vs_final_2x2=q(pur),
            sammon_crossings=q(cs) if cs else None,
            mds_crossings=q(cm) if cm else None,
        )
        metrics[f"evsom_{h}h_{xd}x{yd}"] = e
        cross = (
            f"{e['sammon_crossings']['median']:.0f} [{e['sammon_crossings']['max']:.0f}] / "
            f"{e['mds_crossings']['median']:.0f} [{e['mds_crossings']['max']:.0f}]"
            if cs
            else "n/a"
        )
        te = f"{e['te']['median']:.3f}" if nn > 4 else "n/a"
        lines.append(
            f"| {h} h | {xd}×{yd} | {e['qe']['median']:.1f} | {te} | {fmt(e['seed_ari'])} | {cross} | "
            f"{fmt(e['purity_vs_final_2x2'])} | {fmt(e['ari_vs_final'])} | "
            f"{fmt(e['share_in_trough_nodes'])} | {e['all_nodes_moist_T0']:.0%} |"
        )
    write("grid_sweep", metrics, "\n".join(lines) + "\n")


# ── Main ──────────────────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("analysis", choices=["times", "first", "moisture", "grid"])
    args = ap.parse_args()
    {
        "times": cmd_times,
        "first": cmd_first,
        "moisture": cmd_moisture,
        "grid": cmd_grid,
    }[args.analysis]()


if __name__ == "__main__":
    main()
