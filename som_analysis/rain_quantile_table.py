"""
Rainfall quantiles for the SI table (R2 #4): where do flash-flood episodes sit
in the warm-season rainfall distribution?

For ASOS (4 stations, 1996-2025) and Stage IV (NYC-box cells, 2002-2025),
May-Oct, UTC days:
  * wet days: daily maximum over stations/cells of the daily total >= 0.254 mm;
    for each wet day, the peak hourly rate (max over stations/cells and hours)
    and the daily total (max over stations/cells);
  * flash-flood episodes: peak hourly rate within (t0-6 h, t0+6 h] and the
    onset-day total, both maxima over stations/cells (as in
    extreme_day_comparison and Fig. S8).
Reports Q10/Q50/Q75/Q95/Q99 and the percentile rank of the flash-flood median
within the wet-day distribution. Writes results/d4/rain_quantiles.json and a
LaTeX table body results/d4/table_rain_quantiles.tex.

Usage (from the project root):
    python -m som_analysis.rain_quantile_table
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import percentileofscore  # noqa: E402

from som_analysis.extreme_day_comparison import (  # noqa: E402
    OUT_DIR,
    WET_MM,
    asos_hourly_mm,
    asos_tables,
    day_of,
    evaluate,
    load_events,
    quantiles,
    stageiv_nyc,
    stageiv_tables,
    warm_days_between,
)

MAY_OCT = list(range(5, 11))


def wet_day_stats(daily, hours, warm):
    """Per wet warm-season day: (peak hourly rate, daily total), maxima over columns."""
    total = daily.max(axis=1, skipna=True)
    peak = hours.max(axis=1, skipna=True).groupby(day_of(hours.index, False)).max()
    days = pd.DatetimeIndex([d for d in warm if d in total.index])
    total, peak = total.reindex(days), peak.reindex(days)
    wet = total >= WET_MM
    return peak[wet].dropna(), total[wet].dropna()


def block(name, daily, hours, events, warm):
    _, ev = evaluate(events, daily, hours, False, MAY_OCT, warm)
    peak, total = wet_day_stats(daily, hours, warm)
    out = {}
    for var, clim, ff in (
        ("peak_rate_mm_h", peak, ev["max_rate"].dropna()),
        ("daily_total_mm", total, ev["max_daily"].dropna()),
    ):
        out[var] = dict(
            wet_days=quantiles(clim),
            ff_episodes=quantiles(ff),
            ff_median_pct_rank=float(percentileofscore(clim, np.median(ff))),
        )
    print(f"{name}: {len(peak)} wet days, {len(ev)} FF episodes")
    return out


def latex(res):
    rows = []
    labels = {
        "asos": "ASOS (4 stations, 1996--2025)",
        "stageiv": r"Stage IV (NYC box, 2002--2025)",
    }
    vlab = {
        "peak_rate_mm_h": r"Peak hourly rate (mm~h$^{-1}$)",
        "daily_total_mm": "Daily total (mm)",
    }
    for ds in ("asos", "stageiv"):
        rows.append(rf"\multicolumn{{8}}{{l}}{{\textit{{{labels[ds]}}}}} \\")
        for var in ("peak_rate_mm_h", "daily_total_mm"):
            r = res[ds][var]
            for key, lab in (("wet_days", "wet days"), ("ff_episodes", "flash floods")):
                q = r[key]
                rank = f"{r['ff_median_pct_rank']:.0f}" if key == "ff_episodes" else ""
                rows.append(
                    f"{vlab[var] if key == 'wet_days' else ''} & {lab} & {q['n']} & "
                    + " & ".join(
                        f"{q[k]:.1f}" for k in ("Q10", "Q50", "Q75", "Q95", "Q99")
                    )
                    + f" & {rank} \\\\"
                )
    return "\n".join(rows) + "\n"


def main():
    events, _ = load_events()
    res = dict(
        definition=(
            "May-Oct UTC days; wet day = max over stations/cells of daily total "
            ">= 0.254 mm; FF peak rate within (t0-6h, t0+6h], FF total on the "
            "UTC onset day; maxima over stations/cells. ff_median_pct_rank = "
            "percentile rank of the FF median among wet days."
        )
    )
    daily, hours = asos_tables(asos_hourly_mm(), False)
    res["asos"] = block(
        "ASOS", daily, hours, events, warm_days_between(1996, 2025, False)
    )
    times, vals, _, _ = stageiv_nyc()
    daily, hours = stageiv_tables(times, vals, False)
    res["stageiv"] = block(
        "Stage IV",
        daily,
        hours,
        events[events >= "2002-05-01"],
        warm_days_between(2002, 2025, False),
    )
    with open(os.path.join(OUT_DIR, "rain_quantiles.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(OUT_DIR, "table_rain_quantiles.tex"), "w") as f:
        f.write(latex(res))
    print(f"Wrote {OUT_DIR}/rain_quantiles.json and table_rain_quantiles.tex")


if __name__ == "__main__":
    main()
