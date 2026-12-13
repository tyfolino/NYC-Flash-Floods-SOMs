"""
Slice ERA5 850-hPa specific humidity to the SOM domain (revision, R1 m5:
moisture-variable sensitivity).

The 850-hPa q is stored with temperature in the theta_e source files
(/mnt/drive2/ERA5/NC_files/thetae/era5_thetae_NWHem_YYYY.nc, 0-90N,
180W-0). This writes q on the SOM domain (30-54N, 100-60W), with the same
coordinates as the other hourly_sliced files, to
/mnt/drive2/ERA5/NC_files/q850_sliced/era5_q850_NWHem_YYYY.nc.

Usage (from the project root):
    python -m preprocessing.slice_q850 [--workers 4]
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import xarray as xr

from som_analysis.config import ERA5_SLICED_DIR

SRC = "/mnt/drive2/ERA5/NC_files/thetae/era5_thetae_NWHem_{y}.nc"
OUT_DIR = "/mnt/drive2/ERA5/NC_files/q850_sliced"
YEARS = range(1996, 2026)


def slice_year(y):
    out = os.path.join(OUT_DIR, f"era5_q850_NWHem_{y}.nc")
    if os.path.exists(out):
        return f"{y}: exists"
    ref = xr.open_dataset(f"{ERA5_SLICED_DIR}/era5_tcwv_NWHem_{y}.nc")
    with xr.open_dataset(SRC.format(y=y)) as ds:
        q = (
            ds["q"]
            .sel(latitude=slice(54.0, 30.0), longitude=slice(-100.0, -60.0))
            .load()
        )
    assert np.array_equal(q.latitude.values, ref.latitude.values)
    assert np.array_equal(q.longitude.values, ref.longitude.values)
    assert np.array_equal(q.valid_time.values, ref.valid_time.values)
    ref.close()
    tmp = out + ".tmp"
    q.to_dataset(name="q").to_netcdf(
        tmp, encoding={"q": {"zlib": True, "complevel": 1}}
    )
    os.replace(tmp, out)
    return f"{y}: {dict(q.sizes)}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    with ProcessPoolExecutor(max_workers=min(args.workers, 8)) as ex:
        for msg in ex.map(slice_year, YEARS):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
