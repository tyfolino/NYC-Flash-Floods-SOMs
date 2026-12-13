# NYC Flash-Flood SOMs

Analysis code for **"Low-Level Moisture Is the Common Precursor of New York City Flash Floods"**
(Janoski, Booth, Devineni, and Galarneau; revised for *Geophysical Research Letters*).

The code classifies the warm-season (May–October, 1996–2025) synoptic circulation over the
northeastern U.S. with self-organizing maps (SOMs) trained on ERA5 500-hPa geopotential height
and 850-hPa equivalent potential temperature anomalies, and relates the classes to New York City
flash floods from the NOAA Storm Events Database:

- **All-days SOM** (5×3): every warm-season day; flash-flood risk per regime.
- **Evolution SOM** (2×2): the 48 hours before each of the 118 flash-flood episodes.
- **Static SOM** (2×2): onset-hour fields only, for comparison with the evolution SOM.

It also computes tropical-cyclone associations (IBTrACS), SOM-independent moisture and forcing
metrics, Stage IV and ASOS rainfall analyses, and every figure in the paper and its Supporting
Information.

## Environment

```bash
mamba env create -f environment.yml   # creates the "soms314" environment
mamba activate soms314
```

## Data

The input data are public and are not redistributed here, except the Storm Events search results
(`data/storm_data_search_results.csv`) and the processed IBTrACS file in
`precip_data_and_tc_association_code/`:

| Dataset | Source | Download script |
|---|---|---|
| ERA5 pressure and single levels | Copernicus Climate Data Store | `ERA5_download_scripts/` |
| Stage IV hourly precipitation | NCAR Earth Observing Laboratory | `ERA5_download_scripts/StageIV_hourly_2002to2025.py` |
| Flash-flood reports | NOAA NCEI Storm Events Database | — |
| Tropical-cyclone tracks | NOAA NCEI IBTrACS v04r01 | — |
| ASOS hourly precipitation (JFK, LGA, Central Park, EWR) | Iowa Environmental Mesonet | — |

## Running the analysis

Everything runs through `run_pipeline.sh` from the repository root (preprocessing → SOM
training → statistics → figures → `results/manuscript_numbers.json`). The header of
`run_pipeline.sh` lists all options and the exact command for the final configuration used in
the paper. Process pools are capped with `--workers` (default 4).

Two analyses run separately: the 30-seed training ensembles (`som_analysis/robustness_experiment.py`)
and the moisture-variable, grid-size and first-event sensitivity tests
(`som_analysis/phase4_sensitivity.py`, Tables S2–S3). Input, cache and output locations are set at the
top of `som_analysis/config.py` (and a few analysis scripts) and point to the authors' machine; edit
them before running.
The final command matches node names (A1, B2, ...) to those of the original submission's SOMs
(`--orient-to`), whose caches are not included; `results/final_som_assignments/` gives the node of
every day and episode as named in the paper.

## Layout

| Path | Contents |
|---|---|
| `preprocessing/` | Anomaly calculation (calendar-day climatology) and SOM input preparation |
| `som_analysis/` | SOM training, node statistics, TC associations, sensitivity and robustness analyses |
| `figure_scripts/` | One script per figure (`fig01`–`fig04`, `figS01`–`figS10`) and Movie S1 |
| `figures/` | Figures as published, one folder per figure, with captions |
| `results/` | Numbers quoted in the paper (`manuscript_numbers.json`) and supporting analyses |
| `data/` | Storm Events Database search results (flash-flood reports) |
| `results/final_som_assignments/` | Final node of every warm-season day (all-days SOM) and of every episode (all three SOMs), with TC associations |

## License

The code is released under the MIT License (see `LICENSE`). The license covers the code in this
repository only; third-party data keep their own terms (for example, ERA5 is distributed under
the Copernicus licence, which requires attribution).

## Citation

Please cite the archived version of this code (see `CITATION.cff`) and the paper.
