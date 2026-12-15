# Road recency and forest loss in the Congo Basin

Code for the paper *"Road recency matters: forest loss concentrates along newly built roads
in the Congo Basin"* (Cretois, Czúcz, Arévalo, Singh & Venter).

We combine roads detected between 2019 and 2023 (Slagter et al., 2024) with high-confidence
RADD forest-disturbance alerts (2019–2024) in the central Congo Basin (10–30°E, 10°S–10°N), and
compare forest near new roads (pioneer, proximate, reopening) with forest near the pre-2019
road network (Kleinschroth et al., 2019).

## Main results

Logistic regression with standard errors clustered by road network; reference = pre-2019 road,
30–100 m, undesignated forest.

- Within 30–100 m, odds of a post-road alert vs pre-2019 roads: pioneer OR 6.91 (6.11–7.82),
  proximate 5.11 (4.53–5.75), reopening 6.57 (5.33–8.10).
- Predicted alert probability at 30–100 m: 11.7–13.6% (pioneer) vs 1.5–2.7% (pre-2019);
  the extra risk declines to the pre-2019 level within 1–2 km.
- Strict protected areas vs undesignated forest along pre-2019 roads: OR 0.60 (0.44–0.83).
- Reverse-causality check (before/after detection vs pre-2019 calendar controls):
  post/pre odds ratios 1.69 (pioneer), 1.71 (proximate), 2.46 (reopening).

Exact values for every table and figure are in `data/processed/*.csv`.

## Repository structure

```
config.example.yaml          Template for your own GFW API key (no key included)
scripts/
  00_download_tiles.py       Download RADD, JRC TMF and Hansen GFC tiles
  01_prepare_roads.py        Clip and classify new road segments
  03_pixel_sample.py         Pixel sampling on the 10 m RADD grid
  04_enrich_covariates.py    Land designation and distance to settlement
  05_pixel_model.py          Main model, Wald tests, predicted probabilities
  06_spatial_sensitivity.py  Moran's I, spatial spline, 0.5° block clustering
  07_wri_drivers.py          WRI drivers of forest loss by road type (Fig. S8)
  08_reverse_causality.py    Before/after detection analysis (Table S6, Fig. S6)
  utils.py                   Shared model, feature and prediction functions
  figures/                   Paper figures (see table below)
data/processed/*.csv         Result tables behind the paper's tables and figures
```

There is no step 02; the numbering is kept to match the analysis history.

## Pipeline

| Script | What it does | Main outputs (`data/processed/`) |
|---|---|---|
| `00_download_tiles.py` | Downloads RADD alerts, JRC TMF (transition map, deforestation and degradation year) and Hansen GFC v1.11 tiles | `data/raw/{radd,tmf,hansen}/` |
| `01_prepare_roads.py` | Clips new roads to the study area and classifies each segment as pioneer, proximate, reopening or connector relative to the pre-2019 network | `roads_new.parquet`, `roads_static.parquet` |
| `03_pixel_sample.py` | Forest mask (Hansen tree cover ≥ 25%, no loss before 2019, TMF moist forest at end-2018), nearest-segment assignment, distance bands, 0.6% uniform sample, 1:2 case–control sample, slope | `pixel_presample.parquet`, `pixel_sample.parquet` |
| `04_enrich_covariates.py` | Strict protected areas (WDPA) and logging concessions; distance to settlement (GHSL), as per-network median | updated pixel parquets, `wdpa_designation_summary.csv` |
| `05_pixel_model.py` | Cluster-robust logistic regression, Wald tests, average adjusted predictions with King & Zeng correction | `pixel_model_*.csv` |
| `06_spatial_sensitivity.py` | Moran's I on network residuals, spatial spline model, 0.5° grid-cell clustering | `spatial_diagnostics.csv`, `pixel_model_coefs_{spline,blockcluster}.csv` |
| `07_wri_drivers.py` | Dominant driver of forest loss around each road type | `wri_driver_*.csv`, Figure S8 |
| `08_reverse_causality.py` | Two-year before/after detection comparison with pre-2019 roads as calendar controls | `reverse_causality_*.csv`, Figure S6 |

### Figures (`figures/analysis/`, PNG + PDF)

| Paper | Script | File |
|---|---|---|
| Figure 1 | `scripts/figures/F01_study_area.py` | `F01_study_area` |
| Figure 2 | `scripts/figures/F02_road_examples.py` | `F02_road_examples` |
| Figure 3 | `scripts/figures/F03_descriptive.py` | `F03_descriptive` |
| Figure 4 | `scripts/figures/F04_probability_distance.py` | `F04_probability_distance` |
| Figure 5 | `scripts/figures/F05_covariates.py` | `F05_covariates` |
| Figure S2 | `scripts/figures/FS2_road_datasets.py` | `FS2_road_datasets` |
| Figure S5 | `scripts/figures/FS5_odds_ratio_distance.py` | `FS5_odds_ratio_distance` |
| Figure S6 | `scripts/08_reverse_causality.py` | `FS6_reverse_causality` |
| Figure S8 | `scripts/07_wri_drivers.py` | `FS8_drivers` |
| Figure 3d–f, Table S7 (tables) | `scripts/figures/time_since_detection.py` | `time_since_detection_*.csv` |

## Reproducing the analysis

Requires [uv](https://docs.astral.sh/uv/) and about 16 GB of disk space for the raw data.
All commands are run from the repository root.

```bash
uv sync
uv run python scripts/00_download_tiles.py
uv run python scripts/01_prepare_roads.py
uv run python scripts/03_pixel_sample.py
uv run python scripts/04_enrich_covariates.py
uv run python scripts/05_pixel_model.py
uv run python scripts/06_spatial_sensitivity.py
uv run python scripts/07_wri_drivers.py
uv run python scripts/08_reverse_causality.py
uv run python scripts/figures/run_all.py
```

`03_pixel_sample.py` has `FREEZE_PIXEL_SAMPLE = True`, which reuses the existing case–control
draw if `pixel_sample.parquet` exists, so that reruns reproduce the published sample.

### Input data

`00_download_tiles.py` downloads RADD (needs your own Global Forest Watch API key, see below),
JRC TMF and Hansen GFC. RADD and TMF are served as "latest" versions; the paper used RADD
tiles downloaded in June–July 2026 and TMF v1 (1982–2025). The Copernicus GLO-30 DEM
(slope) and the WRI Global Drivers Model v1.3 are read directly from their public
cloud-optimised GeoTIFFs. The other inputs must be downloaded manually:

| Folder in `data/raw/` | Dataset | Source |
|---|---|---|
| `roads/` | Congo Basin forest roads 2019-01 to 2023-12 (`forestroads_afr_2019-01_2023-12.shp`) | Slagter et al. (2024), https://doi.org/10.5281/zenodo.13269839 |
| `roads_pre_2019/` | Congo Basin road network with activity status (`Kleinschroth_etal_2019_NatSust_data.shp`) | Kleinschroth et al. (2019), Nature Sustainability |
| `wdpa/` | WDPA July 2026 polygon shapefiles (`WDPA_Jul2026_Public_shp_{0,1,2}`) | https://www.protectedplanet.net |
| `concessions/` | Managed forest concessions v2020 (`gfw_logging_download_v2020.shp`) | Global Forest Watch |
| `ghsl/` | GHS-BUILT-S R2023A, epoch 2020, 100 m, Mollweide tiles R9–R10 / C18–C22 | https://ghsl.jrc.ec.europa.eu |
| `boundaries/` | Natural Earth 1:50m admin-0 countries and lakes (Figure 1 only) | https://www.naturalearthdata.com |

### GFW API key

Downloading RADD alerts requires your own free Global Forest Watch API key
(https://www.globalforestwatch.org). No key is included in this repository. Either set it
as an environment variable:

```bash
export GFW_API_KEY="your-key"
```

or copy `config.example.yaml` to `config.local.yaml` (gitignored) and fill in your key.

## Licence

Code: MIT (see `LICENSE`). The input datasets keep their own licences.

## Citation

See `CITATION.cff`.
