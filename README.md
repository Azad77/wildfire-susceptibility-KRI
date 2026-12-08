# Wildfire susceptibility mapping in the Kurdistan Region of Iraq (explainable machine learning)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24966619.svg)](https://doi.org/10.5281/zenodo.24966619)

Code, analysis-ready data and results for the manuscript

> Rasul A, Gaznayee HAA, Rasul KMA, Khatab M. *Explainable machine learning for wildfire susceptibility mapping in the Kurdistan Region of Iraq: integrating climatic, vegetation, topographic and human drivers with SHAP.* Submitted to *Environmental Monitoring and Assessment*.

Department of Forestry, College of Agricultural Engineering Sciences, Salahaddin University-Erbil, Kurdistan Region, Iraq. Contact: Azad Rasul (azad.rasul@soran.edu.iq).

Archived on Zenodo: version 1.0.0, https://doi.org/10.5281/zenodo.24966619 (all versions: https://doi.org/10.5281/zenodo.24966618). Please cite it together with the article.

## What is in this repository

| Folder / file | Contents |
|---|---|
| `01_…12_*.ipynb` | The twelve notebooks, run in order, with their saved outputs |
| `src/wfs.py` | Shared settings: paths, 500 m grid, random seed (42), predictor list, helper functions |
| `run_all.py` | Runs all notebooks in order (`python run_all.py` or `python run_all.py 8 10`) |
| `environment_tf.yml`, `environment_geo.yml` | Exported conda environments actually used (notebooks 02–12: `tf`, Python 3.11; notebook 01: `geo`, Python 3.12) |
| `environment.yml` | Minimal, platform-independent environment (`krg-wildfire`) |
| `data/boundary/` | KRG border (`Kurdistan_Border.shp`, 46,781 km²) and governorates (`Kurdistan_4Provinces.shp`), EPSG:32638 |
| `data/interim/` | Analysis-ready inputs: `grid_table.parquet` (all predictors and fire labels for every 500 m cell), `training_sample.parquet` (64,348 presence/absence cells with spatial blocks), `grid_predictions.parquet`, `selected_features.json`, final hyper-parameters, the final XGBoost model (`model_XGB.joblib`), masks and lookups |
| `outputs/rasters/` | Fire-probability rasters (LR, RF, XGBoost) and the five-class susceptibility maps (natural breaks, quantiles); GeoTIFF, 500 m, EPSG:32638 |
| `outputs/tables/` | All result tables (CSV) |
| `outputs/figures/` | All figures (PNG, 300 dpi) |
| `outputs/RESULTS_SUMMARY.md` | Key numbers reported in the manuscript |

Raw source data (`data/raw/`) are **not** redistributed. They are open and are downloaded automatically by the notebooks (no account needed). Large intermediate predictor rasters and the random-forest model (≈ 470 MB) are also not included; notebooks 03–08 recreate them.

## Set up

```bash
conda env create -f environment_tf.yml      # or: conda env create -f environment.yml
conda activate tf                            # or: conda activate krg-wildfire
jupyter lab
```

Start Jupyter from the repository folder; each notebook imports `src/wfs.py` from the current folder. An internet connection is needed for the downloads.

## Notebooks

| # | Notebook | What it does | Main outputs |
|---|---|---|---|
| 01 | `01_study_area_and_grid` | KRG border → 500 m / 100 m UTM 38N grids, governorate raster | `data/interim/krg_mask_*.tif` |
| 02 | `02_fire_inventory_MCD64A1` | 300 monthly MCD64A1 v6.1 granules (2001–2025) → annual burned layers, fire history; check against an earlier GEE series | `02_*.csv` |
| 03 | `03_predictors_topography` | Copernicus DEM GLO-30 → slope, northness, eastness, TPI, roughness, TWI | `topo_500m.tif` |
| 04 | `04_predictors_climate` | TerraClimate 2001–2020 climatologies (Tmax, VPD, PDSI, wind for Jun–Sep; precipitation, water deficit) | `climate_500m.tif` |
| 05 | `05_predictors_vegetation_landcover` | MOD13Q1 spring NDVI; ESA WorldCover fractions; burnable domain | `vegetation_landcover_500m.tif`, `domain_500m.tif` |
| 06 | `06_predictors_human` | OSM roads, settlements, rivers; distance to cropland and to the international border; GHS-POP population | `human_500m.tif` |
| 07 | `07_sampling_and_collinearity` | Presence/absence sample (2001–2020), collinearity screening (\|r\| > 0.8, VIF > 5), 20 km spatial blocks | `training_sample.parquet`, `07_predictor_screening.csv` |
| 08 | `08_models_and_validation` | LR vs RF vs XGBoost: nested spatial block CV, random CV, temporal hold-out 2021–2025, natural-vegetation sensitivity | `08_*.csv`, probability rasters |
| 09 | `09_SHAP_explainability` | SHAP importance, groups, dependence and zero crossings, interactions, local explanations | `09_*.csv`, `09_*.png` |
| 10 | `10_susceptibility_map_and_validation` | Five-class map, MCD64A1 2021–2025 and VIIRS validation (frequency ratio), areas by governorate and land cover, Fig. 1 | `outputs/rasters/*.tif`, `10_*.csv`, `RESULTS_SUMMARY.md` |
| 11 | `11_revision_sensitivity` | Population-epoch and tree-cover-product sensitivity; grassland diagnostics | `11_*.csv` |
| 12 | `12_manuscript_figures_and_references` | Workflow figure; exports Figs 1–10 as 300 dpi TIFF; DOI check of the manuscript reference list (needs the manuscript .docx, not included) | `manuscript/figures_300dpi/` |

## Key design decisions

1. Study area: official KRG border; burnable domain = 500 m cells with ≥ 50 % burnable WorldCover 2021 cover (176,448 cells, 44,112 km²).
2. Fire inventory: MCD64A1 Collection 6.1, tile h21v05, from Microsoft Planetary Computer; six granules missing there are read from the UMD distribution server (public login).
3. No leakage: climate and NDVI climatologies, presences and absences use 2001–2020 only; 2021–2025 burns are used only for validation.
4. Absences: never burned in 2001–2020 and ≥ 1 km from any 2001–2020 burn; balanced 1:1, seed 42.
5. Validation: nested spatial block CV (20 km blocks, 5 outer folds, 4 inner folds); random CV only to show inflation; temporal hold-out 2021–2025 against a fire-history baseline; VIIRS 375 m active fires as an independent check.

## Data sources (open)

MODIS MCD64A1 v6.1 (Giglio et al. 2018, 2021) · MODIS MOD13Q1 v6.1 (Didan 2021) · TerraClimate (Abatzoglou et al. 2018) · Copernicus DEM GLO-30 (ESA 2022) · ESA WorldCover 2021 v200 (Zanaga et al. 2022) · GHS-POP R2023A (Schiavina et al. 2023) · VIIRS S-NPP 375 m active fires via NASA FIRMS (Schroeder et al. 2014) · OpenStreetMap contributors, Geofabrik extract for Iraq (ODbL) · Natural Earth 1:10m admin-0 v5.1.1 · Hansen et al. (2013) and Esri 10 m land cover (Karra et al. 2021) for sensitivity tests only.

## Limitations

MCD64A1 (500 m) misses small fires; WorldCover labels much open oak woodland as grassland; OSM roads and settlements are a 2026 snapshot of Iraqi OSM only; climate predictors are 4 km climatologies; burned area includes crop-residue fires (see the natural-vegetation sensitivity run). Predicted values are relative susceptibility, not calibrated probabilities.

## Licence

Code: MIT (see `LICENSE`). Data and results in `data/` and `outputs/`: CC BY 4.0, subject to the licences of the underlying source data.

## Use of AI tools

The large language model Claude (Anthropic) helped write the analysis code. The authors ran and checked all code and are responsible for it.
