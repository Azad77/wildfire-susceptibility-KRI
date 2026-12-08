# Results summary (generated automatically by notebook 10)

**Explainable Machine Learning for Wildfire Susceptibility Mapping in the Kurdistan Region of Iraq: Integrating Climate, Topographic and Human Drivers with SHAP**

## Fire inventory (MCD64A1 v6.1, KRG border)
- Total burned area 2001–2025: **16,661 km²** (mean 666 km² yr⁻¹; max 2,232 km² in 2020).
- Burnable domain: 44,112 km²; cells burned ≥1× in 2001–2020: 32,174; in 2021–2025: 13,272 (new locations: 6,117).
## Predictors
- 24 candidates → **17 retained** after |r| > 0.8 and VIF > 5 screening: tmax_fs, ppt_annual, slope, dist_road, dist_settlement, dist_cropland, ndvi_spring, frac_tree, pop_density, dist_border, pdsi_fs, northness, eastness, tpi, dist_river, dist_main_road, frac_grass.
## Model performance
Spatial block CV (mean ± SD, 5 outer folds, nested tuning):

| model   | AUC           | Accuracy      | Precision     | Recall        | F1            | Kappa         | Brier         |
|:--------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| LR      | 0.790 ± 0.050 | 0.715 ± 0.044 | 0.716 ± 0.065 | 0.708 ± 0.068 | 0.711 ± 0.057 | 0.428 ± 0.088 | 0.187 ± 0.022 |
| RF      | 0.859 ± 0.023 | 0.774 ± 0.024 | 0.812 ± 0.031 | 0.710 ± 0.052 | 0.757 ± 0.037 | 0.546 ± 0.049 | 0.158 ± 0.012 |
| XGB     | 0.859 ± 0.022 | 0.776 ± 0.024 | 0.801 ± 0.027 | 0.730 ± 0.061 | 0.763 ± 0.039 | 0.550 ± 0.048 | 0.156 ± 0.016 |

Random vs spatial CV AUC:

| model   |   random_CV_AUC |   spatial_CV_AUC |   inflation |
|:--------|----------------:|-----------------:|------------:|
| LR      |           0.805 |            0.79  |       0.015 |
| RF      |           0.968 |            0.859 |       0.109 |
| XGB     |           0.953 |            0.859 |       0.094 |

Temporal hold-out (2021–2025):

| model                                          |   AUC_all_2021_2025 |   AUC_new_locations |
|:-----------------------------------------------|--------------------:|--------------------:|
| LR                                             |               0.709 |               0.701 |
| RF                                             |               0.803 |               0.758 |
| XGB                                            |               0.806 |               0.771 |
| Fire-history baseline (years burned 2001–2020) |               0.702 |             nan     |

Best model: **XGB**.

Sensitivity (natural vegetation only):

| subset                          |   n_sample |   presences |   spatialCV_AUC |   temporal_AUC |   temporal_AUC_full_model |
|:--------------------------------|-----------:|------------:|----------------:|---------------:|--------------------------:|
| natural vegetation (crop < 50%) |      45644 |       19676 |           0.854 |          0.848 |                     0.848 |

## SHAP
Top 10 predictors:

|   rank | label                           | group      |   mean_abs_SHAP |   share_pct | direction            |
|-------:|:--------------------------------|:-----------|----------------:|------------:|:---------------------|
|      1 | Spring NDVI                     | Vegetation |           0.937 |      19.7   | higher → more fire   |
|      2 | Tmax Jun–Sep (°C)               | Climate    |           0.743 |      15.613 | higher → more fire   |
|      3 | Distance to int. border (km)    | Human      |           0.468 |       9.838 | non-monotonic / weak |
|      4 | PDSI Jun–Sep                    | Climate    |           0.382 |       8.02  | non-monotonic / weak |
|      5 | Slope (°)                       | Topography |           0.339 |       7.133 | non-monotonic / weak |
|      6 | Distance to settlement (km)     | Human      |           0.317 |       6.665 | higher → more fire   |
|      7 | Annual precipitation (mm)       | Climate    |           0.278 |       5.833 | non-monotonic / weak |
|      8 | Population density 5 km (log10) | Human      |           0.251 |       5.278 | higher → less fire   |
|      9 | Tree cover fraction             | Vegetation |           0.213 |       4.468 | higher → less fire   |
|     10 | Distance to main road (km)      | Human      |           0.174 |       3.662 | higher → more fire   |

By group:

| group      |   mean_abs_SHAP |   n_predictors |   share_pct |
|:-----------|----------------:|---------------:|------------:|
| Human      |            1.54 |              7 |       32.25 |
| Climate    |            1.4  |              3 |       29.47 |
| Vegetation |            1.3  |              3 |       27.25 |
| Topography |            0.52 |              4 |       11.03 |

## Susceptibility map (natural breaks)
| class     |   area_km2 |   area_pct |   MCD64A1 2021-2025 burned cells (%) |   MCD64A1 2021-2025 burned cells FR |   MCD64A1 2021-2025 new-location cells (%) |   MCD64A1 2021-2025 new-location cells FR |   VIIRS 2021-2025 (%) |   VIIRS 2021-2025 FR |   VIIRS 2012-2025 (%) |   VIIRS 2012-2025 FR |
|:----------|-----------:|-----------:|-------------------------------------:|------------------------------------:|-------------------------------------------:|------------------------------------------:|----------------------:|---------------------:|----------------------:|---------------------:|
| Very low  |   17751    |      40.24 |                                 5.88 |                                0.15 |                                      12.56 |                                      0.31 |                 13.9  |                 0.35 |                 12.44 |                 0.31 |
| Low       |    7610.25 |      17.25 |                                 9.21 |                                0.53 |                                      18.73 |                                      1.09 |                 12.42 |                 0.72 |                  9.5  |                 0.55 |
| Moderate  |    5297    |      12.01 |                                11.44 |                                0.95 |                                      20.09 |                                      1.67 |                 13.72 |                 1.14 |                 12.5  |                 1.04 |
| High      |    5069    |      11.49 |                                17.19 |                                1.5  |                                      21.81 |                                      1.9  |                 21.63 |                 1.88 |                 22.17 |                 1.93 |
| Very high |    8384.75 |      19.01 |                                56.29 |                                2.96 |                                      26.81 |                                      1.41 |                 38.32 |                 2.02 |                 43.38 |                 2.28 |

- High + very high classes cover **30.5%** of burnable land and contain **73.5%** of 2021–2025 MCD64A1 burned cells and **60.0%** of 2021–2025 VIIRS vegetation-fire detections.

By governorate:

| governorate   | Very low     | Low          | Moderate     | High         | Very high    |   Total km² |   High+Very high % |
|:--------------|:-------------|:-------------|:-------------|:-------------|:-------------|------------:|-------------------:|
| Halabja       | 114 (13.2%)  | 149 (17.3%)  | 130 (15.1%)  | 155 (18.0%)  | 314 (36.4%)  |         861 |               54.4 |
| Duhok         | 2551 (23.9%) | 1800 (16.9%) | 1502 (14.1%) | 1522 (14.3%) | 3282 (30.8%) |       10657 |               45.1 |
| Erbil         | 6249 (43.6%) | 2242 (15.6%) | 1520 (10.6%) | 1529 (10.7%) | 2786 (19.4%) |       14325 |               30.1 |
| Sulaymaniyah  | 8838 (48.4%) | 3420 (18.7%) | 2146 (11.7%) | 1862 (10.2%) | 2003 (11.0%) |       18269 |               21.2 |

By dominant land cover:

| landcover   | Very low      | Low          | Moderate     | High         | Very high    |   Total km² |   High+Very high % |
|:------------|:--------------|:-------------|:-------------|:-------------|:-------------|------------:|-------------------:|
| crop        | 2826 (23.0%)  | 1931 (15.7%) | 1554 (12.6%) | 1806 (14.7%) | 4170 (33.9%) |       12288 |               48.6 |
| grass       | 13478 (46.4%) | 5164 (17.8%) | 3453 (11.9%) | 3006 (10.3%) | 3970 (13.7%) |       29071 |               24   |
| tree        | 1150 (49.1%)  | 460 (19.6%)  | 260 (11.1%)  | 239 (10.2%)  | 235 (10.0%)  |        2343 |               20.2 |
| water       | 12 (41.4%)    | 8 (30.6%)    | 4 (14.4%)    | 4 (12.6%)    | 0 (0.9%)     |          28 |               13.5 |
| built       | 46 (68.4%)    | 8 (12.6%)    | 6 (8.9%)     | 5 (7.4%)     | 2 (2.6%)     |          67 |               10   |
| shrub       | 2 (17.5%)     | 6 (40.4%)    | 5 (33.3%)    | 0 (1.8%)     | 1 (7.0%)     |          14 |                8.8 |
| bare        | 237 (78.7%)   | 32 (10.8%)   | 16 (5.4%)    | 9 (2.9%)     | 7 (2.2%)     |         301 |                5.1 |
