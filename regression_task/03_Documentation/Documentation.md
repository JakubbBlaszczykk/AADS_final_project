# Regression task: predicting building GHG emissions (Seattle)

## 1. Exploratory Data Analysis

Notebook: [02_Notebooks/00_EDA.ipynb](../02_Notebooks/00_EDA.ipynb). Shared code: [01_SRC/data_prep.py](../01_SRC/data_prep.py).

### 1.1 Data and problem

- **Source:** City of Seattle Building Energy Benchmarking, reporting years 2015–2025 (export of 2026-11-29). Covers non-residential and multifamily buildings of 20,000 sq ft or more. One row per building per year, 46 columns.
- **Target:** `TotalGHGEmissions`, in metric tonnes CO2e per year.
- **Question:** can emissions be estimated from building characteristics and known fuel connections (gas, district steam), without metered energy consumption?

### 1.2 Scope and row counts

| Step | Rows | Removed |
|---|---:|---:|
| Raw file (all years) | 38,309 | |
| `DataYear == 2025` | 3,610 | 34,699 |
| Target observed | **3,335** | 275 |

Why one year: the data is a panel. 98.7 % of 2025 buildings also report in 2024, and emissions change little from year to year. Mixing years in a random split would put the same building in train and test.

The 275 rows with a missing target are exactly the non-compliant reports: missing data, flagged errors, default values, plus 7 rows marked "No Issue". After this step every row is "Compliant / No Issue".

### 1.3 Leakage

| Columns | Why they leak | Decision |
|---|---|---|
| `Electricity*`, `NaturalGas*`, `SteamUse`, `SiteEnergyUse*` | Target = 0.0057·elec + 0.0522·gas + 0.0810·steam (tCO2e per MMBtu), R² = 0.99999 | Drop (only binary fuel flags kept, see 1.4) |
| `SiteEUI*`, `SourceEUI*` | Energy divided by floor area | Drop |
| `GHGEmissionsIntensity` | Target × 1000 / `PropertyGFABuildings` | Drop |
| `ComplianceStatus`, `ComplianceIssue` | Outcome of the report review, constant after scoping | Drop |
| `ENERGYSTARScore` | Computed from metered energy against peer buildings | Drop |

Also dropped: identifiers (`OSEBuildingID`, `BuildingName`, `TaxParcelIdentificationNumber`, `Address`), constants (`DataYear`, `City`, `State`, `Demolished`), and `EPAPropertyType` (same as `LargestPropertyUseType` for 96 % of rows).

### 1.4 Fuel connection flags

Two binary features are derived from the energy columns: `uses_gas` (gas use > 0, 2,178 buildings) and `uses_steam` (district steam use > 0, 99 buildings).

- **Assumption:** the city knows which buildings are connected to gas or district steam without the energy report. Possible sources are utility service records (Puget Sound Energy, Enwave), mechanical permits or property records. A fuel connection is a property of the building, not a meter reading. Only the yes/no flag is used. Fuel amounts or shares would rebuild the target.
- **Caveats.** Here the flag comes from the report itself, which is not exactly "has a connection":
  - 7 % of gas users get under 5 % of their energy from gas;
  - the gas flag changes for 213 of 3,562 buildings between 2024 and 2025, 110 of them from electric to gas, which is probably partly reporting noise.

  A register-based flag would be noisier, so scores with these flags are somewhat optimistic.

### 1.5 Target

- Median 31.7 t, mean 160 t, max 113,771 t (UW Seattle campus, 21 % of all emissions in scope). Skew is 42.9 raw and 0.39 after `log1p`, so the model applies `log1p` to the target inside its pipeline and converts predictions back to tonnes.
- Top emitters are campuses (universities, hospitals). They are kept.
- Likely data errors at both ends:
  - *Victory Studios*: intensity 236 kgCO2e/sq ft, about 230× its use type's median.
  - A group of buildings with near-zero emissions (0.1–5 t for 20k–440k sq ft).

### 1.6 Main findings

- **Floor area** is the strongest building attribute (Spearman 0.61 with the log target). Log emissions scale roughly linearly with log area.
- **Use type** moves intensity by about 10×. Lowest are warehouses, self-storage and parking. Highest are supermarkets, restaurants, hospitals and labs.
- **Fuel mix is the strongest driver** (Spearman 0.69 between `uses_gas` and the log target). Gas emits about 9× more CO2e per unit of energy than Seattle's mostly-hydro electricity. Median intensity is 0.16 kgCO2e/sq ft for all-electric buildings and 0.91 for gas users. Only 44 % of low-rise multifamily buildings use gas, against 71–88 % for other types, which is why they have the lowest intensity (median 0.19). District-steam buildings have the highest median intensity (2.31 vs 0.58).
- **Age** is non-monotonic. 1970–1990 buildings have the lowest median intensity (0.19); pre-1950 buildings have the highest (0.9–1.1).
- **Floors:** 3–4 floor buildings are lowest (0.26); 0–2 floor buildings are highest (0.95).
- **Location:** median intensity ranges from 0.20 (North) to 0.75 (Downtown, East). Mostly a proxy for building type and age.
- **ENERGY STAR score:** dropped as leakage (computed from metered energy). For reference, 24 % missing (88 % for universities), Spearman −0.30 with log intensity.

## 2. First model: LightGBM

Notebook: [02_Notebooks/01_First_Model_LightGBM.ipynb](../02_Notebooks/01_First_Model_LightGBM.ipynb)

### 2.1 Setup

- **Model:** `TransformedTargetRegressor(LGBMRegressor, func=log1p, inverse_func=expm1)`. The pipeline takes and returns tonnes. Internally LightGBM is fitted on `log1p(y)`, and the transform is applied separately inside every CV fold.
- **Features:** 23 features (including `uses_gas` and `uses_steam`), 5 of them categorical (native LightGBM categoricals); see `data_prep.build_features`.
- **Split:** 80/20 split stratified by `BuildingType`: 2,668 train and 667 test rows.
- **Model selection:** 5-fold `StratifiedKFold` (by `BuildingType`) on the training set.
- **Tuning:** randomized search, 60 candidates, scored by RMSLE.
- **Metrics** (predictions vs actual values, both in tonnes):
  - **RMSLE** (primary): RMSE of `log1p` values, a relative error;
  - share of buildings predicted within ×2;
  - MAE and median absolute error in tCO2e;
  - R² in tCO2e, shown for completeness only: it is dominated by a few campuses.

### 2.2 Why transform the target

On the same folds with default settings:

| Model | CV RMSLE | CV within ×2 | CV MAE (t) | CV MedAE (t) | CV R² (t) |
|---|---|---|---|---|---|
| LightGBM on raw tonnes | 1.693 | 39 % | 173.8 | 26.8 | −1.74 |
| LightGBM, `log1p` inside the pipeline | 0.682 | 74 % | 98.3 | 12.0 | 0.44 |

Trained on raw tonnes, the squared-error loss is driven by a few campuses (up to 114,000 t), and predictions for ordinary buildings suffer. On the log scale the model learns relative differences, and it is better on every metric, the tonne-based ones included.

One caveat: `expm1` of a log-scale prediction estimates roughly the median, not the mean. Sums of predictions therefore come out below the true total.

### 2.3 Results

| Model | CV RMSLE | CV within ×2 | CV MedAE (t) | Hold-out RMSLE | Hold-out within ×2 | Hold-out MAE (t) | Hold-out MedAE (t) |
|---|---|---|---|---|---|---|---|
| Use-type intensity × area | 1.030 ± 0.034 | 41 % | 18.9 | 1.015 | 41 % | 167.6 | 18.8 |
| LightGBM, default | 0.682 ± 0.022 | 74 % | 12.0 | | | | |
| **LightGBM, tuned** | **0.657 ± 0.021** | **75 %** | **11.8** | **0.629** | **77 %** | **148.7** | **10.3** |

- LightGBM cuts the baseline's RMSLE by about 38 %. Three in four buildings are predicted within ×2, against 41 % for the baseline.
- Hold-out agrees with CV.
- Tuning adds a little over the defaults. Training RMSLE (0.43) is well below CV (0.66), leaving room for more regularisation.
- Hold-out R² in tonnes is about 0 for both models. The Magnuson Health Sciences Center (64,889 t) makes up 47 % of the test set's total emissions and is badly under-predicted.

### 2.4 Error analysis

- By building type (hold-out):
  - best for schools and multifamily (RMSLE 0.50–0.63, within ×2 for 78–85 %);
  - non-residential 0.69 (69 % within ×2);
  - hospitals 0.71 and universities 2.43 (only 9 and 5 buildings).
- **Permutation importance**, in order:
  - `uses_gas` dominates;
  - then floor area of buildings, main use type, area of the largest use, `uses_steam`, total area;
  - building age matters much less once the fuel flags are in;
  - location and several engineered features (`parking_share`, `has_parking_use`, `second_use_share`, `n_use_types`, `CouncilDistrictCode`, `Neighborhood`, `NumberofBuildings`) add nothing.
- **Largest out-of-fold misses:**
  - Over-predictions: buildings flagged as gas users that reported near-zero emissions (mostly 0.3–6 t for 22k–80k sq ft). Either tiny gas use (the flag caveat in 1.4) or incomplete reports.
  - Under-predictions:
    - *Victory Studios* (data error);
    - the UW campus;
    - energy-intensive uses (distribution centres, a hospital pavilion, proton therapy).
