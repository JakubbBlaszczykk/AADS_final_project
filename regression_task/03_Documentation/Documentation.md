# Regression task: predicting building GHG emissions (Seattle)

| Notebook | Content | Section |
|---|---|---|
| [00_EDA.ipynb](../02_Notebooks/00_EDA.ipynb) | Data inspection, scope, leakage review, emission drivers | 1 |
| [01_First_Model_LightGBM.ipynb](../02_Notebooks/01_First_Model_LightGBM.ipynb) | Baseline and first LightGBM model | 2 |
| [02_Model_Comparison.ipynb](../02_Notebooks/02_Model_Comparison.ipynb) | Feature selection and eight algorithms under equal conditions | 3 |
| [03_Final_Model.ipynb](../02_Notebooks/03_Final_Model.ipynb) | Final tuning, hold-out test, error analysis, SHAP | 4 |

**Result in one line:** the final LightGBM model predicts 78 % of unseen buildings within ×2 of their true emissions (RMSLE 0.628), against 41 % for a simple area × use-type rule (RMSLE 1.015).

Python packages: pandas, scikit-learn, lightgbm, xgboost, catboost, shap, matplotlib, seaborn.

## 1. Exploratory Data Analysis

Notebook: [02_Notebooks/00_EDA.ipynb](../02_Notebooks/00_EDA.ipynb). Shared code: [01_SRC/data_prep.py](../01_SRC/data_prep.py). Chart style of all notebooks: [01_SRC/plot_style.py](../01_SRC/plot_style.py).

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
  - *Magnuson Health Sciences Center*: recorded with 170,719 sq ft, but its 2025 report covers 2.3 million sq ft, and emissions jump from about 2,600 t (2017–2022) to 64,889 t.
  - A group of buildings with near-zero emissions (0.1–5 t for 20k–440k sq ft).

### 1.6 Main findings

- **Floor area** is the strongest building attribute (Spearman 0.61 with the log target). Log emissions scale roughly linearly with log area.
- **Use type** moves intensity by about 10×. Lowest are warehouses, self-storage and parking. Highest are supermarkets, restaurants, hospitals and labs.
- **Fuel mix is the strongest driver** (Spearman 0.69 between `uses_gas` and the log target). Gas emits about 9× more CO2e per unit of energy than Seattle's mostly-hydro electricity. Median intensity is 0.16 kgCO2e/sq ft for buildings that use only electricity and 0.89 for buildings with gas and no steam (0.91 for all gas users). Only 44 % of low-rise multifamily buildings use gas, against 71–88 % for other types, which is why they have the lowest intensity (median 0.19). District-steam buildings have the highest median intensity (2.31 vs 0.58).
- **Steam is rare but heavy:** 3 % of buildings use it, but it causes 43 % of all emissions (gas 44 %, electricity 13 %). Without the two largest emitters, both University of Washington sites, it is 18 %. Per unit of energy it emits about 14× more than electricity.
- **Same size, different fuel:** buildings of 45,000–55,000 sq ft emit from 5 to 200 t (middle 90 %). The median is 8 t with only electricity, 57 t with gas and 88 t with steam (8 buildings).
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
  - **RMSLE** (primary): RMSE of `log1p` values. A difference of logarithms is the logarithm of a ratio, so it shows how many times a prediction is too high or too low: 0.66 means typically about 1.9 times;
  - share of buildings predicted within ×2;
  - MAE and median absolute error in tCO2e;
  - R² in tCO2e, shown for completeness only: it is dominated by a few campuses.
  - RMSE in tonnes is not used: on the hold-out set one building (Magnuson Health Sciences Center) makes 99 % of the squared error.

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
- Hold-out R² in tonnes is about 0 for both models. The Magnuson Health Sciences Center (64,889 t) makes up 47 % of the test set's total emissions and is badly under-predicted. Its report does not match its recorded floor area (see 1.5).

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

## 3. Model comparison

Notebook: [02_Notebooks/02_Model_Comparison.ipynb](../02_Notebooks/02_Model_Comparison.ipynb). Models, metrics and search spaces: [01_SRC/models.py](../01_SRC/models.py).

### 3.1 Setup

- **Models:** kNN, decision tree, random forest, AdaBoost, gradient boosting, XGBoost, LightGBM, CatBoost.
- **Same conditions for all:** same training rows, features and 5 folds, `log1p` target inside the pipeline, 60 random search candidates scored by RMSLE.
- **Features:** 16 instead of 23 (`data_prep.build_model_features`).
  - Seven weak features dropped: `parking_share`, `has_parking_use`, `second_use_share`, `n_use_types`, `CouncilDistrictCode`, `Neighborhood`, `NumberofBuildings`. See 3.2.
  - 0 floors treated as missing (7 buildings).
- **Preprocessing inside the pipeline:** LightGBM and CatBoost read categories and missing values directly. The others get median imputation and one-hot encoding, and kNN also gets scaling.
- **Outliers stay in.** Campuses are real buildings, and removing hard rows would only make the scores look better.

Data work that was tested on the training folds and not used, because it did not help (change in RMSLE, lower is better):

| Change | Effect |
|---|---:|
| Expected emissions from the full use mix as a feature | −0.004 |
| Keywords from the building name | 0.000 |
| Zip code | +0.001 |
| Training without implausible energy reports | 0.000 to +0.011 |

### 3.2 Feature selection

Checked on the training part only (notebook 02, section 1.1):

- **Permutation importance in cross-validation:** shuffling any of the seven dropped features raises RMSLE by about 0.002 or less, against 0.60 for `uses_gas`. `Neighborhood` and `CouncilDistrictCode` also repeat the location, which stays in as latitude and longitude.
- **23 against 16 features** (15 folds, 8 random seeds):

| Settings | Features | Training RMSLE | CV RMSLE | Change |
|---|---|---|---|---|
| First model | 23 | 0.431 | 0.658 | |
| First model | without the 7 weak ones | 0.443 | 0.660 | +0.002 |
| First model | 16 final (also 0 floors as missing) | 0.444 | 0.662 | +0.004 |
| Final model | 23 | 0.523 | 0.657 | |
| Final model | without the 7 weak ones | 0.530 | 0.658 | +0.001 |
| Final model | 16 final (also 0 floors as missing) | 0.529 | 0.659 | +0.002 |

- The cost is far below the spread between folds (± 0.04). The gain is a simpler model, not a better score.
- **The lower overfitting comes mostly from the new settings:** they raise the training RMSLE from 0.43 to 0.52 with the same 23 features. Dropping features adds about 0.01.

### 3.3 Results

Tuned models on the 5 tuning folds, then again on 15 fresh folds that were not used for tuning:

| Model | Default RMSLE | Tuned RMSLE | RMSLE on fresh folds | Within ×2 (fresh) | Folds lost to LightGBM |
|---|---|---|---|---|---|
| **LightGBM** | 0.701 | 0.660 | **0.660** | 75 % | – |
| **Gradient boosting** | 0.686 | 0.664 | **0.663** | 75 % | 10 / 15 |
| **XGBoost** | 0.725 | 0.664 | **0.663** | 75 % | 9 / 15 |
| CatBoost | 0.682 | 0.675 | 0.672 | 75 % | 13 / 15 |
| Random forest | 0.705 | 0.696 | 0.695 | 74 % | 15 / 15 |
| AdaBoost | 0.858 | 0.706 | 0.703 | 74 % | 15 / 15 |
| kNN | 0.781 | 0.751 | 0.748 | 71 % | 15 / 15 |
| Decision tree | 0.974 | 0.792 | 0.791 | 69 % | 15 / 15 |
| Baseline (use-type intensity × area) | 1.030 | | | 41 % (tuning folds) | |

"Default" means the library's own defaults, so LightGBM starts lower here than in section 2, where the starting values were set by hand.

- LightGBM, gradient boosting and XGBoost are tied: the differences are far smaller than the spread between folds (± 0.04).
- Tuning helps the weakest defaults most (decision tree, AdaBoost).
- **The models miss the same buildings.** Errors of the four best models correlate at 0.95–0.99, and 18.5 % of buildings are off by more than ×2 in all four. The limit is what the features say about a building, not the algorithm.

## 4. Final model

Notebook: [02_Notebooks/03_Final_Model.ipynb](../02_Notebooks/03_Final_Model.ipynb).

### 4.1 Tuning and choice

- The three tied models got 150 more random candidates each, scored on 10 folds. No model improved by more than 0.001, so tuning has reached its limit.
- They were then compared on 15 folds not used for tuning. Rule: lowest RMSLE, but within 0.01 take the simplest model.

| Model | RMSLE | Train RMSLE | Within ×2 | Fit time (s) |
|---|---|---|---|---|
| **LightGBM** | **0.658 ± 0.042** | 0.529 | 75 % | 0.07 |
| XGBoost | 0.663 ± 0.040 | 0.536 | 75 % | 0.19 |
| Gradient boosting | 0.665 ± 0.042 | 0.497 | 75 % | 0.54 |

**Final model: LightGBM.** Lowest error, reads categories and missing values directly, fastest to train.

### 4.2 Hold-out results

| Model | RMSLE | Within ×2 | MAE (t) | MedAE (t) |
|---|---|---|---|---|
| Baseline | 1.015 | 41 % | 167.6 | 18.8 |
| First LightGBM (23 features) | 0.629 | 77 % | 148.7 | 10.3 |
| **Final LightGBM (16 features)** | **0.628** | **78 %** | **149.6** | **10.6** |

- **How to read the RMSLE:** 0.628 means a typical prediction is about e^0.628 ≈ 1.9 times too high or too low, against 2.8 times for the baseline (1.015). An error of exactly ×2 is ln 2 ≈ 0.69 on this scale.
- About two thirds (65 %) of the mean error in tonnes comes from one building, the Magnuson Health Sciences Center.
- 95 % bootstrap interval: RMSLE 0.56–0.72 (baseline 0.95–1.09), within ×2 75–81 %.
- The final model matches the first one with 7 fewer features and less overfitting (training RMSLE 0.53 instead of 0.43). Other algorithms and more tuning did not lower the error.
- The hold-out split had been used once before, to report the first model and its feature importance. That chart first pointed to the seven weak features; dropping them was then checked on the training folds (3.2). Parameters and the choice of model come from cross-validation only.

### 4.3 Errors

| Group (hold-out) | n | RMSLE | Within ×2 |
|---|---:|---|---|
| Schools | 27 | 0.50 | 74 % |
| Multifamily, low-rise | 199 | 0.51 | 83 % |
| Multifamily, mid-rise | 156 | 0.51 | 85 % |
| Multifamily, high-rise | 27 | 0.63 | 81 % |
| Hospitals | 9 | 0.64 | 78 % |
| Non-residential | 244 | 0.70 | 70 % |
| Universities | 5 | 2.46 | 80 % |

- The university score comes from one building, Magnuson, whose report does not match its recorded area (see 1.5). It alone causes 11 % of the hold-out squared error. Without it the hold-out RMSLE would be 0.592. It stays in the headline score, because dropping a test building after seeing its error would not be fair.
- Very small emitters are over-predicted and very large ones under-predicted: when the features cannot explain an extreme value, the model stays closer to the average.
- Other large misses: a data centre, a large hotel, and gas-connected buildings with very low emissions.

### 4.4 What drives the predictions (SHAP)

Contributions are on the log scale, so they multiply the prediction.

| Feature | Typical effect | Direction |
|---|---|---|
| Uses gas | ×2.05 | on average 1.7 times higher with gas (×1.73), 2.7 times lower without (×0.36); ×2.05 is the average size of both |
| Floor area | ×1.32 | larger building, more emissions |
| Main use type | ×1.20 | laboratories, supermarkets, hotels up; self-storage, warehouses down |
| Area of the largest use | ×1.18 | larger area, more emissions |
| Total area incl. parking | ×1.11 | larger area, more emissions |
| Uses district steam | ×1.07 | rare, but ×2.55 where used |
| Building age | ×1.07 | 1920–1960 slightly up, after 1970 slightly down |

### 4.5 Limits

- The fuel flags come from the energy report itself (see 1.4). In practice they would come from utility or permit records.
- A yes/no flag does not say how much gas a building burns. This is the main missing information: gas users with almost no gas use are over-predicted, those heated mostly by gas are under-predicted.
- SHAP explains the model, not the cause of the emissions.
- `expm1` returns roughly the median building, so sums over many buildings come out too low.
- One city and one year: the model is not tested on other cities or years.
