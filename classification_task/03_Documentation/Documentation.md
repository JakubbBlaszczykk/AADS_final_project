# Classification task: predicting SBA 7(a) loan default

## Contents

| Notebook | Content | Status |
|---|---|---|
| [00_EDA.ipynb](../02_Notebooks/00_EDA.ipynb) | Data inspection, scope, leakage review, default drivers | done (section 1) |
| [01_Baseline_model.ipynb](../02_Notebooks/01_Baseline_model.ipynb) | Logistic regression on raw numeric features, scaling only | done (section 2) |
| Cleaning, feature engineering, models, final evaluation | Steps 2 and 4–9 of the [plan](Plan.md) | to do |

## 1. Exploratory Data Analysis

Notebook: [02_Notebooks/00_EDA.ipynb](../02_Notebooks/00_EDA.ipynb)

### 1.1 Data and problem

- **Source:** U.S. Small Business Administration, 7(a) FOIA data, `00_Data/raw/FOIA_7a_FY2010_FY2019_asof_260930.csv` (as of 2026-09-30). One row per loan made by a private lender and partly guaranteed by the SBA.
- **Raw file:** 545,751 loans approved FY2010–FY2019, 42 columns.
- **Task:** binary classification. `default = 1` if `LoanStatus == "CHGOFF"` (charged off), `0` if `LoanStatus == "P I F"` (paid in full; the raw value contains spaces).
- **Business question:** can default be predicted at the moment of approval, from information the lender already has?

### 1.2 Scope and row counts

| Step | Rows | Removed |
|---|---:|---:|
| Raw file | 545,751 | |
| Approved FY2010–FY2016 | 371,060 | 174,691 |
| Keep closed loans only (`P I F`, `CHGOFF`) | 309,234 | 61,826 (48,042 `CANCLD`, 13,784 `EXEMPT`) |
| Drop fully identical rows | 308,994 | 240 |
| Drop `TermInMonths == 0` | **308,819** | 175 |

Why FY2017–FY2019 are excluded: the share of loans still being repaid (`EXEMPT`) is 1–7 % for FY2010–FY2016 but 13 %, 19 % and 25 % for FY2017, FY2018 and FY2019. The closed loans of those later years over-represent early defaults and early payoffs. Their default rates (9.2–10.3 %) sit above the in-scope years (6.2–7.9 %, plus 9.3 % for FY2010).

`LoanStatus` values: `P I F` (paid in full), `CHGOFF` (charged off), `EXEMPT` (status withheld, in practice still being repaid), `CANCLD` (cancelled, never disbursed), `COMMIT` (committed, not disbursed). Only the first two have an outcome.

### 1.3 Target distribution

| Class | Loans | Share |
|---|---:|---:|
| 0, paid in full | 286,399 | 92.7 % |
| 1, default | 22,420 | **7.3 %** |

Imbalance is about 1 : 12.8. Predicting "no default" for every loan already reaches 92.7 % accuracy, so accuracy is not a useful metric. The PR-AUC of a model with no skill equals the base rate, 0.073.

### 1.4 Data quality

- **Constant columns:** `AsOfDate`, `Program` (always `7A`).
- **Duplicates:** 1,136 fully identical rows in the raw file (240 in scope). The extract has no loan ID, so a duplicate export cannot be told apart from two identical loans; they are dropped so the data stays one row per loan.
- **Missing values are mostly structural:**
  - `ChargeOffDate` is filled only for `CHGOFF` loans and `PaidInFullDate` only for `P I F` loans.
  - `FirstDisbursementDate` is empty for cancelled and committed loans.
  - `FranchiseCode` is 91 % empty, meaning "not a franchise".
  - `BankNCUANumber` is filled only for credit unions.
  - `SoldSecMrktInd` is either `Y` or empty.
  - Only `BusinessAge` (0.1 % missing in scope, plus 7 % `Unanswered`) and `BusinessType` (21 loans) have real gaps.
- **Implausible values in scope:**
  - 175 loans with a term of 0 months (dropped).
  - 3 loans with a term over 360 months.
  - 2 loans with a 0 % interest rate.
  - 418 loans whose first disbursement is dated before approval (negative lag).
  - 46,456 loans with `JobsSupported == 0`.
  - No negative amounts, and no guaranteed amount larger than the loan.

### 1.5 Leakage

| Column | Finding | Action |
|---|---|---|
| `PaidInFullDate`, `ChargeOffDate` | filled for exactly one class each | drop |
| `GrossChargeOffAmount` | > 0 for 99.97 % of defaults, 0 for all payoffs | drop |
| `SoldSecMrktInd` | decided after approval; 9.7 % default if sold vs 6.5 % if not | drop |
| `BorrState` ≠ `ProjectState` | 61 % default, 658 loans; the borrower address is probably updated during collection | do not use |
| **`TermInMonths`** | **suspected post-approval update (see below)** | **decision needed** |

**`TermInMonths` looks updated after approval.** SBA loans are approved with standard maturities (12, 24, 36, 48, 60, 72, 84, 96, 120, 180, 240, 300 months).

| Status | Share with a non-standard term |
|---|---:|
| `CANCLD` (never disbursed, so the term is still the approval value) | about 10 % |
| `P I F` | about 16 % |
| `CHGOFF` | about 90 % (2, 3, 7, 43, 52, 59 … months) |

Loans with a standard term default at **0.75 %**; loans with a non-standard term default at 31.7 %. About 92 % of all defaults carry a non-standard term. The irregular term is not the number of months to charge-off (Spearman ≈ −0.2), so it is not a simple copy of the outcome. It is more likely that loan modifications or charge-off processing rewrite the maturity.

Consequences:

- The term gradient in the plan (18.9 % default for terms up to 5 years vs 1.8 % above 20 years) mostly comes from these rewritten terms. Among standard-term loans the default rates are 2.4 %, 0.4 %, 0.3 % and 0.04 % across the same bins.
- Term has the strongest raw association with default (Cramér's V 0.24 for term bins against ≤ 0.09 for every other feature). A model that uses it will look much better than it would be at approval time.

**Recommendation:** train and report every model **with and without `TermInMonths`**. Never derive a "non-standard term" feature. If term is kept, use coarse bins aligned with the standard maturities, and state the caveat in the evaluation.

### 1.6 Default drivers (in-scope sample, base rate 7.3 %)

**Subprogram (`ProcessingMethod`, 21 levels, 9 with fewer than 1,000 loans)**

| Subprograms | Default rate |
|---|---:|
| Community Express | 20.2 % |
| Community Advantage | 14.5 % |
| Patriot Express | 13.4 % |
| Export Express, Gulf Opportunity | about 10.5 % |
| Small Loan Advantage, 7a General | 8.7–9.7 % |
| SBA Express (51 % of loans), Preferred Lenders (25 %) | 6.4 %, 6.2 % |
| CAPLines and EWCP loans | 0.5–5 % |

Rare levels should be merged into "Other".

**Industry (NAICS: 1,221 codes, 24 two-digit codes, 20 sectors)**

| Sector | Default rate |
|---|---:|
| Arts & recreation | 9.3 % |
| Accommodation & food | 8.7 % |
| Retail | 8.6 % |
| Wholesale | 8.3 % |
| Health care | 5.0 % |
| Real estate | 4.6 % |
| Finance & insurance | 4.0 % |

**State (57 states/territories):** the highest default rates are FL 10.1 %, MS 9.7 %, LA 9.4 %, IL 9.3 % and TX 9.2 %. The lowest are ND 3.4 %, ID 4.2 % and MT 4.3 %.

**Business age (regrouped)**

| Group | Default rate |
|---|---:|
| Startup | 9.1 % |
| Under 2 years | 8.5 % |
| 2–5 years | 7.9 % |
| Over 5 years | 6.0 % |
| Unknown | 8.5 % |

The overlapping labels from newer form versions are nearly absent in scope (`Existing or more than 2 years old`: 23 loans; `Change of Ownership`: 0), so the plan's five groups work. Missing `BusinessAge` (416 loans) defaults at 27 %, so missingness is informative.

**Interest rate** has the clearest numeric gradient: 3.2 % default in the lowest decile (≤ 4.75 %) and 10 % in the top deciles (> 7.3 %). There is a visible step at 6 %, where prime-based Express loans cluster.

**Loan amount:** small loans default more (9.9 % for ≤ $15k against 5.5 % for > $900k), but the curve is not monotonic in between. The medians are identical ($100k) for both classes.

**Guarantee share** is mostly fixed by programme rules (50 % Express, 75 % standard, 85–90 % small-loan and community programmes). Loans with 75–85 % guarantee default at 11.4 % against 6.5 % for ≤ 75 %. Much of this overlaps with subprogram.

**Loan features**

| Feature | Default rate |
|---|---|
| Interest rate type | 5.1 % fixed vs 7.8 % variable |
| Collateral | 6.5 % with vs 9.2 % without |
| Revolving line | 6.8 % yes vs 7.5 % no (weak) |
| Business type | 4.3 % partnership, 7.2 % corporation, 7.9 % individual |

**Other candidate features**

| Feature | Default rate |
|---|---|
| Franchise | 8.9 % vs 7.1 % for non-franchise |
| Lender in another state than the project | 7.9 % vs 6.3 % in-state |
| Credit union lender | 6.6 % vs 7.3 % |
| Days from approval to first disbursement | lower for longer lags (5.0 % in the top decile vs 8.5 % for same-day); worth testing |
| Approval quarter or month | 7.1–7.5 %, no signal |
| `JobsSupported` | flat, no signal |

**Lenders:**
- 2,564 lenders; the top 10 hold 40 % of loans, and 1,311 lenders have fewer than 10 loans.
- Among the 190 lenders with at least 200 loans, the default rate ranges from 2.4 % (10th percentile) to 11.3 % (90th percentile), with outliers up to 48 % (e.g. VelocitySBA 20.6 % on 4,935 loans).
- The lender is likely a strong feature, but it needs target encoding fitted inside CV folds, or CatBoost.

### 1.7 Repeat borrowers and cardinality

- 266,913 distinct borrowers (name + ZIP). **24.5 % of loans** belong to borrowers with more than one loan.
- For 96.7 % of those borrowers, all loans have the same outcome. A random split would leak the borrower's outcome from train to test, which confirms that the split must be **grouped by borrower**.
- Repeat-borrower loans default less often (5.8 % vs 7.7 %).
- High-cardinality columns, as number of levels (levels with fewer than 30 loans):

  | Column | Levels | Levels with < 30 loans |
  |---|---:|---:|
  | `BankName` | 2,564 | 1,826 |
  | `NaicsCode` | 1,221 | 551 |
  | `ProjectCounty` | 1,855 | 999 |
  | `BorrZip` | 21,482 | 18,187 |
  | `BorrCity` | 22,062 | 19,934 |

  `BorrZip` and `BorrCity` are too sparse to use directly. `SBADistrictOffice` (67) and `CongressionalDistrict` (54) are manageable.

### 1.8 Associations

- **Cramér's V with default:**

  | Feature | Cramér's V |
  |---|---:|
  | Term bin | 0.24 |
  | Subprogram | 0.09 |
  | State | 0.05 |
  | Business age | 0.05 |
  | Sector | 0.05 |
  | Collateral | 0.05 |
  | Interest rate type | 0.04 |

  Apart from term, every single feature is weak on its own, so the model will need to combine many of them.
- **Spearman with default:** term −0.25, interest rate +0.09, guarantee share +0.05, disbursement lag −0.04, log amount −0.03.
- Subprogram is strongly associated with guarantee share, rate type and term (programme rules), so expect redundancy between them.

### 1.9 Implications for the next steps

1. **Cleaning** (next notebook, not created yet):
   - apply the scope funnel in 1.2;
   - strip spaces from `LoanStatus`;
   - regroup `BusinessAge` into five groups and keep missing as `unknown`;
   - treat the 418 negative disbursement lags as missing.
2. **Drop:**
   - constant columns and IDs: `AsOfDate`, `Program`, `LocationID`, `BorrName`, `BorrStreet`, `BankStreet`;
   - leakage: `PaidInFullDate`, `ChargeOffDate`, `GrossChargeOffAmount`, `SoldSecMrktInd`;
   - the `BorrState` mismatch.
   - Keep `BorrName` and `BorrZip` only to build the borrower group key for the split.
3. **Features to build:**
   - guarantee share;
   - log amount;
   - 2-digit sector;
   - subprogram with rare levels merged into "Other";
   - franchise flag;
   - out-of-state lender;
   - lender size and lender target encoding inside CV folds;
   - disbursement lag (tested).
4. **Decision needed: `TermInMonths`.** Run ablations with and without it (see 1.5).
5. **Evaluation:** use PR-AUC (base rate 0.073) and a grouped, stratified split by borrower, as planned.

## 2. Baseline: logistic regression

Notebook: [02_Notebooks/01_Baseline_model.ipynb](../02_Notebooks/01_Baseline_model.ipynb)

### 2.1 Setup

A deliberately simple reference model that every later model has to beat.

- **Data:** the raw file with only the scope filter that defines the target (FY2010–FY2016, `P I F` or `CHGOFF`): 309,234 loans, 7.29 % default. No deduplication, no other cleaning, no feature engineering, so the row count is 415 higher than the cleaned count in 1.2.
- **Features:** the five numeric approval-time columns as they are: `GrossApproval`, `SBAGuaranteedApproval`, `InitialInterestRate`, `TermInMonths`, `JobsSupported`. None has missing values. No categorical features.
- **Preprocessing:** `StandardScaler` only.
- **Model:** `LogisticRegression(class_weight="balanced")`, default regularisation (C = 1).
- **Split:** stratified 80/20 hold-out grouped by borrower (`BorrName` + `BorrZip`; first fold of a 5-fold `StratifiedGroupKFold`, seed 42). Train 247,366 loans (7.32 % default), test 61,868 (7.18 %). 5-fold stratified group CV on the training part.
- **Variants:** with and without `TermInMonths` (see 1.5), and a majority-class dummy as the no-skill reference.

### 2.2 Results

| Model | CV PR-AUC | CV ROC-AUC | Hold-out PR-AUC | Hold-out ROC-AUC | Gini | Brier | Log loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dummy (prior) | 0.073 ± 0.001 | 0.500 | 0.072 | 0.500 | 0.000 | 0.067 | 0.258 |
| LogReg, all 5 numeric | 0.269 ± 0.006 | 0.798 ± 0.004 | **0.271** | 0.802 | 0.605 | 0.196 | 0.577 |
| LogReg, without `TermInMonths` | 0.096 ± 0.001 | 0.598 ± 0.005 | **0.096** | 0.604 | 0.208 | 0.244 | 0.681 |

At the untuned 0.5 threshold, on the hold-out set:

| Model | Default precision | Default recall | Default F1 | Accuracy |
|---|---:|---:|---:|---:|
| LogReg, all 5 numeric | 0.160 | 0.765 | 0.264 | 0.694 |
| LogReg, without `TermInMonths` | 0.094 | 0.456 | 0.156 | 0.647 |

Standardised coefficients (change in log-odds per standard deviation):

| Feature | With term | Without term |
|---|---:|---:|
| `SBAGuaranteedApproval` | +2.95 | +1.06 |
| `GrossApproval` | −2.31 | −1.11 |
| `TermInMonths` | −1.47 | |
| `InitialInterestRate` | +0.21 | +0.28 |
| `JobsSupported` | −0.07 | +0.03 |

### 2.3 Findings

- **The term carries most of the signal.** Removing `TermInMonths` cuts PR-AUC from 0.271 to 0.096 and ROC-AUC from 0.80 to 0.60. This agrees with the leakage concern in 1.5: the "with term" score should not be read as approval-time performance.
- **Without the term, raw numeric features are weak:** PR-AUC 0.096 against 0.072 for no skill. The honest baseline to beat is therefore about **0.10 PR-AUC**, and the categorical drivers from 1.6 (subprogram, sector, state, business age, collateral, rate type, lender) are needed.
- **CV and hold-out agree** within one standard deviation, and the fold-to-fold spread is small, so the grouped split behaves as intended.
- **The amount coefficients are collinear.** `GrossApproval` and `SBAGuaranteedApproval` get large coefficients of opposite sign; together they act as the guarantee share (higher share, higher risk, as in 1.6). Use the engineered share instead of both raw amounts.
- **Probabilities are not calibrated.** Balanced class weights push predictions upwards, so Brier score and log loss are worse than the dummy. Calibrate, or drop the weights, before reporting probability metrics or choosing a cost-based threshold.

### 2.4 Next steps

1. Cleaning notebook following 1.9 (scope funnel, deduplication, `TermInMonths == 0`, `BusinessAge` regrouping).
2. Add the categorical features and engineered features from 1.9 to the logistic regression, keeping both term variants.
3. Tree-based models (Random Forest, CatBoost, LightGBM) as in the plan.
