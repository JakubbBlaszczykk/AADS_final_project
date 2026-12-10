# Plan: predicting SBA 7(a) loan default

## 1. Load and inspect
- Check data types, missing values and duplicates.
- Map each column to its meaning using the SBA data dictionary.
- Look at the value counts of `LoanStatus`.

## 2. Clean and set scope
Document the row count at each step.
- Keep loans approved in FY2010–FY2016.
- Drop the `EXEMPT`, `CANCLD` and `COMMIT` statuses, keeping only closed loans.
- Drop duplicate rows, loans with a term of 0 months and other implausible values.
- Standardise `LoanStatus` (strip spaces).
- Regroup `BusinessAge` into startup / under 2 years / 2–5 years / over 5 years / unknown.
- Cast dates and amounts to proper types.
- Drop leakage columns: `PaidInFullDate`, `ChargeOffDate`, `GrossChargeOffAmount`, `SoldSecMrktInd`.
- Drop ID and admin columns. Keep `BorrName` + `BorrZip` only to build the borrower group key.

## 3. EDA
- Target distribution and default rate by approval year.
- Default rate by term, subprogram, sector, state and business age.
- Loan amount, guaranteed share and interest rate vs. default.
- Fixed vs. variable rate, collateral, revolving line.
- Associations between features (Cramér's V, Spearman correlations).

## 4. Feature engineering
- SBA-guaranteed share = `SBAGuaranteedApproval / GrossApproval`.
- Log of loan amount.
- Term in years, term bins and a long-term (≥ 20 years) flag.
- NAICS grouped to 2-digit sector.
- Rare subprograms merged into "Other".
- Franchise flag (`FranchiseCode` not empty).
- Out-of-state lender (`BankState != ProjectState`).
- Bank features: number of loans per bank, and bank default rate as a target encoding computed inside CV folds.
- Approval month and quarter.
- Days from approval to first disbursement (tested).
- Test alternative transformations and encodings; keep them only if they improve results.

## 5. Baselines
- Always predict the majority class.
- A rule based on the historical default rate per subprogram × term bin.
- Logistic regression on the raw numeric features with scaling only (done: `01_Baseline_model.ipynb`, PR-AUC 0.271 with term, 0.096 without).

## 6. Models
In order:
1. Logistic Regression (with class weights; also an interpretable scorecard)
2. Random Forest
3. CatBoost
4. LightGBM or XGBoost

## 7. Split and tuning
- Random, stratified 80/20 train / hold-out split, grouped by borrower (`StratifiedGroupKFold` or `GroupShuffleSplit`).
- 5-fold stratified group cross-validation on the training set.
- Hyperparameter search with random search or Optuna.
- Handle class imbalance with class weights (`scale_pos_weight` / `class_weight`), not resampling.
- Run every model with and without `TermInMonths` (suspected post-approval update).

## 8. Evaluation
- Optimised metric: PR-AUC (average precision). Select hyperparameters by mean CV PR-AUC.
- Also report:
  - ROC-AUC and Gini;
  - Brier score and calibration curve;
  - log loss.
- Choose the decision threshold on the training CV predictions by expected cost (missed default vs. wrongly rejected good loan).
- At that threshold, report precision, recall and F1, plus recall at a fixed precision.
- Report CV mean ± standard deviation and the final hold-out score.
- Break down errors by loan size, term, subprogram and business age.
- Optional: score closed FY2017–FY2019 loans as a sanity check.

## 9. Interpretation
- Feature importance and SHAP values.
- Which loan terms and business characteristics drive default risk.
- How much the lending bank adds.
- Where the model fails.
