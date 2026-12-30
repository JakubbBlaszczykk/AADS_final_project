"""Loading, scoping, and feature preparation for the Seattle building GHG regression task.

Shared by the notebooks so that every notebook works on exactly the same rows and columns.
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW_FILE = "Building_Energy_Benchmarking_Data,_2015-Present_20261129.csv"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

TARGET = "TotalGHGEmissions"  # metric tonnes CO2e per year
YEAR = 2025

# ---------------------------------------------------------------------------
# Column groups
# ---------------------------------------------------------------------------
# Identifiers and free text: no predictive meaning, would only let the model memorise rows.
ID_COLS = ["OSEBuildingID", "BuildingName", "TaxParcelIdentificationNumber", "Address"]

# Constant in the 2025 scope (one city, one state, one year, nothing demolished).
CONSTANT_COLS = ["DataYear", "City", "State", "Demolished"]

# Measured energy use. TotalGHGEmissions is a linear combination of
# Electricity(kBtu), NaturalGas(kBtu) and SteamUse(kBtu)
# and every EUI column is energy / floor area, so all of them leak the target.
# Exception: two binary fuel flags (uses gas, uses district steam) are derived from the gas
# and steam columns in build_features. Assumption: the city knows which buildings have a gas
# or steam connection from utility, permit or property records. Amounts and shares of each
# fuel are never used, because they would rebuild the target.
ENERGY_LEAK_COLS = [
    "SiteEUIWN(kBtu/sf)", "SiteEUI(kBtu/sf)", "SiteEnergyUse(kBtu)", "SiteEnergyUseWN(kBtu)",
    "SourceEUIWN(kBtu/sf)", "SourceEUI(kBtu/sf)",
    "Electricity(kWh)", "Electricity(kBtu)", "SteamUse(kBtu)",
    "NaturalGas(therms)", "NaturalGas(kBtu)",
]

# GHGEmissionsIntensity = TotalGHGEmissions / PropertyGFABuildings (x 1000): a rescaled target.
TARGET_LEAK_COLS = ["GHGEmissionsIntensity"]

# Outcome of the city's review of the energy report: only known after reporting.
# After dropping rows with a missing target, every remaining row is "Compliant / No Issue".
COMPLIANCE_COLS = ["ComplianceStatus", "ComplianceIssue"]

# ENERGY STAR score is computed by Portfolio Manager from the building's metered energy
# compared with similar buildings, so it also carries information from the energy bills.
ENERGYSTAR_COLS = ["ENERGYSTARScore"]

# Redundant with LargestPropertyUseType (equal for 96 % of rows).
REDUNDANT_COLS = ["EPAPropertyType"]


def load_raw(path=None):
    """Read the raw CSV (all years). Numbers use thousands separators."""
    path = Path(path) if path else DATA_DIR / RAW_FILE
    return pd.read_csv(path, thousands=",", low_memory=False)


def scope(df, year=YEAR, verbose=True):
    """Keep one reporting year and rows with an observed target. Returns (df, row_log)."""
    log = [("Raw file (all years)", len(df))]
    df = df[df["DataYear"] == year].copy()
    log.append((f"DataYear == {year}", len(df)))
    df = df[df[TARGET].notna()].copy()
    log.append(("Target observed", len(df)))
    df = df[df[TARGET] > 0].copy()
    log.append(("Target > 0", len(df)))
    log = pd.DataFrame(log, columns=["step", "rows"])
    log["removed"] = (-log["rows"].diff()).fillna(0).astype(int)
    if verbose:
        print(log.to_string(index=False))
    return df.reset_index(drop=True), log


def _clean_use_type(s):
    s = s.astype("string").str.strip()
    return s.mask(s.isin(["NA", "", "nan"]))


def build_features(df, rare_min=10):
    """Turn the scoped frame into model features (no target, no leakage columns).

    Returns X (DataFrame) and the list of categorical column names.
    Everything here is row-wise or uses only fixed constants, so it is safe to run
    before the train/test split. Rare-category grouping uses counts, which is a mild
    form of whole-data information; `rare_min` is small and does not use the target.
    """
    d = df.copy()
    for c in ["LargestPropertyUseType", "SecondLargestPropertyUseType", "ThirdLargestPropertyUseType"]:
        d[c] = _clean_use_type(d[c])

    X = pd.DataFrame(index=d.index)

    # --- Size ---
    X["log_GFATotal"] = np.log1p(d["PropertyGFATotal"])
    X["log_GFABuildings"] = np.log1p(d["PropertyGFABuildings"])
    X["parking_share"] = d["PropertyGFAParking"] / d["PropertyGFATotal"]
    X["log_LargestUseGFA"] = np.log1p(d["LargestPropertyUseTypeGFA"])
    X["largest_use_share"] = (d["LargestPropertyUseTypeGFA"] / d["PropertyGFABuildings"]).clip(upper=2)
    X["second_use_share"] = (d["SecondLargestPropertyUseTypeGFA"].fillna(0) / d["PropertyGFABuildings"]).clip(upper=2)
    X["third_use_share"] = (d["ThirdLargestPropertyUseTypeGFA"].fillna(0) / d["PropertyGFABuildings"]).clip(upper=2)
    X["n_use_types"] = d[["LargestPropertyUseType", "SecondLargestPropertyUseType",
                          "ThirdLargestPropertyUseType"]].notna().sum(axis=1)
    X["selfreport_gfa_ratio"] = (d["SelfReportGFATotal"] / d["PropertyGFATotal"]).clip(upper=5)

    # --- Shape and age ---
    X["NumberofFloors"] = d["NumberofFloors"]
    X["NumberofBuildings"] = d["NumberofBuildings"]
    X["building_age"] = YEAR - d["YearBuilt"]
    X["gfa_per_floor_log"] = np.log1p(d["PropertyGFABuildings"] / d["NumberofFloors"].clip(lower=1))

    # --- Location ---
    X["Latitude"] = d["Latitude"]
    X["Longitude"] = d["Longitude"]
    X["Neighborhood"] = d["Neighborhood"].str.upper().str.strip()
    X["CouncilDistrictCode"] = d["CouncilDistrictCode"].astype(str)

    # --- Use type ---
    X["BuildingType"] = d["BuildingType"]
    X["LargestPropertyUseType"] = d["LargestPropertyUseType"].fillna("Missing")
    X["SecondLargestPropertyUseType"] = d["SecondLargestPropertyUseType"].fillna("None")
    X["has_parking_use"] = (
        d[["SecondLargestPropertyUseType", "ThirdLargestPropertyUseType"]].eq("Parking").any(axis=1)
    ).astype(int)

    # --- Fuel connections (binary flags only; see the note at ENERGY_LEAK_COLS) ---
    # Missing gas / steam values mean the building reported no such meter.
    X["uses_gas"] = (d["NaturalGas(kBtu)"].fillna(0) > 0).astype(int)
    X["uses_steam"] = (d["SteamUse(kBtu)"].fillna(0) > 0).astype(int)

    cat_cols = ["Neighborhood", "CouncilDistrictCode", "BuildingType",
                "LargestPropertyUseType", "SecondLargestPropertyUseType"]
    for c in ["LargestPropertyUseType", "SecondLargestPropertyUseType"]:
        counts = X[c].value_counts()
        X[c] = X[c].where(X[c].map(counts) >= rare_min, "Other")
    for c in cat_cols:
        X[c] = X[c].astype("category")
    return X, cat_cols


# Features of the first model with almost no effect: without them cross-validated RMSLE is 0.001-0.002
# higher, far below the spread between folds (02_Model_Comparison, section 1.1, training part only).
WEAK_COLS = ["parking_share", "has_parking_use", "second_use_share", "n_use_types",
             "CouncilDistrictCode", "Neighborhood", "NumberofBuildings"]


def build_model_features(df, rare_min=10):
    """Final feature set: `build_features` without the weak columns and with impossible zeros cleaned.

    A building cannot have 0 floors, so those rows get a missing floor count (and a missing
    floor plate, which is derived from it). Returns X and the list of categorical column names.
    """
    X, cat_cols = build_features(df, rare_min=rare_min)
    no_floors = X["NumberofFloors"] <= 0
    X["NumberofFloors"] = X["NumberofFloors"].astype(float).mask(no_floors)
    X["gfa_per_floor_log"] = X["gfa_per_floor_log"].mask(no_floors)
    X = X.drop(columns=WEAK_COLS)
    return X, [c for c in cat_cols if c not in WEAK_COLS]


def target(df):
    """Target in its original unit (tCO2e / year). The log transform happens inside the model."""
    return df[TARGET].astype(float)

