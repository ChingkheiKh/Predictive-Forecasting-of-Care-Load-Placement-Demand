"""
================================================================================
HEADER: STEP 1 - DATA CLEANING, COLUMN RENAMING, DATETIME & GAP HANDLING
PROJECT: Predictive Forecasting of Care Load & Placement Demand (HHS UAC Program)
================================================================================
INDEX:
  [01] Load Raw CSV (Original File Kept Untouched)
  [02] Remove 450 Completely Blank Trailing Rows (how="all")
  [03] Standardize Column Names (Remove '*' & Use Clean Snake Case)
  [04] Fix String-Formatted Numbers ("2,484" -> float) & Parse Dates
  [05] Sort Chronologically & Fill 355 Missing Calendar Days (Mask + Time Interp)
  [06] Derive Capacity Stress (Transfers - Discharges) & Verify Clean Output
  [07] Save Cleaned Dataset -> data/data_cleaned.csv
================================================================================
"""

import os
import pandas as pd

RAW_CSV = os.path.join("dataset", "HHS_Unaccompanied_Alien_Children_Program.csv")
CLEAN_CSV = os.path.join("dataset", "data_cleaned.csv")

# [01] Load raw CSV
df_raw = pd.read_csv(RAW_CSV)

# [02] Drop only rows where ALL columns are NaN (450 trailing blank rows)
df = df_raw.dropna(how="all").copy()

# [03] Standardize column names (remove trailing '*' and spaces)
rename_map = {
    "Date": "date",
    "Children apprehended and placed in CBP custody*": "cbp_apprehended",
    "Children in CBP custody": "cbp_custody",
    "Children transferred out of CBP custody": "transfers_to_hhs",
    "Children in HHS Care": "hhs_care_load",
    "Children discharged from HHS Care": "hhs_discharges",
}
df = df.rename(columns=rename_map)

# [04] Parse dates & convert comma-formatted string numbers to float
df["date"] = pd.to_datetime(df["date"], format="%B %d, %Y")
numeric_cols = [
    "cbp_apprehended",
    "cbp_custody",
    "transfers_to_hhs",
    "hhs_care_load",
    "hhs_discharges",
]
for col in numeric_cols:
    df[col] = pd.to_numeric(
        df[col].astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )

# [05] Sort oldest -> newest, reindex continuous daily timeline, mask & interpolate
df = df.sort_values("date").reset_index(drop=True)
full_dates = pd.date_range(start=df["date"].min(), end=df["date"].max(), freq="D")
df_ts = df.set_index("date").reindex(full_dates)
df_ts.index.name = "date"

df_ts["is_reported"] = df_ts["hhs_care_load"].notna().astype("int8")
df_ts[numeric_cols] = df_ts[numeric_cols].interpolate(method="time")

# [06] Derive Net Capacity Stress, arrange column order, & verify clean output
df_ts["capacity_stress"] = df_ts["transfers_to_hhs"] - df_ts["hhs_discharges"]
ordered_cols = numeric_cols + ["capacity_stress", "is_reported"]
df_ts = df_ts[ordered_cols]
df_ts[numeric_cols + ["capacity_stress"]] = df_ts[numeric_cols + ["capacity_stress"]].round(2)

assert df_ts.isna().sum().sum() == 0, "Unexpected NaNs remain!"
assert df_ts.index.is_monotonic_increasing, "Index is not sorted ascending!"
assert df_ts.index.duplicated().sum() == 0, "Duplicate dates found!"

print(f"[SUCCESS] Cleaned rows: {len(df_ts)} | Columns: {df_ts.shape[1]}")
print(f"[INFO] Real reported days: {int(df_ts['is_reported'].sum())} | Interpolated days: {int((df_ts['is_reported'] == 0).sum())}")
print(f"[INFO] Missing values remaining: {int(df_ts.isna().sum().sum())}")
print(f"[INFO] Date range: {df_ts.index.min().date()} to {df_ts.index.max().date()}")

# [07] Save cleaned dataset
df_ts.to_csv(CLEAN_CSV)
print(f"[SUCCESS] Saved -> {CLEAN_CSV}")
