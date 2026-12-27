"""
================================================================================
HEADER: STEP 3 - FEATURE ENGINEERING FOR TIME-SERIES MACHINE LEARNING
PROJECT: Predictive Forecasting of Care Load & Placement Demand (HHS UAC Program)
================================================================================
INDEX OF STEPS:
  [01] Load Cleaned Continuous Dataset (data/data_cleaned.csv)
  [02] Engineer Net Flow Signals (Transfers - Discharges, Apprehensions - Transfers)
  [03] Engineer Lag Features (t-1, t-7, t-14) Without Data Leakage
  [04] Engineer Rolling 7-Day & 14-Day Averages and Variances (Shifted by 1 Day)
  [05] Engineer Calendar Indicators (Day of Week, Weekend, Month, Holiday Proxy)
  [06] Drop Initial Warm-Up Rows & Save Feature Dataset (data/data_features.csv)
================================================================================
"""

import os
import pandas as pd

# ------------------------------------------------------------------------------
# [01] LOAD CLEANED CONTINUOUS DATASET
# ------------------------------------------------------------------------------
df = pd.read_csv(os.path.join("dataset", "data_cleaned.csv"), parse_dates=["date"], index_col="date")
df = df.sort_index()
feat = df.copy()

# ------------------------------------------------------------------------------
# [02] ENGINEER NET FLOW SIGNALS (OPERATIONAL PRESSURE)
# ------------------------------------------------------------------------------
# Shifted by 1 day when used as ML predictors to prevent same-day leakage
feat["net_flow_hhs_lag1"] = (feat["transfers_to_hhs"] - feat["hhs_discharges"]).shift(1)
feat["net_flow_cbp_lag1"] = (feat["cbp_apprehended"] - feat["transfers_to_hhs"]).shift(1)

# ------------------------------------------------------------------------------
# [03] ENGINEER LAG FEATURES (t-1, t-7, t-14)
# ------------------------------------------------------------------------------
lag_cols = ["hhs_care_load", "hhs_discharges", "transfers_to_hhs", "cbp_custody", "cbp_apprehended"]
for col in lag_cols:
    for lag in [1, 7, 14]:
        feat[f"{col}_lag{lag}"] = feat[col].shift(lag)

# ------------------------------------------------------------------------------
# [04] ENGINEER ROLLING 7-DAY & 14-DAY AVERAGES AND VARIANCES
# ------------------------------------------------------------------------------
# Shift by 1 day first so today's rolling stats only use past days
roll_cols = ["hhs_care_load", "hhs_discharges", "transfers_to_hhs"]
for col in roll_cols:
    for win in [7, 14]:
        feat[f"{col}_roll_mean_{win}"] = feat[col].shift(1).rolling(window=win).mean().round(2)
        feat[f"{col}_roll_var_{win}"] = feat[col].shift(1).rolling(window=win).var().round(2)

# ------------------------------------------------------------------------------
# [05] ENGINEER CALENDAR INDICATORS
# ------------------------------------------------------------------------------
feat["day_of_week"] = feat.index.day_of_week
feat["is_weekend"] = (feat["day_of_week"] >= 5).astype(int)
feat["month"] = feat.index.month
feat["is_holiday_proxy"] = (
    ((feat.index.month == 12) & (feat.index.day >= 24))
    | ((feat.index.month == 1) & (feat.index.day <= 2))
    | ((feat.index.month == 7) & (feat.index.day == 4))
    | ((feat.index.month == 11) & (feat.index.day >= 22) & (feat.index.day <= 28))
).astype(int)

# ------------------------------------------------------------------------------
# [06] DROP WARM-UP NaNs & SAVE FEATURE DATASET
# ------------------------------------------------------------------------------
feat_clean = feat.dropna().copy()
out_path = os.path.join("dataset", "data_features.csv")
feat_clean.to_csv(out_path)
print(f"[SUCCESS] Engineered features saved -> {out_path} ({len(feat_clean)} rows x {feat_clean.shape[1]} cols)")
