"""
================================================================================
HEADER: STEP 2 - EXPLORATORY DATA ANALYSIS (EDA) & SERIES DECOMPOSITION
PROJECT: Predictive Forecasting of Care Load & Placement Demand (HHS UAC Program)
================================================================================
INDEX OF STEPS:
  [01] Setup Folders & Visual Theme
  [02] Load Cleaned Continuous Dataset (data/data_cleaned.csv)
  [03] Compute & Save Summary Statistics (reports/eda_summary_stats.csv)
  [04] Plot Historical Overview (Care Load, Transfers vs Discharges, Net Stress)
  [05] Plot Correlation Matrix Heatmap
  [06] Perform Additive Weekly Decomposition (Trend, Seasonality, Residuals)
================================================================================
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose

# ------------------------------------------------------------------------------
# [01] SETUP FOLDERS & VISUAL THEME
# ------------------------------------------------------------------------------
os.makedirs("figures", exist_ok=True)
os.makedirs("reports", exist_ok=True)
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 150

# ------------------------------------------------------------------------------
# [02] LOAD CLEANED CONTINUOUS DATASET
# ------------------------------------------------------------------------------
df = pd.read_csv(os.path.join("dataset", "data_cleaned.csv"), parse_dates=["date"], index_col="date")
df = df.sort_index()
print(f"[02] Loaded cleaned series: {len(df)} days ({df.index.min().date()} to {df.index.max().date()})")

# ------------------------------------------------------------------------------
# [03] COMPUTE & SAVE SUMMARY STATISTICS
# ------------------------------------------------------------------------------
core_cols = [
    "cbp_apprehended",
    "cbp_custody",
    "transfers_to_hhs",
    "hhs_care_load",
    "hhs_discharges",
    "capacity_stress",
]
summary = df[core_cols].describe().round(2)
summary.to_csv(os.path.join("reports", "eda_summary_stats.csv"))
print("[03] Saved summary statistics -> reports/eda_summary_stats.csv")

# ------------------------------------------------------------------------------
# [04] PLOT HISTORICAL OVERVIEW (3-PANEL OPERATIONAL VIEW)
# ------------------------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

axes[0].plot(df.index, df["hhs_care_load"], color="#1f77b4", linewidth=1.8)
axes[0].set_title("Target 1: Active HHS Care Load (Children in Shelters)", fontsize=12, fontweight="bold")
axes[0].set_ylabel("Children")

axes[1].plot(df.index, df["transfers_to_hhs"], color="#ff7f0e", alpha=0.85, label="Transfers In (from CBP)")
axes[1].plot(df.index, df["hhs_discharges"], color="#2ca02c", alpha=0.85, label="Discharges Out (to Sponsors)")
axes[1].set_title("Target 2: Daily Inflow (Transfers) vs. Outflow (Discharge Demand)", fontsize=12, fontweight="bold")
axes[1].set_ylabel("Children / Day")
axes[1].legend(loc="upper right")

axes[2].bar(
    df.index,
    df["capacity_stress"],
    color=np.where(df["capacity_stress"] >= 0, "#d62728", "#2ca02c"),
    width=1.0,
    alpha=0.75,
)
axes[2].axhline(0, color="black", linewidth=0.8, linestyle="--")
axes[2].set_title("Target 3: Net Capacity Stress (Transfers - Discharges)", fontsize=12, fontweight="bold")
axes[2].set_ylabel("Net Change / Day")
axes[2].set_xlabel("Date")

plt.tight_layout()
plt.savefig(os.path.join("figures", "02_eda_overview.png"), bbox_inches="tight")
plt.close()

# ------------------------------------------------------------------------------
# [05] PLOT CORRELATION MATRIX HEATMAP
# ------------------------------------------------------------------------------
plt.figure(figsize=(8, 6))
corr = df[core_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
plt.title("Correlation Matrix: Border Intake, Transfers, Care Load & Discharges", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join("figures", "02_correlation_heatmap.png"), bbox_inches="tight")
plt.close()

# ------------------------------------------------------------------------------
# [06] ADDITIVE WEEKLY DECOMPOSITION (TREND, SEASONALITY, RESIDUALS)
# ------------------------------------------------------------------------------
for col, title, fname in [
    ("hhs_care_load", "Time-Series Decomposition: HHS Care Load (Period=7)", "02_decomposition_care_load.png"),
    ("hhs_discharges", "Time-Series Decomposition: HHS Discharges (Period=7)", "02_decomposition_discharges.png"),
]:
    decomp = seasonal_decompose(df[col], model="additive", period=7)
    fig = decomp.plot()
    fig.set_size_inches(12, 8)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join("figures", fname), bbox_inches="tight")
    plt.close()

print("[06] Saved all EDA & decomposition charts -> figures/")
