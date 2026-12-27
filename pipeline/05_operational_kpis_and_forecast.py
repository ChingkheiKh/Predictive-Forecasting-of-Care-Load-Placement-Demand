"""
================================================================================
HEADER: STEP 5 - OPERATIONAL KPIs & 30-DAY FUTURE FORECAST WITH CONFIDENCE BANDS
PROJECT: Predictive Forecasting of Care Load & Placement Demand (HHS UAC Program)
================================================================================
INDEX OF STEPS:
  [01] Load Cleaned History & Model Evaluation Results
  [02] Estimate Surge Lead Time (Border Transfers -> HHS Care Load Lag)
  [03] Generate 30-Day Future Forecasts (SARIMA & Holt-Winters) with 95% CI Bands
  [04] Compute Operational KPIs (Accuracy %, Surge Lead Time, Breach Prob, Stability)
  [05] Save Future Forecast Table, KPI Summary & Forecast Chart
================================================================================
"""

import os
import warnings
from math import erf, sqrt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
os.makedirs("reports", exist_ok=True)
os.makedirs("figures", exist_ok=True)
plt.rcParams["figure.dpi"] = 150

# ------------------------------------------------------------------------------
# [01] LOAD CLEANED HISTORY & EVALUATION RESULTS
# ------------------------------------------------------------------------------
df = pd.read_csv(os.path.join("dataset", "data_cleaned.csv"), parse_dates=["date"], index_col="date").sort_index()
eval_df = pd.read_csv(os.path.join("reports", "model_comparison.csv"))
care_preds = pd.read_csv(os.path.join("reports", "test_predictions_care_load.csv"), parse_dates=["date"], index_col="date")
disc_preds = pd.read_csv(os.path.join("reports", "test_predictions_discharges.csv"), parse_dates=["date"], index_col="date")

# ------------------------------------------------------------------------------
# [02] ESTIMATE SURGE LEAD TIME (CROSS-CORRELATION LAG)
# ------------------------------------------------------------------------------
transfers_diff = df["transfers_to_hhs"].diff().dropna()
care_diff = df["hhs_care_load"].diff().dropna()
common = transfers_diff.index.intersection(care_diff.index)
corrs = [transfers_diff.loc[common].shift(lag).corr(care_diff.loc[common]) for lag in range(1, 22)]
surge_lead_days = int(np.nanargmax(corrs) + 1)

# ------------------------------------------------------------------------------
# [03] GENERATE 30-DAY FUTURE FORECASTS WITH 95% CONFIDENCE INTERVALS
# ------------------------------------------------------------------------------
HORIZON = 30
future_dates = pd.date_range(start=df.index.max() + pd.Timedelta(days=1), periods=HORIZON, freq="D")


def forecast_series(series: pd.Series, residual_std: float, steps: int = 30) -> pd.DataFrame:
    sarima = SARIMAX(
        series, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False)
    s_res = sarima.get_forecast(steps=steps)
    s_mean = np.maximum(0.0, s_res.predicted_mean.values)
    s_ci = s_res.conf_int(alpha=0.05)

    hw = ExponentialSmoothing(series, trend="add", seasonal="add", seasonal_periods=7).fit(optimized=True)
    hw_mean = np.maximum(0.0, hw.forecast(steps).values)
    margin_95 = 1.96 * residual_std * np.sqrt(np.arange(1, steps + 1))

    return pd.DataFrame({
        "sarima_pred": s_mean,
        "sarima_lower_95": np.maximum(0.0, s_ci.iloc[:, 0].values),
        "sarima_upper_95": np.maximum(0.0, s_ci.iloc[:, 1].values),
        "hw_pred": hw_mean,
        "hw_lower_95": np.maximum(0.0, hw_mean - margin_95),
        "hw_upper_95": np.maximum(0.0, hw_mean + margin_95),
    }, index=future_dates)


care_std = float(np.std(care_preds["Actual"] - care_preds["Exponential Smoothing"]))
disc_std = float(np.std(disc_preds["Actual"] - disc_preds["Exponential Smoothing"]))
trans_std = float(df["transfers_to_hhs"].diff().std())

fut_care = forecast_series(df["hhs_care_load"], care_std, HORIZON)
fut_disc = forecast_series(df["hhs_discharges"], disc_std, HORIZON)
fut_trans = forecast_series(df["transfers_to_hhs"], trans_std, HORIZON)

future_df = pd.DataFrame(index=future_dates)
future_df.index.name = "date"
for prefix, sub in [("care", fut_care), ("disc", fut_disc), ("trans", fut_trans)]:
    for col in sub.columns:
        future_df[f"{prefix}_{col}"] = sub[col].round(2)

future_df["stress_sarima"] = (future_df["trans_sarima_pred"] - future_df["disc_sarima_pred"]).round(2)
future_df["stress_hw"] = (future_df["trans_hw_pred"] - future_df["disc_hw_pred"]).round(2)
future_df.to_csv(os.path.join("reports", "future_forecast_30d.csv"))

# ------------------------------------------------------------------------------
# [04] COMPUTE OPERATIONAL KPIs
# ------------------------------------------------------------------------------
capacity_threshold = float(df["hhs_care_load"].quantile(0.90))
peak_pred = float(future_df["care_hw_pred"].max())
z_val = (peak_pred - capacity_threshold) / (care_std * np.sqrt(7) + 1e-8)
breach_prob = 0.5 * (1.0 + erf(z_val / sqrt(2.0))) * 100.0

best_care = eval_df[eval_df["Target"] == "hhs_care_load"].sort_values("RMSE").iloc[0]
best_disc = eval_df[eval_df["Target"] == "hhs_discharges"].sort_values("RMSE").iloc[0]

kpi_df = pd.DataFrame([
    {"KPI": "Best Care Load Model", "Value": best_care["Model"]},
    {"KPI": "Care Load Forecast Accuracy (%)", "Value": f"{best_care['Forecast Accuracy (%)']}%"},
    {"KPI": "Best Discharge Model", "Value": best_disc["Model"]},
    {"KPI": "Discharge Forecast Accuracy (%)", "Value": f"{best_disc['Forecast Accuracy (%)']}%"},
    {"KPI": "Surge Lead Time (Days)", "Value": f"{surge_lead_days} days"},
    {"KPI": "Critical Capacity Threshold (90th Pct)", "Value": f"{capacity_threshold:,.0f} children"},
    {"KPI": "30-Day Capacity Breach Probability", "Value": f"{breach_prob:.1f}%"},
    {"KPI": "Care Load Stability Index", "Value": f"{best_care['Stability Index']}"},
])
kpi_df.to_csv(os.path.join("reports", "operational_kpis.csv"), index=False)
print("[04] Operational KPIs:")
print(kpi_df.to_string(index=False))

# ------------------------------------------------------------------------------
# [05] PLOT 30-DAY FUTURE CARE LOAD FORECAST WITH 95% CONFIDENCE BAND
# ------------------------------------------------------------------------------
recent = df.iloc[-60:]
plt.figure(figsize=(12, 5))
plt.plot(recent.index, recent["hhs_care_load"], label="Historical Care Load (Last 60d)", color="#1f77b4", linewidth=2)
plt.plot(future_df.index, future_df["care_hw_pred"], label="30-Day Forecast (Holt-Winters)", color="#d62728", linewidth=2)
plt.fill_between(
    future_df.index, future_df["care_hw_lower_95"], future_df["care_hw_upper_95"],
    color="#d62728", alpha=0.2, label="95% Confidence Interval",
)
plt.axhline(capacity_threshold, color="orange", linestyle="--", label=f"Critical Threshold ({capacity_threshold:,.0f})")
plt.title("30-Day Future HHS Care Load Forecast with 95% Confidence Band", fontsize=12, fontweight="bold")
plt.ylabel("Children in HHS Care")
plt.xlabel("Date")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join("figures", "05_future_forecast.png"), bbox_inches="tight")
plt.close()
print("[05] Saved 30-day forecast & plot -> reports/ & figures/")
