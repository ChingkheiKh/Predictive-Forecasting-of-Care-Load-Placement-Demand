"""
================================================================================
HEADER: STEP 4 - CHRONOLOGICAL TRAIN-TEST SPLIT & WALK-FORWARD MODEL EVALUATION
PROJECT: Predictive Forecasting of Care Load & Placement Demand (HHS UAC Program)
================================================================================
INDEX OF STEPS:
  [01] Load Engineered Feature Dataset (data/data_features.csv)
  [02] Define Evaluation Metrics (MAE, RMSE, MAPE, Accuracy %, Stability Index)
  [03] Perform Strict Chronological Split (Last 90 Days as Holdout Test Window)
  [04] Train & Evaluate 3 Model Tiers (Baselines, Statistical, Machine Learning)
  [05] Save Benchmark Table, Test Predictions & Comparison Plot
================================================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

warnings.filterwarnings("ignore")
os.makedirs("reports", exist_ok=True)
os.makedirs("figures", exist_ok=True)
plt.rcParams["figure.dpi"] = 150

# ------------------------------------------------------------------------------
# [01] LOAD ENGINEERED FEATURE DATASET
# ------------------------------------------------------------------------------
df = pd.read_csv(os.path.join("dataset", "data_features.csv"), parse_dates=["date"], index_col="date")
df = df.sort_index()

raw_same_day = [
    "cbp_apprehended", "cbp_custody", "transfers_to_hhs",
    "hhs_care_load", "hhs_discharges", "capacity_stress", "is_reported",
]
ml_features = [c for c in df.columns if c not in raw_same_day]

# ------------------------------------------------------------------------------
# [02] EVALUATION METRICS HELPERS
# ------------------------------------------------------------------------------
def compute_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mape = compute_mape(y_true, y_pred)
    acc = max(0.0, 100.0 - mape)
    std_actual = np.std(np.diff(y_true)) + 1e-8
    std_pred = np.std(np.diff(y_pred))
    stability = max(0.0, min(1.0, 1.0 - abs(std_pred - std_actual) / (std_actual * 2.0)))
    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "MAPE (%)": round(mape, 2),
        "Forecast Accuracy (%)": round(acc, 2),
        "Stability Index": round(stability, 3),
    }


# ------------------------------------------------------------------------------
# [03] STRICT CHRONOLOGICAL TRAIN-TEST SPLIT
# ------------------------------------------------------------------------------
TEST_DAYS = 90
train_df = df.iloc[:-TEST_DAYS].copy()
test_df = df.iloc[-TEST_DAYS:].copy()
print(f"[03] Chronological Split -> Train: {len(train_df)} days | Test: {len(test_df)} days")


# ------------------------------------------------------------------------------
# [04] TRAIN & EVALUATE 3 MODEL TIERS (WALK-FORWARD VALIDATION)
# ------------------------------------------------------------------------------
def benchmark_target(target_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    y_train, y_test = train_df[target_col], test_df[target_col]
    preds = {}

    # Tier 1: Baselines
    preds["Naive Persistence"] = test_df[f"{target_col}_lag1"].values
    preds["Moving Average (7d)"] = test_df[f"{target_col}_roll_mean_7"].values

    # Tier 2: Statistical Models
    hw = ExponentialSmoothing(y_train, trend="add", seasonal="add", seasonal_periods=7).fit(optimized=True)
    preds["Exponential Smoothing"] = hw.forecast(TEST_DAYS).values

    sarima = SARIMAX(
        y_train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False)
    preds["SARIMA"] = sarima.forecast(steps=TEST_DAYS).values

    # Tier 3: Machine Learning Models (15-day expanding walk-forward retraining)
    rf_preds, gb_preds = [], []
    for start in range(0, TEST_DAYS, 15):
        end = min(start + 15, TEST_DAYS)
        cur_train = pd.concat([train_df, test_df.iloc[:start]])
        cur_test = test_df.iloc[start:end]

        rf = RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42, n_jobs=-1)
        rf.fit(cur_train[ml_features], cur_train[target_col])
        rf_preds.extend(rf.predict(cur_test[ml_features]))

        gb = GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=4, random_state=42)
        gb.fit(cur_train[ml_features], cur_train[target_col])
        gb_preds.extend(gb.predict(cur_test[ml_features]))

    preds["Random Forest"] = np.array(rf_preds)
    preds["Gradient Boosting"] = np.array(gb_preds)

    # Evaluate statistical metrics & horizon errors (1d, 7d, 14d, 30d)
    rows = []
    pred_df = pd.DataFrame({"Actual": y_test.values}, index=test_df.index)
    for name, y_hat in preds.items():
        y_hat = np.maximum(0.0, y_hat)
        pred_df[name] = y_hat
        m = evaluate_model(y_test.values, y_hat)
        rows.append({
            "Target": target_col,
            "Model": name,
            **m,
            "MAE_1d": round(float(abs(y_test.values[0] - y_hat[0])), 2),
            "MAE_7d": round(float(mean_absolute_error(y_test.values[:7], y_hat[:7])), 2),
            "MAE_14d": round(float(mean_absolute_error(y_test.values[:14], y_hat[:14])), 2),
            "MAE_30d": round(float(mean_absolute_error(y_test.values[:30], y_hat[:30])), 2),
        })
    return pd.DataFrame(rows), pred_df


care_eval, care_preds = benchmark_target("hhs_care_load")
disc_eval, disc_preds = benchmark_target("hhs_discharges")

# ------------------------------------------------------------------------------
# [05] SAVE BENCHMARK TABLE, TEST PREDICTIONS & COMPARISON PLOT
# ------------------------------------------------------------------------------
all_eval = pd.concat([care_eval, disc_eval], ignore_index=True)
all_eval.to_csv(os.path.join("reports", "model_comparison.csv"), index=False)
care_preds.to_csv(os.path.join("reports", "test_predictions_care_load.csv"))
disc_preds.to_csv(os.path.join("reports", "test_predictions_discharges.csv"))

plt.figure(figsize=(12, 5))
plt.plot(care_preds.index, care_preds["Actual"], label="Actual Care Load", color="black", linewidth=2.2)
plt.plot(care_preds.index, care_preds["Gradient Boosting"], label="Gradient Boosting", linestyle="--")
plt.plot(care_preds.index, care_preds["Exponential Smoothing"], label="Exponential Smoothing", linestyle="-.")
plt.plot(care_preds.index, care_preds["SARIMA"], label="SARIMA", linestyle=":")
plt.title("Walk-Forward Model Comparison (90-Day Chronological Test Window)", fontsize=12, fontweight="bold")
plt.ylabel("Children in HHS Care")
plt.xlabel("Date")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join("figures", "04_model_comparison.png"), bbox_inches="tight")
plt.close()

print("[05] Saved model comparison metrics & plot -> reports/ & figures/")
print(all_eval.to_string(index=False))
