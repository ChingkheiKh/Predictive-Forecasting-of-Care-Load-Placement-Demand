"""
================================================================================
HEADER: STREAMLIT INTERACTIVE DASHBOARD
DASHBOARD NAME: HHS UAC Care Load & Placement Demand Forecaster
PROJECT: Predictive Forecasting of Care Load & Placement Demand (HHS UAC Program)
================================================================================
INDEX OF STREAMLIT SECTIONS:
  [01] Page Configuration & Proper Dashboard Title/Header
  [02] Cached Data Loader (Loads Cleaned Data, Benchmarks, KPIs & 30d Forecasts)
  [03] Sidebar Controls (Horizon Selector, Model Toggle, What-If Scenario Sliders)
  [04] Top Executive KPI Cards (Latest Load, Forecast, Net Stress, Lead Time, Risk)
  [05] Tab 1: Future Forecasts with 95% Confidence Interval Bands
  [06] Tab 2: Scenario Comparison View (Baseline vs. Stress-Test Shock)
  [07] Tab 3: Walk-Forward Model Benchmark & Operational KPIs
  [08] Tab 4: Historical EDA & Time-Series Decomposition
================================================================================
"""

import os
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from PIL import Image

# ------------------------------------------------------------------------------
# [01] PAGE CONFIGURATION & STREAMLIT HEADER
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="HHS UAC Care Load & Placement Demand Forecaster",
    page_icon="📊",
    layout="wide",
)

st.title("HHS UAC Care Load & Placement Demand Forecaster")
st.subheader("Predictive Forecasting of Shelter Care Load, Sponsor Discharge Demand & Net Capacity Stress")
st.caption(
    "Forward-looking early-warning analytics powered by Time-Series Decomposition, "
    "SARIMA / Exponential Smoothing, and Walk-Forward Machine Learning."
)

# ------------------------------------------------------------------------------
# [02] CACHED DATA LOADER
# ------------------------------------------------------------------------------
@st.cache_data
def load_dashboard_data():
    """Load precomputed datasets, benchmarks, KPIs, and 30-day forecasts."""
    hist = pd.read_csv(os.path.join("dataset", "data_cleaned.csv"), parse_dates=["date"], index_col="date")
    future = pd.read_csv(os.path.join("reports", "future_forecast_30d.csv"), parse_dates=["date"], index_col="date")
    eval_df = pd.read_csv(os.path.join("reports", "model_comparison.csv"))
    kpis = pd.read_csv(os.path.join("reports", "operational_kpis.csv"))
    care_test = pd.read_csv(os.path.join("reports", "test_predictions_care_load.csv"), parse_dates=["date"], index_col="date")
    disc_test = pd.read_csv(os.path.join("reports", "test_predictions_discharges.csv"), parse_dates=["date"], index_col="date")
    return hist, future, eval_df, kpis, care_test, disc_test


hist_df, future_df, eval_df, kpis_df, care_test_df, disc_test_df = load_dashboard_data()

# ------------------------------------------------------------------------------
# [03] SIDEBAR CONTROLS (HORIZON, MODEL TOGGLE, SCENARIO SIMULATOR)
# ------------------------------------------------------------------------------
st.sidebar.header("Forecast Configuration")
horizon = st.sidebar.slider(
    "Forecast Horizon (Days Ahead)",
    min_value=7,
    max_value=30,
    value=30,
    step=1,
    help="Adjust how many days into the future to project.",
)

future_model_choice = st.sidebar.radio(
    "Select Future Forecast Model",
    options=["Exponential Smoothing (Holt-Winters)", "SARIMA (Seasonal ARIMA)"],
    index=0,
)
model_prefix = "hw" if "Exponential" in future_model_choice else "sarima"

st.sidebar.markdown("---")
st.sidebar.header("What-If Scenario Simulator")
transfer_shock_pct = st.sidebar.slider("Transfer Surge / Drop (%)", -30, 50, 20, 5)
discharge_shock_pct = st.sidebar.slider("Discharge Speed Change (%)", -30, 30, -15, 5)

fut_slice = future_df.iloc[:horizon].copy()
recent_hist = hist_df.iloc[-60:].copy()
capacity_threshold = float(hist_df["hhs_care_load"].quantile(0.90))

# ------------------------------------------------------------------------------
# [04] TOP EXECUTIVE KPI CARDS
# ------------------------------------------------------------------------------
latest_care = float(hist_df["hhs_care_load"].iloc[-1])
end_care_pred = float(fut_slice[f"care_{model_prefix}_pred"].iloc[-1])
delta_care = end_care_pred - latest_care
avg_stress_pred = float(fut_slice[f"stress_{model_prefix}"].mean())
kpi_dict = dict(zip(kpis_df["KPI"], kpis_df["Value"]))

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Latest Care Load", f"{latest_care:,.0f}")
c2.metric(f"{horizon}-Day Care Forecast", f"{end_care_pred:,.0f}", f"{delta_care:+,.0f} vs latest")
c3.metric("Avg Future Net Stress", f"{avg_stress_pred:+.1f}/day", "Transfers - Discharges")
c4.metric("Surge Lead Time", kpi_dict.get("Surge Lead Time (Days)", "N/A"))
c5.metric("30d Breach Probability", kpi_dict.get("30-Day Capacity Breach Probability", "N/A"))

st.markdown("---")

# ------------------------------------------------------------------------------
# [05] - [08] INTERACTIVE DASHBOARD TABS
# ------------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Future Forecasts (95% CI)",
    "2. Scenario Comparison",
    "3. Model Benchmark & KPIs",
    "4. Historical EDA & Decomposition",
])

# [05] TAB 1: FUTURE FORECASTS WITH 95% CONFIDENCE INTERVAL BANDS
with tab1:
    st.subheader(f"Target 1: Future HHS Care Load ({horizon}-Day Forecast)")
    fig_care = go.Figure()
    fig_care.add_trace(go.Scatter(
        x=recent_hist.index, y=recent_hist["hhs_care_load"],
        mode="lines", name="Historical Care Load (60d)", line=dict(color="#1f77b4", width=2.5),
    ))
    fig_care.add_trace(go.Scatter(
        x=fut_slice.index, y=fut_slice[f"care_{model_prefix}_pred"],
        mode="lines", name=f"Forecast ({future_model_choice})", line=dict(color="#d62728", width=2.5),
    ))
    fig_care.add_trace(go.Scatter(
        x=list(fut_slice.index) + list(fut_slice.index[::-1]),
        y=list(fut_slice[f"care_{model_prefix}_upper_95"]) + list(fut_slice[f"care_{model_prefix}_lower_95"][::-1]),
        fill="toself", fillcolor="rgba(214, 39, 40, 0.18)",
        line=dict(color="rgba(255,255,255,0)"), name="95% Confidence Band",
    ))
    fig_care.add_hline(y=capacity_threshold, line_dash="dash", line_color="orange", annotation_text="Critical 90th Pct Threshold")
    fig_care.update_layout(height=420, xaxis_title="Date", yaxis_title="Children in HHS Care", hovermode="x unified")
    st.plotly_chart(fig_care, use_container_width=True)

    st.subheader(f"Target 2: Future Sponsor Discharge Demand ({horizon}-Day Forecast)")
    fig_disc = go.Figure()
    fig_disc.add_trace(go.Scatter(
        x=recent_hist.index, y=recent_hist["hhs_discharges"],
        mode="lines", name="Historical Discharges (60d)", line=dict(color="#2ca02c", width=2),
    ))
    fig_disc.add_trace(go.Scatter(
        x=fut_slice.index, y=fut_slice[f"disc_{model_prefix}_pred"],
        mode="lines", name="Predicted Discharges", line=dict(color="#ff7f0e", width=2.5),
    ))
    fig_disc.add_trace(go.Scatter(
        x=list(fut_slice.index) + list(fut_slice.index[::-1]),
        y=list(fut_slice[f"disc_{model_prefix}_upper_95"]) + list(fut_slice[f"disc_{model_prefix}_lower_95"][::-1]),
        fill="toself", fillcolor="rgba(255, 127, 14, 0.18)",
        line=dict(color="rgba(255,255,255,0)"), name="95% Confidence Band",
    ))
    fig_disc.update_layout(height=380, xaxis_title="Date", yaxis_title="Discharges / Day", hovermode="x unified")
    st.plotly_chart(fig_disc, use_container_width=True)

# [06] TAB 2: SCENARIO COMPARISON VIEW
with tab2:
    st.subheader("Target 3: Capacity Stress Scenario Comparison (Transfers - Discharges)")
    base_trans = fut_slice[f"trans_{model_prefix}_pred"]
    base_disc = fut_slice[f"disc_{model_prefix}_pred"]
    base_stress = base_trans - base_disc

    shock_trans = base_trans * (1 + transfer_shock_pct / 100.0)
    shock_disc = base_disc * (1 + discharge_shock_pct / 100.0)
    shock_stress = shock_trans - shock_disc

    base_care = fut_slice[f"care_{model_prefix}_pred"]
    cum_extra_load = (shock_stress - base_stress).cumsum()
    shock_care = base_care + cum_extra_load

    col_a, col_b = st.columns(2)
    with col_a:
        fig_s = go.Figure()
        fig_s.add_trace(go.Scatter(x=fut_slice.index, y=base_stress, mode="lines", name="Baseline Net Stress", line=dict(color="#1f77b4", width=2.5)))
        fig_s.add_trace(go.Scatter(x=fut_slice.index, y=shock_stress, mode="lines", name="Stress Scenario", line=dict(color="#d62728", width=2.5, dash="dash")))
        fig_s.add_hline(y=0, line_dash="dot", line_color="black")
        fig_s.update_layout(title="Daily Net Capacity Stress", height=380, yaxis_title="Net Children / Day", hovermode="x unified")
        st.plotly_chart(fig_s, use_container_width=True)
    with col_b:
        fig_c = go.Figure()
        fig_c.add_trace(go.Scatter(x=fut_slice.index, y=base_care, mode="lines", name="Baseline Care Load", line=dict(color="#1f77b4", width=2.5)))
        fig_c.add_trace(go.Scatter(x=fut_slice.index, y=shock_care, mode="lines", name="Scenario Care Load", line=dict(color="#d62728", width=2.5, dash="dash")))
        fig_c.add_hline(y=capacity_threshold, line_dash="dash", line_color="orange")
        fig_c.update_layout(title="Projected Shelter Population Under Scenario", height=380, yaxis_title="Children in HHS Care", hovermode="x unified")
        st.plotly_chart(fig_c, use_container_width=True)

    st.info(
        f"**Scenario Impact ({horizon} Days):** Shelter Care Load reaches **{shock_care.iloc[-1]:,.0f}** "
        f"({cum_extra_load.iloc[-1]:+,.0f} vs. baseline) with Transfers `{transfer_shock_pct:+d}%` and Discharges `{discharge_shock_pct:+d}%`."
    )

# [07] TAB 3: MODEL BENCHMARK & OPERATIONAL KPIs
with tab3:
    st.subheader("Walk-Forward Model Evaluation (90-Day Chronological Test Window)")
    target_choice = st.selectbox("Select Target Series", ["hhs_care_load", "hhs_discharges"])
    st.dataframe(eval_df[eval_df["Target"] == target_choice].sort_values("RMSE"), use_container_width=True, hide_index=True)

    test_view = care_test_df if target_choice == "hhs_care_load" else disc_test_df
    chosen_models = st.multiselect(
        "Models to Compare Visually",
        options=[c for c in test_view.columns if c != "Actual"],
        default=["Gradient Boosting", "Exponential Smoothing", "SARIMA"],
    )
    fig_t = go.Figure()
    fig_t.add_trace(go.Scatter(x=test_view.index, y=test_view["Actual"], mode="lines", name="Actual", line=dict(color="black", width=3)))
    for m in chosen_models:
        fig_t.add_trace(go.Scatter(x=test_view.index, y=test_view[m], mode="lines", name=m, line=dict(dash="dash")))
    fig_t.update_layout(height=400, xaxis_title="Date", yaxis_title=target_choice, hovermode="x unified")
    st.plotly_chart(fig_t, use_container_width=True)

    st.subheader("Operational KPI Summary")
    st.table(kpis_df)

# [08] TAB 4: HISTORICAL EDA & DECOMPOSITION
with tab4:
    st.subheader("Historical Data Overview & Time-Series Decomposition")
    st.image(Image.open(os.path.join("figures", "02_eda_overview.png")), caption="Historical Care Load, Transfers vs. Discharges & Net Stress", use_container_width=True)
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.image(Image.open(os.path.join("figures", "02_decomposition_care_load.png")), caption="Weekly Decomposition: HHS Care Load", use_container_width=True)
    with col_d2:
        st.image(Image.open(os.path.join("figures", "02_correlation_heatmap.png")), caption="Feature Correlation Heatmap", use_container_width=True)
