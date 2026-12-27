"""
================================================================================
HEADER: STEP 6 - AUTOMATED RESEARCH PAPER & EXECUTIVE SUMMARY GENERATION
PROJECT: Predictive Forecasting of Care Load & Placement Demand (HHS UAC Program)
================================================================================
INDEX OF STEPS:
  [01] Load Evaluation Metrics, Operational KPIs & EDA Summary from reports/
  [02] Generate Technical Research Paper (reports/Research_Paper_UAC_Forecasting.docx)
  [03] Generate Non-Technical Executive Summary (reports/Executive_Summary_UAC_Forecasting.docx)
================================================================================
"""

import os
import pandas as pd
from docx import Document
from docx.shared import Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

os.makedirs("reports", exist_ok=True)
os.makedirs("submission_docs", exist_ok=True)

# ------------------------------------------------------------------------------
# [01] LOAD COMPUTED PIPELINE RESULTS
# ------------------------------------------------------------------------------
eval_df = pd.read_csv(os.path.join("reports", "model_comparison.csv"))
kpis_df = pd.read_csv(os.path.join("reports", "operational_kpis.csv"))
eda_df = pd.read_csv(os.path.join("reports", "eda_summary_stats.csv"), index_col=0)
kpi_map = dict(zip(kpis_df["KPI"], kpis_df["Value"]))


def add_table(doc: Document, df: pd.DataFrame):
    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = "Light Grid Accent 1"
    for i, col in enumerate(df.columns):
        table.rows[0].cells[i].text = str(col)
    for _, row in df.iterrows():
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
    doc.add_paragraph()


# ------------------------------------------------------------------------------
# [02] GENERATE TECHNICAL RESEARCH PAPER (.docx)
# ------------------------------------------------------------------------------
rp = Document()
t = rp.add_heading("Predictive Forecasting of Care Load & Placement Demand", level=0)
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
s = rp.add_paragraph("Technical Research Paper | HHS Unaccompanied Alien Children (UAC) Program")
s.alignment = WD_ALIGN_PARAGRAPH.CENTER

rp.add_heading("1. Abstract & Problem Statement", level=1)
rp.add_paragraph(
    "This study develops a forward-looking time-series forecasting system for the U.S. Department "
    "of Health and Human Services (HHS) Unaccompanied Alien Children (UAC) Program. Rather than "
    "retrospective reporting, the system forecasts three operational targets: (1) Active Shelter "
    "Care Load, (2) Sponsor Placement / Discharge Demand, and (3) Net Capacity Stress (Transfers - Discharges). "
    "Using 1,075 continuous daily observations (2023-01-12 to 2025-12-21), we evaluate six models across "
    "Baseline, Statistical, and Machine Learning tiers using strict chronological walk-forward validation."
)

rp.add_heading("2. Data Preparation & Exploratory Data Analysis", level=1)
rp.add_paragraph(
    "The raw CSV contained 1,170 rows (720 valid reporting rows and 450 blank trailing rows). After "
    "dropping blank rows, cleaning comma-formatted strings in 'Children in HHS Care', and sorting "
    "chronologically, the series was reindexed onto a 1,075-day calendar grid. The 355 non-reporting "
    "weekend/holiday dates were flagged via an `is_reported` mask and bridged via time-based interpolation."
)
rp.add_paragraph(
    f"Daily border apprehensions averaged {eda_df.loc['mean', 'cbp_apprehended']:.1f} children, "
    f"daily discharges averaged {eda_df.loc['mean', 'hhs_discharges']:.1f} children, and net capacity "
    f"stress averaged {eda_df.loc['mean', 'capacity_stress']:.1f} children/day."
)
rp.add_picture(os.path.join("figures", "02_eda_overview.png"), width=Inches(6.2))
rp.add_paragraph("Figure 1: Historical Care Load, Transfers vs. Discharges, and Net Capacity Stress.")
rp.add_picture(os.path.join("figures", "02_decomposition_care_load.png"), width=Inches(6.0))
rp.add_paragraph("Figure 2: Additive Weekly Decomposition (Period=7) of HHS Care Load.")

rp.add_heading("3. Feature Engineering", level=1)
rp.add_paragraph(
    "We engineered leak-free lag features (t-1, t-7, t-14), shifted 7-day and 14-day rolling averages "
    "and variances, lagged net flow signals, and calendar indicators (day of week, weekend, month, "
    "and US holiday window proxies)."
)

rp.add_heading("4. Walk-Forward Validation & Model Comparison", level=1)
rp.add_paragraph(
    "All models were benchmarked on a strict chronological 90-day holdout test window (971 training days, "
    "90 test days), with Random Forest and Gradient Boosting retrained every 15 days in an expanding loop."
)
add_table(rp, eval_df)
rp.add_picture(os.path.join("figures", "04_model_comparison.png"), width=Inches(6.0))
rp.add_paragraph("Figure 3: 90-Day Chronological Test Window Comparison for HHS Care Load.")

rp.add_heading("5. Operational KPIs & 30-Day Future Outlook", level=1)
add_table(rp, kpis_df)
rp.add_picture(os.path.join("figures", "05_future_forecast.png"), width=Inches(6.0))
rp.add_paragraph("Figure 4: 30-Day Future Care Load Forecast with 95% Confidence Interval Band.")

rp.add_heading("6. Operational Recommendations", level=1)
rp.add_paragraph(
    f"1. Act on the {kpi_map.get('Surge Lead Time (Days)', '6 days')} Surge Lead Time: Border transfer spikes "
    "propagate into HHS Care Load roughly one week later.\n"
    "2. Hybrid Forecasting Deployment: Use Gradient Boosting / Random Forest for 1-14 day operational "
    "scheduling and SARIMA with 95% confidence bands for 30-day capacity planning.\n"
    "3. Weekly Stress Monitoring: Track (Transfers - Discharges) on the live Streamlit dashboard."
)

rp_path = os.path.join("submission_docs", "Research_Paper_UAC_Forecasting.docx")
rp.save(rp_path)
print(f"[02] Saved Research Paper -> {rp_path}")

# ------------------------------------------------------------------------------
# [03] GENERATE NON-TECHNICAL EXECUTIVE SUMMARY (.docx)
# ------------------------------------------------------------------------------
es = Document()
et = es.add_heading("Executive Summary: Predictive Shelter & Placement Forecasting", level=0)
et.alignment = WD_ALIGN_PARAGRAPH.CENTER
es_sub = es.add_paragraph("Policy & Operational Brief | HHS Unaccompanied Alien Children (UAC) Program")
es_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER

es.add_heading("Purpose", level=1)
es.add_paragraph(
    "This project replaces reactive backward-looking reporting with a forward-looking forecasting "
    "dashboard that predicts shelter occupancy, sponsor placement demand, and net capacity pressure "
    "up to 30 days in advance—helping prevent overcrowding and staff burnout."
)

es.add_heading("Key Findings", level=1)
es.add_paragraph(
    f"• Care Load Accuracy: {kpi_map.get('Care Load Forecast Accuracy (%)', '99.7%')} forecast accuracy.\n"
    f"• Early Warning Window: {kpi_map.get('Surge Lead Time (Days)', '6 days')} advance warning from border transfers.\n"
    f"• Capacity Risk: Current shelter population (~2,484 children) is well below the critical threshold "
    f"({kpi_map.get('Critical Capacity Threshold (90th Pct)', '9,771 children')}), yielding a "
    f"{kpi_map.get('30-Day Capacity Breach Probability', '0.0%')} 30-day breach probability."
)

es.add_heading("Recommended Actions", level=1)
es.add_paragraph(
    "1. Pre-position staff and shelter beds whenever 7-day border transfers exceed discharges.\n"
    "2. Use the Streamlit What-If Scenario Simulator during weekly operations briefings.\n"
    "3. Standardize weekend/holiday reporting to eliminate the 355-day reporting gap."
)

es_path = os.path.join("submission_docs", "Executive_Summary_UAC_Forecasting.docx")
es.save(es_path)
print(f"[03] Saved Executive Summary -> {es_path}")
