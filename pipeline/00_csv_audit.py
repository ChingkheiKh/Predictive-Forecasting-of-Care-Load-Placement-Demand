"""
================================================================================
HEADER: TASK 00 - READ-ONLY CSV DATA QUALITY & ERROR AUDIT
PROJECT: Predictive Forecasting of Care Load & Placement Demand (HHS UAC Program)
================================================================================
INDEX:
  [01] Load Raw CSV (Read-Only)
  [02] Count Raw Rows, Blank Rows, Valid Rows & Columns
  [03] Check Duplicates (Full Rows & Dates) & Chronological Order
  [04] Audit Column-Level Missing Values, Formatting Errors & Outliers
  [05] Write Audit Report -> reports/00_csv_data_quality_audit_report.md
================================================================================
"""

import os
import pandas as pd

os.makedirs("reports", exist_ok=True)
RAW_CSV = os.path.join("dataset", "HHS_Unaccompanied_Alien_Children_Program.csv")
REPORT_MD = os.path.join("reports", "00_csv_data_quality_audit_report.md")

# [01] Load raw CSV without modifying it
raw = pd.read_csv(RAW_CSV)
df = raw.dropna(how="all").copy()
df["Date_parsed"] = pd.to_datetime(df["Date"], format="%B %d, %Y", errors="coerce")

# [02] Dimensions & timeline coverage
raw_rows, raw_cols = raw.shape
blank_rows = int(raw.isna().all(axis=1).sum())
valid_rows = len(df)
min_date = df["Date_parsed"].min().date()
max_date = df["Date_parsed"].max().date()
cal_days = (df["Date_parsed"].max() - df["Date_parsed"].min()).days + 1
missing_cal_days = cal_days - valid_rows

# [03] Duplicates & ordering
dup_rows = int(df.duplicated().sum())
dup_dates = int(df["Date"].duplicated().sum())
unparseable_dates = int(df["Date_parsed"].isna().sum())
is_asc = bool(df["Date_parsed"].is_monotonic_increasing)
is_desc = bool(df["Date_parsed"].is_monotonic_decreasing)

# [04] Column-level audit
num_cols = [c for c in raw.columns if c != "Date"]
col_rows = []
for c in num_cols:
    dtype_str = str(df[c].dtype)
    comma_cnt = int(df[c].astype(str).str.contains(",").sum())
    cleaned = pd.to_numeric(
        df[c].astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )
    unparse_cnt = int(cleaned.isna().sum())
    neg_cnt = int((cleaned < 0).sum())
    zero_cnt = int((cleaned == 0).sum())
    q1, q3 = cleaned.quantile(0.25), cleaned.quantile(0.75)
    iqr = q3 - q1
    iqr_out = int(((cleaned < q1 - 1.5 * iqr) | (cleaned > q3 + 1.5 * iqr)).sum())
    raw_nulls = int(raw[c].isna().sum())
    valid_nulls = int(df[c].isna().sum())
    col_rows.append(
        f"| `{c}` | `{dtype_str}` | {raw_nulls} | {valid_nulls} | {comma_cnt} | "
        f"{unparse_cnt} | {neg_cnt} | {zero_cnt} | {iqr_out} | "
        f"{cleaned.min():,.0f} | {cleaned.median():,.1f} | {cleaned.mean():,.2f} | {cleaned.max():,.0f} |"
    )

# [05] Build & save Markdown report
date_raw_nulls = int(raw["Date"].isna().sum())
date_valid_nulls = int(df["Date"].isna().sum())

lines = [
    "# CSV Data Quality & Error Audit Report",
    f"**Source File:** `{RAW_CSV}`",
    "**Audit Status:** Read-Only Inspection (Original CSV Unchanged)",
    "",
    "---",
    "",
    "## 1. Dataset Dimensions",
    "| Metric | Count |",
    "| :--- | ---: |",
    f"| **Raw Rows** | {raw_rows:,} |",
    f"| **Columns** | {raw_cols} |",
    f"| **Completely Blank Trailing Rows** | {blank_rows:,} |",
    f"| **Valid Reporting Rows** | {valid_rows:,} |",
    f"| **Date Range** | {min_date} to {max_date} |",
    f"| **Total Calendar Days in Span** | {cal_days:,} |",
    f"| **Missing Calendar Days (Weekends/Holidays)** | {missing_cal_days:,} |",
    "",
    "---",
    "",
    "## 2. Duplicates & Ordering Check",
    "| Check | Result |",
    "| :--- | :--- |",
    f"| **Exact Duplicate Rows (Valid Data)** | {dup_rows} |",
    f"| **Duplicate Dates** | {dup_dates} |",
    f"| **Unparseable Dates** | {unparseable_dates} |",
    f"| **Sorted Chronologically (Oldest -> Newest)?** | {is_asc} |",
    f"| **Reverse Chronological (Newest -> Oldest)?** | {is_desc} (Requires sorting before modeling) |",
    "",
    "---",
    "",
    "## 3. Column-Level Missing Values, Formatting Errors & Summary Stats",
    "| Column | Raw Dtype | Raw Missing | Valid Missing | Comma-Text Errors | Unparseable | Negatives | Zeros | IQR Outliers | Min | Median | Mean | Max |",
    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    f"| `Date` | `str` | {date_raw_nulls} | {date_valid_nulls} | 0 | {unparseable_dates} | 0 | 0 | 0 | {min_date} | - | - | {max_date} |",
    *col_rows,
    "",
    "---",
    "",
    "## 4. Summary of All Errors Found (Actionable Checklist)",
    "1. **Empty Trailing Rows (450 rows / 2,700 blank cells):** Rows 721-1170 are completely empty and must be dropped.",
    "2. **String-Formatted Numeric Error (720 cells):** `Children in HHS Care` contains commas (e.g., `2,484`) on all 720 valid rows, forcing Python to read it as text (`str`) instead of numeric.",
    "3. **Hidden Time-Series Date Gaps (355 missing days):** Weekends/holidays are omitted from reporting; requires continuous daily reindexing + `is_reported` mask + time-based interpolation.",
    f"4. **Reverse Chronological Order:** Dates run newest-to-oldest ({max_date} down to {min_date}); must be sorted ascending before lag/rolling/forecasting steps.",
    "5. **Column Naming Issue:** `Children apprehended and placed in CBP custody*` contains a trailing asterisk (`*`).",
]

with open(REPORT_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"[SUCCESS] Audit report saved -> {REPORT_MD}")
