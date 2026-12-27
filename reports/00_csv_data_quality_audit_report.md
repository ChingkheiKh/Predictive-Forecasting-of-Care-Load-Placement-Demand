# CSV Data Quality & Error Audit Report
**Source File:** `data\HHS_Unaccompanied_Alien_Children_Program.csv`
**Audit Status:** Read-Only Inspection (Original CSV Unchanged)

---

## 1. Dataset Dimensions
| Metric | Count |
| :--- | ---: |
| **Raw Rows** | 1,170 |
| **Columns** | 6 |
| **Completely Blank Trailing Rows** | 450 |
| **Valid Reporting Rows** | 720 |
| **Date Range** | 2023-01-12 to 2025-12-21 |
| **Total Calendar Days in Span** | 1,075 |
| **Missing Calendar Days (Weekends/Holidays)** | 355 |

---

## 2. Duplicates & Ordering Check
| Check | Result |
| :--- | :--- |
| **Exact Duplicate Rows (Valid Data)** | 0 |
| **Duplicate Dates** | 0 |
| **Unparseable Dates** | 0 |
| **Sorted Chronologically (Oldest -> Newest)?** | False |
| **Reverse Chronological (Newest -> Oldest)?** | True (Requires sorting before modeling) |

---

## 3. Column-Level Missing Values, Formatting Errors & Summary Stats
| Column | Raw Dtype | Raw Missing | Valid Missing | Comma-Text Errors | Unparseable | Negatives | Zeros | IQR Outliers | Min | Median | Mean | Max |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Date` | `str` | 450 | 0 | 0 | 0 | 0 | 0 | 0 | 2023-01-12 | - | - | 2025-12-21 |
| `Children apprehended and placed in CBP custody*` | `float64` | 450 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 99.0 | 93.52 | 333 |
| `Children in CBP custody` | `float64` | 450 | 0 | 0 | 0 | 0 | 0 | 0 | 7 | 193.0 | 171.49 | 531 |
| `Children transferred out of CBP custody` | `float64` | 450 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 157.0 | 128.67 | 440 |
| `Children in HHS Care` | `str` | 450 | 0 | 720 | 0 | 0 | 0 | 0 | 1,972 | 6,406.5 | 6,061.27 | 11,516 |
| `Children discharged from HHS Care` | `float64` | 450 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 181.0 | 173.41 | 505 |

---

## 4. Summary of All Errors Found (Actionable Checklist)
1. **Empty Trailing Rows (450 rows / 2,700 blank cells):** Rows 721-1170 are completely empty and must be dropped.
2. **String-Formatted Numeric Error (720 cells):** `Children in HHS Care` contains commas (e.g., `2,484`) on all 720 valid rows, forcing Python to read it as text (`str`) instead of numeric.
3. **Hidden Time-Series Date Gaps (355 missing days):** Weekends/holidays are omitted from reporting; requires continuous daily reindexing + `is_reported` mask + time-based interpolation.
4. **Reverse Chronological Order:** Dates run newest-to-oldest (2025-12-21 down to 2023-01-12); must be sorted ascending before lag/rolling/forecasting steps.
5. **Column Naming Issue:** `Children apprehended and placed in CBP custody*` contains a trailing asterisk (`*`).