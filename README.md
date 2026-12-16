# Clinical Lab & Diagnostic Analyzer Drift + Westgard Multi-Rule QC Pipeline

**Live Streamlit App:** [https://pritampalit-official-clinical-lab-westgard-qc-pipeli-app-lxbzlr.streamlit.app/](https://pritampalit-official-clinical-lab-westgard-qc-pipeli-app-lxbzlr.streamlit.app/)

An end-to-end clinical laboratory Internal Quality Control (IQC) and patient moving-average analytical drift detection pipeline (`labkit/`), featuring **strict Pydantic v2 instrument-feed contracts**, a **vectorized Westgard Multi-Rule Engine**, **Bull's Algorithm & Truncated Patient EWMA cross-checks**, publication-grade **Levey-Jennings control charts**, and an interactive **Streamlit QC Console**.

---

## Architecture & Key Capabilities

1. **Pydantic v2 Instrument-Feed Contracts & Quarantine (`labkit/contracts.py`)**
   - Validates every IQC and patient biomarker record (`run_id`, `analyte_code`, `lot_id`, `unit`, `ref_low`, `ref_high`, `measured_val`, `target_mean`, `target_sd`).
   - Enforces analyte-specific canonical units (`mg/dL`, `%`, `U/L`), strict reagent lot regex (`^LOT-[A-Z0-9]{4,12}$`), finite positive values, and `ref_low < ref_high`.
   - Quarantines malformed unit, lot, or SD records into `data/processed/qc_quarantined.csv` and `data/processed/patient_quarantined.csv` with exact Pydantic validation error reasons.

2. **Deterministic Multi-Lot Clinical Dataset (`labkit/data_loader.py`)**
   - Auto-loads CSVs from `data/raw/` if present, otherwise deterministically generates (`seed=42`) across **4 clinical analytes** (`Glucose_mg_dL`, `HbA1c_Pct`, `Creatinine_mg_dL`, `ALT_U_L`), **2 control levels** (`L1`, `L2`), **180 sequential daily QC runs**, and **3 reagent lot transitions** (at runs `46`, `91`, and `136` across `LOT-2601A` through `LOT-2604D`), alongside **25,000** patient biomarker records.
   - Injects random imprecision spikes, systematic calibration step-shifts, and progressive reagent-lot drift.

3. **Vectorized Westgard Multi-Rule Engine (`labkit/westgard.py`)**
   - Evaluates all 6 core Westgard rules per analyte and control level:
     - `1_2s` — Warning (`|z| > 2.0`), triggers multi-rule inspection
     - `1_3s` — Rejection: Random Imprecision (`|z| > 3.0`)
     - `R_4s` — Rejection: Random Imprecision (intra-run range `|z_L1 - z_L2| > 4.0`)
     - `2_2s` — Rejection: Systematic Shift (`2` consecutive `z > +2.0` or `z < -2.0`)
     - `4_1s` — Rejection: Systematic Drift (`4` consecutive runs exceeding `+1.0 SD` or `-1.0 SD` on the same side)
     - `10_x` — Rejection: Systematic Drift (`10` consecutive runs on the same side of the target mean)
   - Explicitly separates **Random Imprecision** (`1_3s`, `R_4s`) from **Systematic Calibration / Reagent Drift** (`2_2s`, `4_1s`, `10_x`).

4. **Patient Moving-Average Cross-Check: Bull's Algorithm & Truncated EWMA (`labkit/patient_ewma.py`)**
   - Filters extreme clinical pathology outliers outside physiological truncation bounds `[trunc_low, trunc_high]` prior to smoothing.
   - Runs **Truncated Patient EWMA** (`lambda = 0.25`, `|EWMA Z| > 3.0`) and **Bull's $X_B$ Algorithm** (`|dev| > 4.0%`) to detect inter-QC analytical bias shifts between scheduled QC runs.

---

## Verified Pipeline Readout (`seed=42`, `assets/readout_snapshot.json`)

| Metric | Verified Value |
| --- | --- |
| Validated IQC Records | **1,440** (`4` analytes × `2` levels × `180` runs) |
| Quarantined IQC Records | **12** (of `1,452` raw) |
| Validated Patient Records | **25,000** (`6,250` per analyte) |
| Quarantined Patient Records | **16** (of `25,016` raw) |
| In-Control IQC Records | **1,212** |
| Warning-Only (`1_2s`) Records | **3** (`53` total `1_2s` triggers) |
| Westgard Rejected IQC Records | **225** (`15.62%` of validated IQC) |
| Random Imprecision (`1_3s` / `R_4s`) | **13** records |
| Systematic Calibration / Lot Drift (`2_2s` / `4_1s` / `10_x`) | **213** records (`1` mixed overlap) |
| Patient Outliers Excluded (Truncation) | **770** (of `25,000`; `24,230` retained) |
| Bull's / EWMA Analytical Bias Alerts | **166** run-analyte pairs (`151` EWMA, `141` Bull's) |

### Westgard Rule Trigger Breakdown

| Rule | Classification | Trigger Count |
| --- | --- | ---: |
| `1_2s` | Warning (multi-rule check) | **53** |
| `1_3s` | Rejection — Random Imprecision | **3** |
| `R_4s` | Rejection — Random Imprecision (intra-run range) | **12** |
| `2_2s` | Rejection — Systematic Shift | **28** |
| `4_1s` | Rejection — Systematic Drift | **172** |
| `10_x` | Rejection — Systematic Drift | **175** |

### Patient Moving-Average Cross-Check Summary

| Analyte | Truncated Kept | Outliers Excluded | EWMA Alert Runs | Bull's Alert Runs | Combined Alert Runs | Max `|EWMA Z|` | Bull's Max Dev |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Glucose_mg_dL` | 6,092 | 158 | 57 | 45 | **57** | 23.865 | 23.142% |
| `HbA1c_Pct` | 6,065 | 185 | 34 | 30 | **34** | 21.089 | 12.054% |
| `Creatinine_mg_dL` | 6,093 | 157 | 30 | 25 | **31** | 22.456 | 25.426% |
| `ALT_U_L` | 5,980 | 270 | 30 | 41 | **44** | 15.760 | 34.785% |

---

## Visual Diagnostics

![Levey-Jennings Control Charts](images/levey_jennings_panel.png)
![Westgard Error Breakdown](images/westgard_error_breakdown.png)
![Patient EWMA and Bull's Drift Cross-Check](images/patient_ewma_bulls_drift.png)

---

## Quickstart & Verification

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Execute full pipeline (validates feeds, runs Westgard & Bull's/EWMA, generates charts & snapshot)
python -m labkit.pipeline

# Run pytest suite (9 tests covering Pydantic contracts, all 6 Westgard rules, Bull's/EWMA, invariants)
pytest -v

# Launch interactive Streamlit Levey-Jennings & Westgard QC Console
streamlit run app.py
```

Latest verification (`pytest -v`): **9 passed in 4.18s**.
