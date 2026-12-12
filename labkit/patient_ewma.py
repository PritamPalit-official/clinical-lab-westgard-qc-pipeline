"""Patient Moving-Average Cross-Check (Bull's Algorithm & Truncated EWMA) for inter-QC bias detection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from labkit.contracts import ANALYTE_SPECS


def compute_patient_moving_averages(
    patient_df: pd.DataFrame,
    ewma_lambda: float = 0.25,
    z_threshold: float = 3.0,
    bulls_pct_threshold: float = 4.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute Bull's Algorithm (X_B) and Truncated Patient EWMA per analyte and run_seq.

    Extreme clinical outliers outside [trunc_low, trunc_high] are excluded prior to
    smoothing so acute pathology does not trigger false analytical bias alerts.
    """
    if patient_df.empty:
        return pd.DataFrame(), {"total_patient_records": 0, "per_analyte": {}}

    records: list[dict[str, Any]] = []
    per_analyte_summary: dict[str, Any] = {}

    for analyte, grp in patient_df.groupby("analyte_code", sort=False):
        spec = ANALYTE_SPECS[str(analyte)]
        trunc_low = float(spec["trunc_low"])
        trunc_high = float(spec["trunc_high"])
        mu_0 = float(spec["patient_mean"])
        sigma_0 = float(spec["patient_sd"])

        grp_sorted = grp.sort_values("run_seq")
        ewma_val = mu_0
        bulls_xb = mu_0

        total_kept = 0
        total_excluded = 0
        analyte_rows: list[dict[str, Any]] = []

        for step_idx, (run_seq, day_grp) in enumerate(grp_sorted.groupby("run_seq", sort=True), start=1):
            vals = day_grp["measured_val"].to_numpy(dtype=float)
            n_total = int(len(vals))
            kept = vals[(vals >= trunc_low) & (vals <= trunc_high)]
            n_kept = int(len(kept))
            n_excluded = n_total - n_kept
            total_kept += n_kept
            total_excluded += n_excluded

            lot_id = str(day_grp["lot_id"].iloc[0])
            run_date = str(day_grp["run_date"].iloc[0]) if "run_date" in day_grp.columns else ""

            if n_kept == 0:
                daily_mean = ewma_val
                n_eff = 1
            else:
                daily_mean = float(np.mean(kept))
                n_eff = n_kept

                # Truncated Patient EWMA update
                ewma_val = ewma_lambda * daily_mean + (1.0 - ewma_lambda) * ewma_val

                # Bull's Algorithm (X_B): dampened signed-square-root batch update
                diffs = kept - bulls_xb
                signed_sqrt_mean = float(np.mean(np.sign(diffs) * np.sqrt(np.abs(diffs))))
                bulls_xb = bulls_xb + float(np.sign(signed_sqrt_mean)) * (signed_sqrt_mean ** 2)

            # Asymptotic & exact finite-horizon EWMA standard error
            ewma_var_factor = (ewma_lambda / (2.0 - ewma_lambda)) * (
                1.0 - (1.0 - ewma_lambda) ** (2 * step_idx)
            )
            ewma_se = (sigma_0 / np.sqrt(max(n_eff, 1))) * np.sqrt(ewma_var_factor)
            ewma_z = float((ewma_val - mu_0) / max(ewma_se, 1e-9))

            bulls_pct_dev = float(100.0 * (bulls_xb - mu_0) / mu_0)
            ewma_alert = abs(ewma_z) > z_threshold
            bulls_alert = abs(bulls_pct_dev) > bulls_pct_threshold
            bias_alert = ewma_alert or bulls_alert

            row = {
                "analyte_code": str(analyte),
                "run_seq": int(run_seq),
                "run_date": run_date,
                "lot_id": lot_id,
                "n_total_patients": n_total,
                "n_truncated_kept": n_kept,
                "n_outliers_excluded": n_excluded,
                "baseline_mean": mu_0,
                "baseline_sd": sigma_0,
                "daily_truncated_mean": round(daily_mean, 4),
                "ewma_mean": round(ewma_val, 4),
                "ewma_z": round(ewma_z, 4),
                "bulls_xb": round(bulls_xb, 4),
                "bulls_pct_dev": round(bulls_pct_dev, 4),
                "ewma_shift_alert": bool(ewma_alert),
                "bulls_shift_alert": bool(bulls_alert),
                "patient_bias_alert": bool(bias_alert),
            }
            analyte_rows.append(row)
            records.append(row)

        analyte_df = pd.DataFrame(analyte_rows)
        alert_runs = analyte_df.loc[analyte_df["patient_bias_alert"], "run_seq"].tolist()
        per_analyte_summary[str(analyte)] = {
            "total_records": int(len(grp)),
            "truncated_kept": int(total_kept),
            "clinical_outliers_excluded": int(total_excluded),
            "ewma_alert_runs": int(analyte_df["ewma_shift_alert"].sum()),
            "bulls_alert_runs": int(analyte_df["bulls_shift_alert"].sum()),
            "combined_bias_alert_runs": int(analyte_df["patient_bias_alert"].sum()),
            "first_alert_run_seq": int(alert_runs[0]) if alert_runs else None,
            "max_abs_ewma_z": round(float(analyte_df["ewma_z"].abs().max()), 3),
            "max_abs_bulls_pct_dev": round(float(analyte_df["bulls_pct_dev"].abs().max()), 3),
        }

    result_df = pd.DataFrame(records).sort_values(["analyte_code", "run_seq"]).reset_index(drop=True)
    summary = {
        "total_patient_records": int(len(patient_df)),
        "total_truncated_kept": int(sum(v["truncated_kept"] for v in per_analyte_summary.values())),
        "total_clinical_outliers_excluded": int(
            sum(v["clinical_outliers_excluded"] for v in per_analyte_summary.values())
        ),
        "total_ewma_alert_run_analyte_pairs": int(result_df["ewma_shift_alert"].sum()),
        "total_bulls_alert_run_analyte_pairs": int(result_df["bulls_shift_alert"].sum()),
        "total_combined_bias_alert_run_analyte_pairs": int(result_df["patient_bias_alert"].sum()),
        "ewma_lambda": ewma_lambda,
        "ewma_z_threshold": z_threshold,
        "bulls_pct_threshold": bulls_pct_threshold,
        "per_analyte": per_analyte_summary,
    }
    return result_df, summary
