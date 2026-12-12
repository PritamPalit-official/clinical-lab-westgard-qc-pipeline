"""Vectorized Clinical Laboratory Westgard Multi-Rule Engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


WESTGARD_RULES = ("1_2s", "1_3s", "2_2s", "R_4s", "4_1s", "10_x")


def evaluate_westgard_rules(qc_df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate 1_2s, 1_3s, 2_2s, R_4s, 4_1s, and 10_x vectorized across analyte and control level.

    Separates Random Imprecision (1_3s, R_4s) from Systematic Calibration / Reagent Drift
    (2_2s, 4_1s, 10_x) and retains 1_2s as a multi-rule warning indicator.
    """
    if qc_df.empty:
        return qc_df.copy()

    df = qc_df.copy()
    if "level" not in df.columns:
        df["level"] = "L1"
    if "run_seq" not in df.columns:
        df["run_seq"] = np.arange(1, len(df) + 1)

    df = df.sort_values(["analyte_code", "level", "run_seq"]).reset_index(drop=True)
    df["z_score"] = (df["measured_val"] - df["target_mean"]) / df["target_sd"]

    grp = df.groupby(["analyte_code", "level"], sort=False)["z_score"]

    # 1_2s: Warning (|z| > 2.0)
    df["rule_1_2s"] = df["z_score"].abs() > 2.0

    # 1_3s: Rejection — random imprecision (|z| > 3.0)
    df["rule_1_3s"] = df["z_score"].abs() > 3.0

    # 2_2s: Rejection — systematic shift (2 consecutive z > +2.0 or z < -2.0 within level)
    z_prev1 = grp.shift(1)
    df["rule_2_2s"] = ((df["z_score"] > 2.0) & (z_prev1 > 2.0)) | (
        (df["z_score"] < -2.0) & (z_prev1 < -2.0)
    )
    df["rule_2_2s"] = df["rule_2_2s"].fillna(False)

    # R_4s: Rejection — intra-run range |z_L1 - z_L2| > 4.0 across levels at same run_seq
    run_stats = (
        df.groupby(["analyte_code", "run_seq"], sort=False)["z_score"]
        .agg(["min", "max", "count"])
        .reset_index()
    )
    run_stats["intra_run_range"] = np.where(
        run_stats["count"] >= 2, run_stats["max"] - run_stats["min"], 0.0
    )
    run_stats["rule_R_4s"] = run_stats["intra_run_range"] > 4.0
    df = df.merge(
        run_stats[["analyte_code", "run_seq", "intra_run_range", "rule_R_4s"]],
        on=["analyte_code", "run_seq"],
        how="left",
    )
    df["rule_R_4s"] = df["rule_R_4s"].fillna(False)

    # 4_1s: Rejection — 4 consecutive runs exceeding +1 SD or -1 SD on same side
    roll4_min = grp.transform(lambda s: s.rolling(window=4, min_periods=4).min())
    roll4_max = grp.transform(lambda s: s.rolling(window=4, min_periods=4).max())
    df["rule_4_1s"] = (roll4_min > 1.0) | (roll4_max < -1.0)
    df["rule_4_1s"] = df["rule_4_1s"].fillna(False)

    # 10_x: Rejection — 10 consecutive runs on same side of target mean
    roll10_min = grp.transform(lambda s: s.rolling(window=10, min_periods=10).min())
    roll10_max = grp.transform(lambda s: s.rolling(window=10, min_periods=10).max())
    df["rule_10_x"] = (roll10_min > 0.0) | (roll10_max < 0.0)
    df["rule_10_x"] = df["rule_10_x"].fillna(False)

    # Separate Random Imprecision vs Systematic Calibration / Reagent Drift
    df["is_random_imprecision"] = df["rule_1_3s"] | df["rule_R_4s"]
    df["is_systematic_drift"] = df["rule_2_2s"] | df["rule_4_1s"] | df["rule_10_x"]
    df["is_rejected"] = df["is_random_imprecision"] | df["is_systematic_drift"]
    df["is_warning_only"] = df["rule_1_2s"] & (~df["is_rejected"])

    conditions = [
        df["is_random_imprecision"] & df["is_systematic_drift"],
        df["is_random_imprecision"],
        df["is_systematic_drift"],
        df["is_warning_only"],
    ]
    statuses = [
        "REJECT_MIXED",
        "REJECT_RANDOM",
        "REJECT_SYSTEMATIC",
        "WARNING_1_2s",
    ]
    categories = [
        "Mixed (Random + Systematic)",
        "Random Imprecision",
        "Systematic Calibration / Reagent Drift",
        "Warning (1_2s)",
    ]
    df["qc_status"] = np.select(conditions, statuses, default="IN_CONTROL")
    df["error_category"] = np.select(conditions, categories, default="In Control")

    def _format_rules(row: pd.Series) -> str:
        active = [r for r in WESTGARD_RULES if bool(row[f"rule_{r}"])]
        return ", ".join(active) if active else "NONE"

    df["triggered_rules"] = df.apply(_format_rules, axis=1)
    return df


def summarize_westgard_results(wg_df: pd.DataFrame) -> dict[str, Any]:
    """Produce structured summary statistics for Westgard rule triggers and error separation."""
    total_records = int(len(wg_df))
    rule_counts = {rule: int(wg_df[f"rule_{rule}"].sum()) for rule in WESTGARD_RULES}

    rejected_count = int(wg_df["is_rejected"].sum())
    warning_only_count = int(wg_df["is_warning_only"].sum())
    in_control_count = int((wg_df["qc_status"] == "IN_CONTROL").sum())
    random_count = int(wg_df["is_random_imprecision"].sum())
    systematic_count = int(wg_df["is_systematic_drift"].sum())
    mixed_count = int((wg_df["qc_status"] == "REJECT_MIXED").sum())

    per_analyte: dict[str, dict[str, Any]] = {}
    for analyte, grp in wg_df.groupby("analyte_code", sort=False):
        per_analyte[str(analyte)] = {
            "total_runs": int(len(grp)),
            "rejected_runs": int(grp["is_rejected"].sum()),
            "warning_only_runs": int(grp["is_warning_only"].sum()),
            "random_imprecision_runs": int(grp["is_random_imprecision"].sum()),
            "systematic_drift_runs": int(grp["is_systematic_drift"].sum()),
            "rules": {r: int(grp[f"rule_{r}"].sum()) for r in WESTGARD_RULES},
            "mean_abs_z": round(float(grp["z_score"].abs().mean()), 4),
            "max_abs_z": round(float(grp["z_score"].abs().max()), 4),
        }

    per_lot: dict[str, dict[str, Any]] = {}
    for lot_id, grp in wg_df.groupby("lot_id", sort=False):
        per_lot[str(lot_id)] = {
            "total_runs": int(len(grp)),
            "rejected_runs": int(grp["is_rejected"].sum()),
            "random_imprecision_runs": int(grp["is_random_imprecision"].sum()),
            "systematic_drift_runs": int(grp["is_systematic_drift"].sum()),
            "mean_z": round(float(grp["z_score"].mean()), 4),
        }

    return {
        "total_qc_records": total_records,
        "in_control_records": in_control_count,
        "warning_only_records": warning_only_count,
        "rejected_records": rejected_count,
        "rejection_rate_pct": round(100.0 * rejected_count / max(total_records, 1), 2),
        "random_imprecision_records": random_count,
        "systematic_drift_records": systematic_count,
        "mixed_rejection_records": mixed_count,
        "rule_trigger_counts": rule_counts,
        "per_analyte": per_analyte,
        "per_lot": per_lot,
    }
