"""End-to-end Clinical Lab Westgard Multi-Rule QC & Patient Moving-Average Pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from labkit.charts import generate_all_charts
from labkit.contracts import ANALYTE_SPECS, validate_patient_records, validate_qc_records
from labkit.data_loader import LOT_SCHEDULE, LOT_TRANSITION_RUNS, load_or_generate_raw_data
from labkit.patient_ewma import compute_patient_moving_averages
from labkit.westgard import evaluate_westgard_rules, summarize_westgard_results


def run_pipeline(
    project_root: Path | str = Path("."),
    seed: int = 42,
) -> dict[str, Any]:
    """Execute ingestion, Pydantic v2 validation, Westgard engine, Bull's/EWMA cross-check, charts, and snapshot."""
    root = Path(project_root)
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    images_dir = root / "images"
    assets_dir = root / "assets"

    processed_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load or deterministically generate raw datasets
    raw_qc_df, raw_pt_df, data_source = load_or_generate_raw_data(raw_dir=raw_dir, seed=seed)

    # 2. Validate through strict Pydantic v2 contracts and quarantine malformed records
    valid_qc_df, quarantined_qc_df = validate_qc_records(raw_qc_df)
    valid_pt_df, quarantined_pt_df = validate_patient_records(raw_pt_df)

    # 3. Run Vectorized Westgard Multi-Rule Engine
    wg_df = evaluate_westgard_rules(valid_qc_df)
    wg_summary = summarize_westgard_results(wg_df)

    # 4. Run Patient Moving-Average Cross-Check (Bull's Algorithm & Truncated EWMA)
    ewma_df, ewma_summary = compute_patient_moving_averages(valid_pt_df)

    # 5. Persist processed datasets
    wg_df.to_csv(processed_dir / "westgard_results.csv", index=False)
    quarantined_qc_df.to_csv(processed_dir / "qc_quarantined.csv", index=False)
    valid_pt_df.to_csv(processed_dir / "patient_validated.csv", index=False)
    quarantined_pt_df.to_csv(processed_dir / "patient_quarantined.csv", index=False)
    ewma_df.to_csv(processed_dir / "patient_ewma_results.csv", index=False)

    # 6. Render Levey-Jennings, Westgard breakdown, and Bull's/EWMA charts
    chart_paths = generate_all_charts(wg_df, ewma_df, ewma_summary, out_dir=images_dir)

    # 7. Export verified snapshot JSON
    quarantine_reasons_qc = (
        quarantined_qc_df["quarantine_reason"].tolist() if not quarantined_qc_df.empty else []
    )
    snapshot: dict[str, Any] = {
        "pipeline_version": "1.0.0",
        "seed": seed,
        "data_source": data_source,
        "configuration": {
            "analytes": list(ANALYTE_SPECS.keys()),
            "control_levels_per_analyte": 2,
            "sequential_daily_runs": int(valid_qc_df["run_seq"].nunique()) if not valid_qc_df.empty else 0,
            "reagent_lot_count": len(LOT_SCHEDULE),
            "reagent_lot_transitions": len(LOT_TRANSITION_RUNS),
            "lot_transition_runs": LOT_TRANSITION_RUNS,
            "lot_schedule": [
                {"start_run": s, "end_run": e, "lot_id": lid} for s, e, lid in LOT_SCHEDULE
            ],
        },
        "contracts_and_quarantine": {
            "raw_qc_records": int(len(raw_qc_df)),
            "validated_qc_records": int(len(valid_qc_df)),
            "quarantined_qc_records": int(len(quarantined_qc_df)),
            "raw_patient_records": int(len(raw_pt_df)),
            "validated_patient_records": int(len(valid_pt_df)),
            "quarantined_patient_records": int(len(quarantined_pt_df)),
            "sample_qc_quarantine_reasons": quarantine_reasons_qc[:5],
        },
        "westgard_summary": wg_summary,
        "patient_ewma_bulls_summary": ewma_summary,
        "artifacts": {
            "charts": [Path(p).name for p in chart_paths],
        },
    }

    snapshot_path = assets_dir / "readout_snapshot.json"
    snapshot_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    return snapshot


def main() -> None:
    snapshot = run_pipeline()
    wg = snapshot["westgard_summary"]
    cq = snapshot["contracts_and_quarantine"]
    pe = snapshot["patient_ewma_bulls_summary"]
    print(
        f"[labkit.pipeline] Validated QC={cq['validated_qc_records']} (Quarantined={cq['quarantined_qc_records']}) | "
        f"Patients={cq['validated_patient_records']} (Quarantined={cq['quarantined_patient_records']})"
    )
    print(
        f"[labkit.pipeline] Westgard Rejections={wg['rejected_records']} ({wg['rejection_rate_pct']}%) | "
        f"Random={wg['random_imprecision_records']} | Systematic={wg['systematic_drift_records']} | "
        f"Rules={wg['rule_trigger_counts']}"
    )
    print(
        f"[labkit.pipeline] Bull's/EWMA Alerts={pe['total_combined_bias_alert_run_analyte_pairs']} | "
        f"Clinical Outliers Excluded={pe['total_clinical_outliers_excluded']}"
    )


if __name__ == "__main__":
    main()
