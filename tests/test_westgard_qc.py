"""Pytest verification suite for Pydantic contracts, Westgard multi-rules, Bull's/EWMA, and full pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from labkit.contracts import ANALYTE_SPECS, QCRecord, validate_qc_records
from labkit.data_loader import generate_synthetic_datasets
from labkit.patient_ewma import compute_patient_moving_averages
from labkit.pipeline import run_pipeline
from labkit.westgard import evaluate_westgard_rules


def _make_qc_df(z_l1: list[float], z_l2: list[float] | None = None, analyte: str = "Glucose_mg_dL") -> pd.DataFrame:
    spec = ANALYTE_SPECS[analyte]
    rows = []
    for idx, z1 in enumerate(z_l1, start=1):
        m1 = spec["qc_levels"]["L1"]["target_mean"]
        sd1 = spec["qc_levels"]["L1"]["target_sd"]
        rows.append(
            {
                "run_id": f"TEST-{idx:03d}-L1",
                "analyte_code": analyte,
                "lot_id": "LOT-2601A",
                "unit": spec["unit"],
                "ref_low": spec["ref_low"],
                "ref_high": spec["ref_high"],
                "measured_val": m1 + z1 * sd1,
                "target_mean": m1,
                "target_sd": sd1,
                "level": "L1",
                "run_seq": idx,
                "run_date": f"2026-01-{idx:02d}" if idx <= 28 else "2026-02-01",
            }
        )
        if z_l2 is not None:
            z2 = z_l2[idx - 1]
            m2 = spec["qc_levels"]["L2"]["target_mean"]
            sd2 = spec["qc_levels"]["L2"]["target_sd"]
            rows.append(
                {
                    "run_id": f"TEST-{idx:03d}-L2",
                    "analyte_code": analyte,
                    "lot_id": "LOT-2601A",
                    "unit": spec["unit"],
                    "ref_low": spec["ref_low"],
                    "ref_high": spec["ref_high"],
                    "measured_val": m2 + z2 * sd2,
                    "target_mean": m2,
                    "target_sd": sd2,
                    "level": "L2",
                    "run_seq": idx,
                    "run_date": f"2026-01-{idx:02d}" if idx <= 28 else "2026-02-01",
                }
            )
    return pd.DataFrame(rows)


def test_pydantic_contract_rejects_malformed_unit_and_lot() -> None:
    valid_payload = {
        "run_id": "QC-001-GLU-L1",
        "analyte_code": "Glucose_mg_dL",
        "lot_id": "LOT-2601A",
        "unit": "mg/dL",
        "ref_low": 70.0,
        "ref_high": 99.0,
        "measured_val": 92.5,
        "target_mean": 92.0,
        "target_sd": 2.2,
        "level": "L1",
        "run_seq": 1,
    }
    rec = QCRecord.model_validate(valid_payload)
    assert rec.analyte_code == "Glucose_mg_dL"

    # Unit mismatch
    bad_unit = {**valid_payload, "unit": "mmol/L"}
    with pytest.raises(ValidationError):
        QCRecord.model_validate(bad_unit)

    # Malformed lot ID
    bad_lot = {**valid_payload, "lot_id": "BAD_LOT"}
    with pytest.raises(ValidationError):
        QCRecord.model_validate(bad_lot)

    # Negative SD
    bad_sd = {**valid_payload, "target_sd": -1.5}
    with pytest.raises(ValidationError):
        QCRecord.model_validate(bad_sd)

    # Inverted ref range
    bad_ref = {**valid_payload, "ref_low": 120.0, "ref_high": 90.0}
    with pytest.raises(ValidationError):
        QCRecord.model_validate(bad_ref)

    # Quarantine dataframe splits valid vs malformed cleanly
    df = pd.DataFrame([valid_payload, bad_unit, bad_lot])
    valid_df, quarantined_df = validate_qc_records(df)
    assert len(valid_df) == 1
    assert len(quarantined_df) == 2
    assert "quarantine_reason" in quarantined_df.columns


def test_westgard_1_2s_warning_only() -> None:
    df = _make_qc_df([0.2, 2.35, -0.1])
    res = evaluate_westgard_rules(df)
    assert bool(res.loc[1, "rule_1_2s"]) is True
    assert bool(res.loc[1, "is_warning_only"]) is True
    assert bool(res.loc[1, "is_rejected"]) is False
    assert res.loc[1, "qc_status"] == "WARNING_1_2s"


def test_westgard_1_3s_random_rejection() -> None:
    df = _make_qc_df([0.1, -3.25, 0.3])
    res = evaluate_westgard_rules(df)
    assert bool(res.loc[1, "rule_1_3s"]) is True
    assert bool(res.loc[1, "is_random_imprecision"]) is True
    assert bool(res.loc[1, "is_systematic_drift"]) is False
    assert res.loc[1, "qc_status"] == "REJECT_RANDOM"


def test_westgard_2_2s_systematic_rejection() -> None:
    # Two consecutive z > +2.0 triggers 2_2s systematic rejection
    df_pos = _make_qc_df([0.0, 2.15, 2.25, 0.0])
    res_pos = evaluate_westgard_rules(df_pos)
    assert bool(res_pos.loc[1, "rule_2_2s"]) is False
    assert bool(res_pos.loc[2, "rule_2_2s"]) is True
    assert bool(res_pos.loc[2, "is_systematic_drift"]) is True
    assert res_pos.loc[2, "qc_status"] == "REJECT_SYSTEMATIC"

    # Two consecutive z < -2.0 triggers 2_2s systematic rejection
    df_neg = _make_qc_df([0.0, -2.10, -2.40])
    res_neg = evaluate_westgard_rules(df_neg)
    assert bool(res_neg.loc[2, "rule_2_2s"]) is True

    # Opposite signs (+2.2 then -2.2) must NOT trigger 2_2s
    df_opp = _make_qc_df([2.20, -2.20])
    res_opp = evaluate_westgard_rules(df_opp)
    assert bool(res_opp["rule_2_2s"].any()) is False


def test_westgard_r_4s_intra_run_range_rejection() -> None:
    df = _make_qc_df(z_l1=[0.2, 2.25, 0.1], z_l2=[-0.1, -2.15, 0.2])
    res = evaluate_westgard_rules(df)
    run2 = res[res["run_seq"] == 2]
    assert bool(run2["rule_R_4s"].all()) is True
    assert bool(run2["is_random_imprecision"].all()) is True
    assert (run2["qc_status"] == "REJECT_RANDOM").all()

    run1 = res[res["run_seq"] == 1]
    assert bool(run1["rule_R_4s"].any()) is False


def test_westgard_4_1s_systematic_drift() -> None:
    df = _make_qc_df([0.3, 1.15, 1.25, 1.40, 1.18, -0.2])
    res = evaluate_westgard_rules(df)
    assert bool(res.loc[3, "rule_4_1s"]) is False
    assert bool(res.loc[4, "rule_4_1s"]) is True
    assert bool(res.loc[4, "is_systematic_drift"]) is True
    assert res.loc[4, "qc_status"] == "REJECT_SYSTEMATIC"


def test_westgard_10_x_systematic_shift() -> None:
    # 10 consecutive values strictly > 0.0 (all below +1.0 so only 10_x triggers)
    z_seq = [-0.2] + [0.45] * 10
    df = _make_qc_df(z_seq)
    res = evaluate_westgard_rules(df)
    assert bool(res.loc[9, "rule_10_x"]) is False
    assert bool(res.loc[10, "rule_10_x"]) is True
    assert bool(res.loc[10, "rule_4_1s"]) is False
    assert bool(res.loc[10, "is_systematic_drift"]) is True


def test_bulls_ewma_truncation_and_shift_detection() -> None:
    spec = ANALYTE_SPECS["Glucose_mg_dL"]
    rows = []
    # Days 1-10: baseline stable + extreme clinical outliers (> trunc_high) that must be filtered
    # Days 11-20: +22 mg/dL analytical shift across patient cohort
    for day in range(1, 21):
        shift = 0.0 if day <= 10 else 22.0
        for i in range(30):
            val = spec["patient_mean"] + shift + ((i % 5) - 2) * 3.0
            if i == 0 and day <= 10:
                val = 450.0  # Extreme DKA outlier outside trunc_high (220.0)
            rows.append(
                {
                    "patient_id": f"PT-{day:02d}-{i:02d}",
                    "analyte_code": "Glucose_mg_dL",
                    "lot_id": "LOT-2601A",
                    "unit": spec["unit"],
                    "ref_low": spec["ref_low"],
                    "ref_high": spec["ref_high"],
                    "measured_val": val,
                    "run_seq": day,
                    "run_date": f"2026-01-{day:02d}",
                }
            )
    pt_df = pd.DataFrame(rows)
    ewma_df, summary = compute_patient_moving_averages(pt_df)

    # Baseline days 1-10 must remain free of false alerts despite 450 mg/dL outlier
    baseline = ewma_df[ewma_df["run_seq"] <= 10]
    assert bool(baseline["patient_bias_alert"].any()) is False
    assert summary["per_analyte"]["Glucose_mg_dL"]["clinical_outliers_excluded"] == 10

    # Shifted days 11-20 must trigger EWMA & Bull's bias alert
    shifted = ewma_df[ewma_df["run_seq"] >= 13]
    assert bool(shifted["ewma_shift_alert"].all()) is True
    assert bool(shifted["bulls_shift_alert"].any()) is True


def test_full_pipeline_invariants_and_determinism(tmp_path: Path) -> None:
    # Build minimal directory tree in tmp_path
    snap1 = run_pipeline(project_root=tmp_path, seed=42)
    snap2 = json.loads((tmp_path / "assets" / "readout_snapshot.json").read_text(encoding="utf-8"))

    assert snap1 == snap2
    assert snap1["configuration"]["sequential_daily_runs"] == 180
    assert snap1["configuration"]["reagent_lot_transitions"] == 3
    assert len(snap1["configuration"]["analytes"]) == 4

    cq = snap1["contracts_and_quarantine"]
    assert cq["validated_qc_records"] == 4 * 2 * 180  # 1,440
    assert cq["quarantined_qc_records"] == 12
    assert cq["validated_patient_records"] == 25_000
    assert cq["quarantined_patient_records"] == 16

    # All 6 Westgard rules must have triggered deterministically
    rule_counts = snap1["westgard_summary"]["rule_trigger_counts"]
    for rule in ("1_2s", "1_3s", "2_2s", "R_4s", "4_1s", "10_x"):
        assert rule_counts[rule] > 0, f"Expected non-zero triggers for {rule}"

    assert snap1["westgard_summary"]["random_imprecision_records"] > 0
    assert snap1["westgard_summary"]["systematic_drift_records"] > 0
    assert snap1["patient_ewma_bulls_summary"]["total_combined_bias_alert_run_analyte_pairs"] > 0

    for chart_name in snap1["artifacts"]["charts"]:
        assert (tmp_path / "images" / chart_name).exists()
