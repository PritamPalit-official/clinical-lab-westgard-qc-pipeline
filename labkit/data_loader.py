"""Deterministic clinical IQC & patient biomarker dataset loader/generator (seed=42)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from labkit.contracts import ANALYTE_SPECS

LOT_SCHEDULE: list[tuple[int, int, str]] = [
    (1, 45, "LOT-2601A"),
    (46, 90, "LOT-2602B"),
    (91, 135, "LOT-2603C"),
    (136, 180, "LOT-2604D"),
]

LOT_TRANSITION_RUNS: list[int] = [46, 91, 136]


def get_lot_for_run(run_seq: int) -> str:
    """Return the active reagent lot ID for a sequential run index (1..180)."""
    for start_run, end_run, lot_id in LOT_SCHEDULE:
        if start_run <= run_seq <= end_run:
            return lot_id
    return LOT_SCHEDULE[-1][2]


def _inject_qc_z_offset(analyte: str, level: str, run_seq: int) -> float:
    """Deterministic z-score bias/spike schedule simulating drift, shifts, and random imprecision."""
    if analyte == "Glucose_mg_dL":
        if run_seq == 33 and level == "L1":
            return 3.45  # 1_3s random imprecision spike
        if run_seq == 34:
            return 2.35 if level == "L1" else -2.25  # R_4s intra-run split
        if 62 <= run_seq <= 75:
            return 1.75 if run_seq not in (68, 69) else 2.45  # systematic calibration shift (2_2s, 4_1s, 10_x)
        if 136 <= run_seq <= 165:
            # Progressive reagent-lot drift from 0.25 SD to 2.50 SD
            return 0.25 + 2.25 * ((run_seq - 136) / 29.0)

    elif analyte == "HbA1c_Pct":
        if run_seq == 52 and level == "L2":
            return -3.35  # 1_3s random spike
        if 91 <= run_seq <= 118:
            # Negative systematic shift upon Lot 3 transition
            return -1.65 if run_seq not in (103, 104) else -2.35
        if run_seq == 158:
            return -2.22 if level == "L1" else 2.28  # R_4s intra-run split

    elif analyte == "Creatinine_mg_dL":
        if 46 <= run_seq <= 72:
            # Progressive reagent-lot drift in Lot 2
            return 0.30 + 2.15 * ((run_seq - 46) / 26.0)
        if run_seq == 121 and level == "L1":
            return 3.30  # 1_3s random spike
        if 148 <= run_seq <= 150:
            return -2.28  # 2_2s negative shift

    elif analyte == "ALT_U_L":
        if run_seq == 28:
            return 2.24 if level == "L1" else -2.18  # R_4s intra-run split
        if 105 <= run_seq <= 126:
            return -1.55 if run_seq not in (114, 115) else -2.30  # systematic negative shift
        if run_seq == 168 and level == "L2":
            return 3.52  # 1_3s random spike

    return 0.0


def _inject_patient_analytical_bias(analyte: str, run_seq: int) -> float:
    """Analytical fractional/additive bias in patient samples matching inter-QC and lot drift."""
    spec = ANALYTE_SPECS[analyte]
    p_sd = spec["patient_sd"]

    if analyte == "Glucose_mg_dL":
        if 59 <= run_seq <= 76:
            return 1.35 * p_sd  # Starts 3 runs before QC shift detection window -> inter-QC catch
        if 136 <= run_seq <= 165:
            return (0.20 + 1.45 * ((run_seq - 136) / 29.0)) * p_sd

    elif analyte == "HbA1c_Pct":
        if 90 <= run_seq <= 118:
            return -1.25 * p_sd

    elif analyte == "Creatinine_mg_dL":
        if 46 <= run_seq <= 72:
            return (0.25 + 1.35 * ((run_seq - 46) / 26.0)) * p_sd

    elif analyte == "ALT_U_L":
        if 103 <= run_seq <= 126:
            return -1.15 * p_sd

    return 0.0


def generate_synthetic_datasets(
    seed: int = 42,
    n_runs: int = 180,
    n_patient_records: int = 25_000,
    inject_malformed: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically generate multi-lot IQC runs and 25,000 patient biomarker records."""
    rng = np.random.default_rng(seed)
    start_date = date(2026, 1, 1)

    qc_rows: list[dict] = []
    for run_seq in range(1, n_runs + 1):
        run_dt = (start_date + timedelta(days=run_seq - 1)).isoformat()
        lot_id = get_lot_for_run(run_seq)
        for analyte, spec in ANALYTE_SPECS.items():
            for level in ("L1", "L2"):
                lvl_spec = spec["qc_levels"][level]
                target_mean = lvl_spec["target_mean"]
                target_sd = lvl_spec["target_sd"]

                # Controlled baseline noise (sigma ~ 0.62) so baseline stays clean in-control
                z_noise = float(rng.normal(0.0, 0.58))
                # Clamp pure random noise unless explicitly injected so rule triggers are sharp
                z_noise = float(np.clip(z_noise, -1.75, 1.75))
                z_offset = _inject_qc_z_offset(analyte, level, run_seq)

                if z_offset != 0.0:
                    # Add gentle realistic jitter around injected offset
                    z_total = z_offset + float(rng.normal(0.0, 0.14))
                else:
                    z_total = z_noise

                measured_val = max(0.01, round(target_mean + z_total * target_sd, 4))
                short_code = analyte.split("_")[0].upper()
                qc_rows.append(
                    {
                        "run_id": f"QC-{run_seq:03d}-{short_code}-{level}",
                        "analyte_code": analyte,
                        "lot_id": lot_id,
                        "unit": spec["unit"],
                        "ref_low": spec["ref_low"],
                        "ref_high": spec["ref_high"],
                        "measured_val": measured_val,
                        "target_mean": target_mean,
                        "target_sd": target_sd,
                        "level": level,
                        "run_seq": run_seq,
                        "run_date": run_dt,
                    }
                )

    if inject_malformed:
        # Inject 12 deterministic malformed analyzer records for Pydantic v2 quarantine testing
        malformed_qc = [
            {
                "run_id": "QC-ERR-001",
                "analyte_code": "Glucose_mg_dL",
                "lot_id": "LOT-2601A",
                "unit": "mmol/L",  # Wrong unit
                "ref_low": 70.0,
                "ref_high": 99.0,
                "measured_val": 5.1,
                "target_mean": 92.0,
                "target_sd": 2.2,
                "level": "L1",
                "run_seq": 12,
                "run_date": "2026-01-12",
            },
            {
                "run_id": "QC-ERR-002",
                "analyte_code": "HbA1c_Pct",
                "lot_id": "BAD_LOT_00",  # Malformed lot ID
                "unit": "%",
                "ref_low": 4.0,
                "ref_high": 5.6,
                "measured_val": 5.3,
                "target_mean": 5.3,
                "target_sd": 0.12,
                "level": "L1",
                "run_seq": 27,
                "run_date": "2026-01-27",
            },
            {
                "run_id": "QC-ERR-003",
                "analyte_code": "Creatinine_mg_dL",
                "lot_id": "LOT-2602B",
                "unit": "mg/dL",
                "ref_low": 0.60,
                "ref_high": 1.30,
                "measured_val": 0.91,
                "target_mean": 0.90,
                "target_sd": -0.03,  # Invalid negative SD
                "level": "L1",
                "run_seq": 55,
                "run_date": "2026-02-24",
            },
            {
                "run_id": "QC-ERR-004",
                "analyte_code": "ALT_U_L",
                "lot_id": "LOT-2603C",
                "unit": "IU/mL",  # Wrong unit
                "ref_low": 7.0,
                "ref_high": 56.0,
                "measured_val": 32.5,
                "target_mean": 32.0,
                "target_sd": 1.6,
                "level": "L1",
                "run_seq": 98,
                "run_date": "2026-04-08",
            },
            {
                "run_id": "QC-ERR-005",
                "analyte_code": "Glucose_mg_dL",
                "lot_id": "UNKNOWN",  # Malformed lot ID
                "unit": "mg/dL",
                "ref_low": 70.0,
                "ref_high": 99.0,
                "measured_val": 244.0,
                "target_mean": 245.0,
                "target_sd": 5.5,
                "level": "L2",
                "run_seq": 102,
                "run_date": "2026-04-12",
            },
            {
                "run_id": "QC-ERR-006",
                "analyte_code": "Creatinine_mg_dL",
                "lot_id": "LOT-2603C",
                "unit": "mg/dL",
                "ref_low": 1.50,  # Inverted reference range
                "ref_high": 1.30,
                "measured_val": 4.82,
                "target_mean": 4.80,
                "target_sd": 0.14,
                "level": "L2",
                "run_seq": 115,
                "run_date": "2026-04-25",
            },
            {
                "run_id": "QC-ERR-007",
                "analyte_code": "HbA1c_Pct",
                "lot_id": "LOT-2604D",
                "unit": "mmol/mol",  # Wrong unit (IFCC instead of NGSP %)
                "ref_low": 4.0,
                "ref_high": 5.6,
                "measured_val": 34.0,
                "target_mean": 5.3,
                "target_sd": 0.12,
                "level": "L1",
                "run_seq": 141,
                "run_date": "2026-05-21",
            },
            {
                "run_id": "QC-ERR-008",
                "analyte_code": "ALT_U_L",
                "lot_id": "LOT-2604D",
                "unit": "U/L",
                "ref_low": 7.0,
                "ref_high": 56.0,
                "measured_val": -12.0,  # Negative measurement
                "target_mean": 32.0,
                "target_sd": 1.6,
                "level": "L1",
                "run_seq": 152,
                "run_date": "2026-06-01",
            },
            {
                "run_id": "QC-ERR-009",
                "analyte_code": "Glucose_mg_dL",
                "lot_id": "lot-lowercase",  # Invalid lot casing
                "unit": "mg/dL",
                "ref_low": 70.0,
                "ref_high": 99.0,
                "measured_val": 93.1,
                "target_mean": 92.0,
                "target_sd": 2.2,
                "level": "L1",
                "run_seq": 160,
                "run_date": "2026-06-09",
            },
            {
                "run_id": "QC-ERR-010",
                "analyte_code": "Creatinine_mg_dL",
                "lot_id": "LOT-2604D",
                "unit": "umol/L",  # Wrong unit
                "ref_low": 0.60,
                "ref_high": 1.30,
                "measured_val": 82.0,
                "target_mean": 0.90,
                "target_sd": 0.03,
                "level": "L1",
                "run_seq": 166,
                "run_date": "2026-06-15",
            },
            {
                "run_id": "QC-ERR-011",
                "analyte_code": "HbA1c_Pct",
                "lot_id": "LOT-2604D",
                "unit": "%",
                "ref_low": 4.0,
                "ref_high": 5.6,
                "measured_val": float("nan"),  # Missing reading
                "target_mean": 9.40,
                "target_sd": 0.21,
                "level": "L2",
                "run_seq": 172,
                "run_date": "2026-06-21",
            },
            {
                "run_id": "QC-ERR-012",
                "analyte_code": "ALT_U_L",
                "lot_id": "ERR",  # Malformed short lot ID
                "unit": "U/L",
                "ref_low": 7.0,
                "ref_high": 56.0,
                "measured_val": 144.2,
                "target_mean": 145.0,
                "target_sd": 5.8,
                "level": "L2",
                "run_seq": 177,
                "run_date": "2026-06-26",
            },
        ]
        qc_rows.extend(malformed_qc)

    # Generate 25,000 valid patient biomarker records evenly across the 4 analytes (6,250 each)
    analytes = list(ANALYTE_SPECS.keys())
    per_analyte = n_patient_records // len(analytes)
    remainder = n_patient_records % len(analytes)

    patient_rows: list[dict] = []
    pt_counter = 1
    for idx, analyte in enumerate(analytes):
        spec = ANALYTE_SPECS[analyte]
        count = per_analyte + (1 if idx < remainder else 0)
        # Distribute sequentially across 1..n_runs
        run_seqs = np.sort(rng.integers(1, n_runs + 1, size=count))
        base_vals = rng.normal(spec["patient_mean"], spec["patient_sd"], size=count)

        # Inject ~2.5% extreme clinical outliers (to exercise Bull's/EWMA truncation bounds)
        outlier_mask = rng.random(count) < 0.025
        base_vals[outlier_mask] = spec["trunc_high"] * rng.uniform(1.35, 2.4, size=int(outlier_mask.sum()))

        for r_seq, val in zip(run_seqs, base_vals):
            r_seq_int = int(r_seq)
            bias = _inject_patient_analytical_bias(analyte, r_seq_int)
            measured = max(0.05, round(float(val + bias), 3))
            patient_rows.append(
                {
                    "patient_id": f"PT-{pt_counter:06d}",
                    "analyte_code": analyte,
                    "lot_id": get_lot_for_run(r_seq_int),
                    "unit": spec["unit"],
                    "ref_low": spec["ref_low"],
                    "ref_high": spec["ref_high"],
                    "measured_val": measured,
                    "run_seq": r_seq_int,
                    "run_date": (start_date + timedelta(days=r_seq_int - 1)).isoformat(),
                }
            )
            pt_counter += 1

    if inject_malformed:
        # Add 16 malformed patient records (caught by Pydantic v2 contract, leaving 25,000 valid)
        for i in range(16):
            analyte = analytes[i % len(analytes)]
            spec = ANALYTE_SPECS[analyte]
            bad_unit = "mmol/L" if i % 2 == 0 else spec["unit"]
            bad_lot = spec["unit"] if i % 2 == 0 else "INVALID_LOT"
            if i % 2 == 0:
                bad_lot = "LOT-2601A"
            patient_rows.append(
                {
                    "patient_id": f"PT-ERR-{i + 1:03d}",
                    "analyte_code": analyte,
                    "lot_id": bad_lot,
                    "unit": bad_unit,
                    "ref_low": spec["ref_low"],
                    "ref_high": spec["ref_high"],
                    "measured_val": spec["patient_mean"],
                    "run_seq": 10 + i * 5,
                    "run_date": (start_date + timedelta(days=9 + i * 5)).isoformat(),
                }
            )

    return pd.DataFrame(qc_rows), pd.DataFrame(patient_rows)


def load_or_generate_raw_data(
    raw_dir: Path | str = Path("data/raw"),
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Auto-load NHANES / analyzer QC CSVs from data/raw/ if present, else generate deterministically."""
    raw_path = Path(raw_dir)
    qc_csv = raw_path / "qc_runs.csv"
    pt_csv = raw_path / "patient_records.csv"

    if qc_csv.exists() and pt_csv.exists():
        return pd.read_csv(qc_csv), pd.read_csv(pt_csv), "loaded_from_raw_csv"

    qc_df, pt_df = generate_synthetic_datasets(seed=seed)
    return qc_df, pt_df, "deterministic_synthetic_seed_42"
