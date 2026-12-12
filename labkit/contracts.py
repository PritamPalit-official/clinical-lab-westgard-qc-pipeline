"""Pydantic v2 instrument-feed contracts and quarantine validation for clinical QC and patient records."""

from __future__ import annotations

import math
import re
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

AnalyteCode = Literal["Glucose_mg_dL", "HbA1c_Pct", "Creatinine_mg_dL", "ALT_U_L"]
ControlLevel = Literal["L1", "L2"]

LOT_PATTERN = re.compile(r"^LOT-[A-Z0-9]{4,12}$")

ANALYTE_SPECS: dict[str, dict[str, Any]] = {
    "Glucose_mg_dL": {
        "display_name": "Glucose",
        "panel": "Basic Metabolic Panel",
        "unit": "mg/dL",
        "ref_low": 70.0,
        "ref_high": 99.0,
        "trunc_low": 45.0,
        "trunc_high": 220.0,
        "patient_mean": 96.0,
        "patient_sd": 13.5,
        "qc_levels": {
            "L1": {"target_mean": 92.0, "target_sd": 2.2},
            "L2": {"target_mean": 245.0, "target_sd": 5.5},
        },
    },
    "HbA1c_Pct": {
        "display_name": "HbA1c",
        "panel": "Glycemic Control",
        "unit": "%",
        "ref_low": 4.0,
        "ref_high": 5.6,
        "trunc_low": 3.8,
        "trunc_high": 9.8,
        "patient_mean": 5.55,
        "patient_sd": 0.52,
        "qc_levels": {
            "L1": {"target_mean": 5.30, "target_sd": 0.12},
            "L2": {"target_mean": 9.40, "target_sd": 0.21},
        },
    },
    "Creatinine_mg_dL": {
        "display_name": "Creatinine",
        "panel": "Renal / Metabolic Panel",
        "unit": "mg/dL",
        "ref_low": 0.60,
        "ref_high": 1.30,
        "trunc_low": 0.35,
        "trunc_high": 2.30,
        "patient_mean": 0.94,
        "patient_sd": 0.17,
        "qc_levels": {
            "L1": {"target_mean": 0.90, "target_sd": 0.03},
            "L2": {"target_mean": 4.80, "target_sd": 0.14},
        },
    },
    "ALT_U_L": {
        "display_name": "ALT (SGPT)",
        "panel": "Hepatic / Enzyme Panel",
        "unit": "U/L",
        "ref_low": 7.0,
        "ref_high": 56.0,
        "trunc_low": 5.0,
        "trunc_high": 110.0,
        "patient_mean": 27.0,
        "patient_sd": 9.0,
        "qc_levels": {
            "L1": {"target_mean": 32.0, "target_sd": 1.6},
            "L2": {"target_mean": 145.0, "target_sd": 5.8},
        },
    },
}


def _check_finite_positive(value: float, field_name: str) -> float:
    if value is None or isinstance(value, bool) or not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(f"{field_name} must be a finite positive number, got {value!r}")
    return float(value)


class QCRecord(BaseModel):
    """Strict Pydantic v2 contract for Internal Quality Control (IQC) analyzer output logs."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    run_id: str = Field(min_length=3, max_length=64)
    analyte_code: AnalyteCode
    lot_id: str
    unit: str
    ref_low: float
    ref_high: float
    measured_val: float
    target_mean: float
    target_sd: float
    level: ControlLevel = "L1"
    run_seq: int = Field(default=1, ge=1)
    run_date: str = Field(default="")

    @field_validator("lot_id")
    @classmethod
    def validate_lot_id(cls, value: str) -> str:
        if not LOT_PATTERN.match(value):
            raise ValueError(f"Malformed lot_id {value!r}; expected pattern ^LOT-[A-Z0-9]{{4,12}}$")
        return value

    @field_validator("ref_low", "ref_high", "measured_val", "target_mean", "target_sd")
    @classmethod
    def validate_positive_floats(cls, value: float, info: Any) -> float:
        return _check_finite_positive(value, info.field_name)

    @model_validator(mode="after")
    def validate_cross_fields(self) -> "QCRecord":
        expected_unit = ANALYTE_SPECS[self.analyte_code]["unit"]
        if self.unit != expected_unit:
            raise ValueError(
                f"Unit mismatch for {self.analyte_code}: expected {expected_unit!r}, got {self.unit!r}"
            )
        if self.ref_low >= self.ref_high:
            raise ValueError(f"ref_low ({self.ref_low}) must be strictly less than ref_high ({self.ref_high})")
        return self


class PatientRecord(BaseModel):
    """Strict Pydantic v2 contract for patient biomarker analyzer records."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    patient_id: str = Field(min_length=3, max_length=64)
    analyte_code: AnalyteCode
    lot_id: str
    unit: str
    ref_low: float
    ref_high: float
    measured_val: float
    run_seq: int = Field(default=1, ge=1)
    run_date: str = Field(default="")

    @field_validator("lot_id")
    @classmethod
    def validate_lot_id(cls, value: str) -> str:
        if not LOT_PATTERN.match(value):
            raise ValueError(f"Malformed lot_id {value!r}; expected pattern ^LOT-[A-Z0-9]{{4,12}}$")
        return value

    @field_validator("ref_low", "ref_high", "measured_val")
    @classmethod
    def validate_positive_floats(cls, value: float, info: Any) -> float:
        return _check_finite_positive(value, info.field_name)

    @model_validator(mode="after")
    def validate_cross_fields(self) -> "PatientRecord":
        expected_unit = ANALYTE_SPECS[self.analyte_code]["unit"]
        if self.unit != expected_unit:
            raise ValueError(
                f"Unit mismatch for {self.analyte_code}: expected {expected_unit!r}, got {self.unit!r}"
            )
        if self.ref_low >= self.ref_high:
            raise ValueError(f"ref_low ({self.ref_low}) must be strictly less than ref_high ({self.ref_high})")
        return self


def _normalize_row_dict(row: dict[str, Any]) -> dict[str, Any]:
    """Convert pandas NaN values into None so Pydantic rejects missing numeric/string fields cleanly."""
    cleaned: dict[str, Any] = {}
    for key, val in row.items():
        if isinstance(val, float) and math.isnan(val):
            cleaned[key] = None
        elif pd.isna(val):
            cleaned[key] = None
        else:
            cleaned[key] = val
    return cleaned


def _validate_records(
    df: pd.DataFrame,
    model_cls: type[BaseModel],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate every row against a Pydantic v2 contract, separating valid and quarantined rows."""
    valid_rows: list[dict[str, Any]] = []
    quarantined_rows: list[dict[str, Any]] = []

    for raw_row in df.to_dict(orient="records"):
        normalized = _normalize_row_dict(raw_row)
        try:
            validated = model_cls.model_validate(normalized)
            valid_rows.append(validated.model_dump())
        except ValidationError as exc:
            first_err = exc.errors()[0]
            loc = ".".join(str(part) for part in first_err.get("loc", ()))
            reason = f"{loc}: {first_err.get('msg', 'validation failed')}" if loc else first_err.get("msg", "validation failed")
            quarantined = dict(raw_row)
            quarantined["quarantine_reason"] = reason
            quarantined_rows.append(quarantined)

    valid_df = pd.DataFrame(valid_rows)
    quarantined_df = pd.DataFrame(quarantined_rows)
    return valid_df, quarantined_df


def validate_qc_records(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate IQC records through QCRecord, quarantining malformed records."""
    return _validate_records(df, QCRecord)


def validate_patient_records(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate patient biomarker records through PatientRecord, quarantining malformed records."""
    return _validate_records(df, PatientRecord)
