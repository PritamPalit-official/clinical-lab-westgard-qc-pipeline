"""Streamlit Levey-Jennings & Westgard Multi-Rule QC Console."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from labkit.contracts import ANALYTE_SPECS
from labkit.data_loader import LOT_TRANSITION_RUNS
from labkit.pipeline import run_pipeline
from labkit.westgard import WESTGARD_RULES

st.set_page_config(
    page_title="Clinical Lab Westgard QC Console",
    page_icon="🧪",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
SNAPSHOT_PATH = ROOT / "assets" / "readout_snapshot.json"
PROCESSED_DIR = ROOT / "data" / "processed"


@st.cache_data(show_spinner=False)
def load_artifacts() -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not SNAPSHOT_PATH.exists() or not (PROCESSED_DIR / "westgard_results.csv").exists():
        run_pipeline(project_root=ROOT)

    snapshot = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    wg_df = pd.read_csv(PROCESSED_DIR / "westgard_results.csv")
    ewma_df = pd.read_csv(PROCESSED_DIR / "patient_ewma_results.csv")
    qc_q = (
        pd.read_csv(PROCESSED_DIR / "qc_quarantined.csv")
        if (PROCESSED_DIR / "qc_quarantined.csv").exists()
        else pd.DataFrame()
    )
    pt_q = (
        pd.read_csv(PROCESSED_DIR / "patient_quarantined.csv")
        if (PROCESSED_DIR / "patient_quarantined.csv").exists()
        else pd.DataFrame()
    )
    return snapshot, wg_df, ewma_df, qc_q, pt_q


st.title("Clinical Lab & Diagnostic Analyzer Drift + Westgard Multi-Rule QC Console")
st.caption(
    "Pydantic v2 instrument-feed quarantine | Vectorized 1_2s / 1_3s / 2_2s / R_4s / 4_1s / 10_x engine | "
    "Bull's Algorithm & Truncated Patient EWMA cross-check"
)

with st.sidebar:
    st.header("Console Controls")
    selected_analyte = st.selectbox(
        "Clinical Analyte",
        options=list(ANALYTE_SPECS.keys()),
        format_func=lambda k: f"{ANALYTE_SPECS[k]['display_name']} ({ANALYTE_SPECS[k]['unit']})",
    )
    selected_levels = st.multiselect(
        "Control Levels",
        options=["L1", "L2"],
        default=["L1", "L2"],
    )
    if st.button("Re-run Pipeline (seed=42)", use_container_width=True):
        run_pipeline(project_root=ROOT)
        st.cache_data.clear()
        st.rerun()

snapshot, wg_df, ewma_df, qc_quarantined_df, pt_quarantined_df = load_artifacts()
wg_sum = snapshot["westgard_summary"]
cq_sum = snapshot["contracts_and_quarantine"]
pe_sum = snapshot["patient_ewma_bulls_summary"]

# Top KPI Strip
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    "Validated IQC Runs",
    f"{cq_sum['validated_qc_records']:,}",
    delta=f"-{cq_sum['quarantined_qc_records']} quarantined",
    delta_color="off",
)
k2.metric(
    "Westgard Rejections",
    f"{wg_sum['rejected_records']}",
    delta=f"{wg_sum['rejection_rate_pct']}% of IQC",
    delta_color="inverse",
)
k3.metric(
    "Random vs Systematic",
    f"{wg_sum['random_imprecision_records']} / {wg_sum['systematic_drift_records']}",
    delta="Random (1_3s/R_4s) | Drift (2_2s/4_1s/10_x)",
    delta_color="off",
)
k4.metric(
    "Patient Cohort Checked",
    f"{cq_sum['validated_patient_records']:,}",
    delta=f"{pe_sum['total_clinical_outliers_excluded']} outliers truncated",
    delta_color="off",
)
k5.metric(
    "Bull's / EWMA Alerts",
    f"{pe_sum['total_combined_bias_alert_run_analyte_pairs']}",
    delta="Run-analyte bias flags",
    delta_color="inverse",
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Levey-Jennings Control Chart",
        "Westgard Rule Diagnostics",
        "Bull's Algorithm & Patient EWMA",
        "Pydantic Quarantine Log",
    ]
)

with tab1:
    sub_wg = wg_df[wg_df["analyte_code"] == selected_analyte].copy()
    if selected_levels:
        sub_wg = sub_wg[sub_wg["level"].isin(selected_levels)]

    fig_lj = go.Figure()
    for band_y0, band_y1, color in [(-1, 1, "rgba(34,197,94,0.10)"), (1, 2, "rgba(234,179,8,0.08)"), (-2, -1, "rgba(234,179,8,0.08)")]:
        fig_lj.add_hrect(y0=band_y0, y1=band_y1, fillcolor=color, line_width=0)

    for lvl, color in [("L1", "#1d4ed8"), ("L2", "#ea580c")]:
        lvl_df = sub_wg[sub_wg["level"] == lvl].sort_values("run_seq")
        if not lvl_df.empty:
            fig_lj.add_trace(
                go.Scatter(
                    x=lvl_df["run_seq"],
                    y=lvl_df["z_score"],
                    mode="lines+markers",
                    name=f"Level {lvl[-1]}",
                    line=dict(color=color, width=2),
                    marker=dict(size=4),
                    customdata=lvl_df[["lot_id", "measured_val", "triggered_rules", "error_category"]],
                    hovertemplate=(
                        "Run %{x}<br>Z=%{y:.2f} SD<br>Lot: %{customdata[0]}<br>"
                        "Measured: %{customdata[1]}<br>Rules: %{customdata[2]}<br>Status: %{customdata[3]}<extra></extra>"
                    ),
                )
            )

    rand_pts = sub_wg[sub_wg["is_random_imprecision"]]
    if not rand_pts.empty:
        fig_lj.add_trace(
            go.Scatter(
                x=rand_pts["run_seq"],
                y=rand_pts["z_score"],
                mode="markers",
                name="Random Imprecision (1_3s / R_4s)",
                marker=dict(color="#dc2626", size=11, symbol="x"),
            )
        )

    sys_pts = sub_wg[sub_wg["is_systematic_drift"] & (~sub_wg["is_random_imprecision"])]
    if not sys_pts.empty:
        fig_lj.add_trace(
            go.Scatter(
                x=sys_pts["run_seq"],
                y=sys_pts["z_score"],
                mode="markers",
                name="Systematic Drift (2_2s / 4_1s / 10_x)",
                marker=dict(color="#7c3aed", size=9, symbol="diamond"),
            )
        )

    for y_val, dash, col in [(0, "solid", "#475569"), (2, "dash", "#d97706"), (-2, "dash", "#d97706"), (3, "dashdot", "#dc2626"), (-3, "dashdot", "#dc2626")]:
        fig_lj.add_hline(y=y_val, line_dash=dash, line_color=col, line_width=1.2)

    for t_run in LOT_TRANSITION_RUNS:
        fig_lj.add_vline(x=t_run, line_dash="dot", line_color="#64748b", annotation_text=f"Lot @ {t_run}")

    spec = ANALYTE_SPECS[selected_analyte]
    fig_lj.update_layout(
        title=f"Levey-Jennings Chart — {spec['display_name']} ({spec['unit']})",
        xaxis_title="Sequential Daily Run (1..180)",
        yaxis_title="Standardized Z-Score (SD)",
        yaxis=dict(range=[-4.3, 4.3]),
        height=470,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_lj, use_container_width=True)

    flagged = sub_wg[sub_wg["qc_status"] != "IN_CONTROL"][
        ["run_id", "run_seq", "run_date", "lot_id", "level", "measured_val", "z_score", "triggered_rules", "error_category"]
    ]
    st.subheader(f"Flagged QC Events ({len(flagged)})")
    st.dataframe(flagged, use_container_width=True, hide_index=True)

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Rule Trigger Counts Across All Analytes")
        rule_df = pd.DataFrame(
            [{"Rule": r, "Triggers": wg_sum["rule_trigger_counts"][r]} for r in WESTGARD_RULES]
        )
        st.bar_chart(rule_df.set_index("Rule"))
        st.dataframe(rule_df, use_container_width=True, hide_index=True)

    with c2:
        st.subheader("Per-Lot Rejection & Drift Summary")
        lot_rows = [{"Lot ID": lot, **vals} for lot, vals in wg_sum["per_lot"].items()]
        st.dataframe(pd.DataFrame(lot_rows), use_container_width=True, hide_index=True)

        st.subheader("Per-Analyte Summary")
        analyte_rows = [
            {
                "Analyte": a,
                "Runs": v["total_runs"],
                "Rejected": v["rejected_runs"],
                "Random": v["random_imprecision_runs"],
                "Systematic": v["systematic_drift_runs"],
                "Mean |Z|": v["mean_abs_z"],
            }
            for a, v in wg_sum["per_analyte"].items()
        ]
        st.dataframe(pd.DataFrame(analyte_rows), use_container_width=True, hide_index=True)

with tab3:
    sub_e = ewma_df[ewma_df["analyte_code"] == selected_analyte].sort_values("run_seq")
    qc_daily = (
        wg_df[wg_df["analyte_code"] == selected_analyte]
        .groupby("run_seq", as_index=False)["z_score"]
        .mean()
    )

    fig_e = go.Figure()
    fig_e.add_trace(
        go.Scatter(
            x=sub_e["run_seq"],
            y=sub_e["ewma_z"],
            mode="lines",
            name="Truncated Patient EWMA Z",
            line=dict(color="#0f766e", width=2.5),
        )
    )
    fig_e.add_trace(
        go.Scatter(
            x=sub_e["run_seq"],
            y=sub_e["bulls_pct_dev"],
            mode="lines",
            name="Bull's X_B % Deviation",
            line=dict(color="#2563eb", width=1.8, dash="dot"),
        )
    )
    fig_e.add_trace(
        go.Scatter(
            x=qc_daily["run_seq"],
            y=qc_daily["z_score"],
            mode="lines",
            name="Daily Mean QC Z",
            line=dict(color="#64748b", width=1.3),
        )
    )
    fig_e.add_hline(y=3.0, line_dash="dash", line_color="#dc2626")
    fig_e.add_hline(y=-3.0, line_dash="dash", line_color="#dc2626")
    fig_e.update_layout(
        title=f"Patient Moving-Average Cross-Check — {ANALYTE_SPECS[selected_analyte]['display_name']}",
        xaxis_title="Sequential Run Day (1..180)",
        yaxis_title="Standardized Z / % Deviation",
        height=440,
        template="plotly_white",
    )
    st.plotly_chart(fig_e, use_container_width=True)

    alert_df = sub_e[sub_e["patient_bias_alert"]]
    st.subheader(f"Inter-QC Analytical Bias Alerts ({len(alert_df)} days)")
    st.dataframe(
        alert_df[
            [
                "run_seq",
                "run_date",
                "lot_id",
                "n_truncated_kept",
                "n_outliers_excluded",
                "ewma_z",
                "bulls_xb",
                "bulls_pct_dev",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

with tab4:
    st.subheader(f"Quarantined IQC Records ({len(qc_quarantined_df)})")
    st.dataframe(qc_quarantined_df, use_container_width=True, hide_index=True)
    st.subheader(f"Quarantined Patient Records ({len(pt_quarantined_df)})")
    st.dataframe(pt_quarantined_df, use_container_width=True, hide_index=True)
