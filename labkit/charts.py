"""Publication-quality Levey-Jennings, Westgard breakdown, and Bull's/EWMA drift charts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from labkit.contracts import ANALYTE_SPECS
from labkit.data_loader import LOT_SCHEDULE, LOT_TRANSITION_RUNS
from labkit.westgard import WESTGARD_RULES

# Disable math-mode parsing globally so underscores, %, and ± never trigger LaTeX issues
plt.rcParams["text.parse_math"] = False
plt.rcParams["axes.edgecolor"] = "#cbd5e1"
plt.rcParams["axes.linewidth"] = 0.9
plt.rcParams["font.family"] = "DejaVu Sans"


def generate_all_charts(
    wg_df: pd.DataFrame,
    ewma_df: pd.DataFrame,
    ewma_summary: dict,
    out_dir: Path | str = Path("images"),
) -> list[str]:
    """Render all QC and patient moving-average PNG figures into out_dir."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    paths = [
        _plot_levey_jennings_panel(wg_df, out_path / "levey_jennings_panel.png"),
        _plot_westgard_error_breakdown(wg_df, out_path / "westgard_error_breakdown.png"),
        _plot_patient_ewma_bulls_drift(wg_df, ewma_df, ewma_summary, out_path / "patient_ewma_bulls_drift.png"),
    ]
    return [str(p) for p in paths]


def _plot_levey_jennings_panel(wg_df: pd.DataFrame, filepath: Path) -> Path:
    analytes = list(ANALYTE_SPECS.keys())
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.5), sharex=True, sharey=True)
    axes_flat = axes.ravel()

    lot_labels = {46: "Lot 2602B", 91: "Lot 2603C", 136: "Lot 2604D"}

    for idx, analyte in enumerate(analytes):
        ax = axes_flat[idx]
        sub = wg_df[wg_df["analyte_code"] == analyte].sort_values("run_seq")
        l1 = sub[sub["level"] == "L1"]
        l2 = sub[sub["level"] == "L2"]

        # Control bands
        ax.axhspan(-1.0, 1.0, color="#dcfce7", alpha=0.45, zorder=0)
        ax.axhspan(1.0, 2.0, color="#fef9c3", alpha=0.35, zorder=0)
        ax.axhspan(-2.0, -1.0, color="#fef9c3", alpha=0.35, zorder=0)
        ax.axhline(0.0, color="#475569", linewidth=1.0, linestyle="-", zorder=1)
        ax.axhline(2.0, color="#d97706", linewidth=1.0, linestyle="--", zorder=1)
        ax.axhline(-2.0, color="#d97706", linewidth=1.0, linestyle="--", zorder=1)
        ax.axhline(3.0, color="#dc2626", linewidth=1.2, linestyle="-.", zorder=1)
        ax.axhline(-3.0, color="#dc2626", linewidth=1.2, linestyle="-.", zorder=1)

        # Lot transition vertical markers
        for t_run in LOT_TRANSITION_RUNS:
            ax.axvline(t_run, color="#64748b", linewidth=1.0, linestyle=":", alpha=0.85, zorder=2)
            ax.text(
                t_run + 1.5,
                3.95,
                lot_labels[t_run],
                fontsize=8.5,
                color="#334155",
                fontweight="bold",
                va="top",
            )

        # Lot 1 label
        ax.text(2.0, 3.95, "Lot 2601A", fontsize=8.5, color="#334155", fontweight="bold", va="top")

        ax.plot(l1["run_seq"], l1["z_score"], color="#1d4ed8", linewidth=1.35, label="Level 1 (Normal)", zorder=3)
        ax.plot(
            l2["run_seq"],
            l2["z_score"],
            color="#ea580c",
            linewidth=1.2,
            alpha=0.88,
            label="Level 2 (Pathologic)",
            zorder=3,
        )

        # Highlight rejections cleanly
        rand_pts = sub[sub["is_random_imprecision"]]
        sys_pts = sub[sub["is_systematic_drift"] & (~sub["is_random_imprecision"])]

        if not rand_pts.empty:
            ax.scatter(
                rand_pts["run_seq"],
                rand_pts["z_score"],
                color="#dc2626",
                marker="X",
                s=64,
                edgecolor="white",
                linewidth=0.6,
                label="Random Imprecision (1_3s / R_4s)",
                zorder=5,
            )
        if not sys_pts.empty:
            ax.scatter(
                sys_pts["run_seq"],
                sys_pts["z_score"],
                color="#7c3aed",
                marker="D",
                s=34,
                alpha=0.9,
                edgecolor="white",
                linewidth=0.5,
                label="Systematic Drift (2_2s / 4_1s / 10_x)",
                zorder=4,
            )

        spec = ANALYTE_SPECS[analyte]
        n_rej = int(sub["is_rejected"].sum())
        ax.set_title(
            f"{spec['display_name']} ({spec['unit']}) — {spec['panel']} | Rejections: {n_rej}",
            fontsize=11.5,
            fontweight="bold",
            color="#0f172a",
            pad=10,
        )
        ax.set_ylim(-4.35, 4.35)
        ax.set_xlim(0, 182)
        ax.grid(axis="x", linestyle=":", alpha=0.35, color="#94a3b8")
        if idx >= 2:
            ax.set_xlabel("Sequential Daily QC Run (1..180)", fontsize=10.5, color="#1e293b")
        if idx % 2 == 0:
            ax.set_ylabel("Standardized Z-Score (SD)", fontsize=10.5, color="#1e293b")

    # Single unified legend from first panel handles
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=4,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=9.5,
    )
    fig.suptitle(
        "Levey-Jennings Multi-Lot QC Control Charts Across 180 Sequential Runs",
        fontsize=15,
        fontweight="bold",
        color="#0f172a",
        y=0.985,
    )
    fig.subplots_adjust(top=0.86, bottom=0.07, left=0.06, right=0.98, hspace=0.22, wspace=0.10)
    fig.savefig(filepath, dpi=160)
    plt.close(fig)
    return filepath


def _plot_westgard_error_breakdown(wg_df: pd.DataFrame, filepath: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.4))

    # Left panel: Westgard rule triggers by analyte (grouped bars)
    analytes = list(ANALYTE_SPECS.keys())
    short_names = [ANALYTE_SPECS[a]["display_name"] for a in analytes]
    colors = ["#1d4ed8", "#0d9488", "#d97706", "#7c3aed"]
    x = np.arange(len(WESTGARD_RULES))
    width = 0.19

    max_count = 0
    for i, analyte in enumerate(analytes):
        sub = wg_df[wg_df["analyte_code"] == analyte]
        counts = [int(sub[f"rule_{r}"].sum()) for r in WESTGARD_RULES]
        max_count = max(max_count, max(counts))
        bars = ax1.bar(x + (i - 1.5) * width, counts, width=width, label=short_names[i], color=colors[i], zorder=3)
        for bar, cnt in zip(bars, counts):
            if cnt > 0:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    cnt + 0.6,
                    str(cnt),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                    color="#1e293b",
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels(list(WESTGARD_RULES), fontsize=10, fontweight="bold")
    ax1.set_ylim(0, max_count * 1.18 + 3)
    ax1.set_ylabel("Triggered QC Run-Level Instances", fontsize=10.5, color="#1e293b")
    ax1.set_title("Westgard Multi-Rule Triggers by Analyte", fontsize=12, fontweight="bold", color="#0f172a", pad=10)
    ax1.grid(axis="y", linestyle=":", alpha=0.5, color="#94a3b8", zorder=0)
    ax1.legend(loc="upper left", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=9.5)

    # Right panel: Error separation across reagent lots (Random vs Systematic vs Warning)
    lots = [lot for _, _, lot in LOT_SCHEDULE]
    rand_vals = []
    sys_vals = []
    warn_vals = []
    for lot in lots:
        sub = wg_df[wg_df["lot_id"] == lot]
        rand_vals.append(int(sub["is_random_imprecision"].sum()))
        sys_vals.append(int((sub["is_systematic_drift"] & (~sub["is_random_imprecision"])).sum()))
        warn_vals.append(int(sub["is_warning_only"].sum()))

    x2 = np.arange(len(lots))
    w2 = 0.52
    b1 = ax2.bar(x2, sys_vals, width=w2, label="Systematic Calibration / Reagent Drift", color="#7c3aed", zorder=3)
    b2 = ax2.bar(x2, rand_vals, width=w2, bottom=sys_vals, label="Random Imprecision (1_3s / R_4s)", color="#dc2626", zorder=3)
    bottom_w = [s + r for s, r in zip(sys_vals, rand_vals)]
    b3 = ax2.bar(x2, warn_vals, width=w2, bottom=bottom_w, label="Warning Only (1_2s)", color="#f59e0b", zorder=3)

    totals = [s + r + w for s, r, w in zip(sys_vals, rand_vals, warn_vals)]
    for idx_lot, total in enumerate(totals):
        ax2.text(
            idx_lot,
            total + 1.2,
            f"Total: {total}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#0f172a",
        )
        # Put segment labels only if tall enough (>= 5)
        if sys_vals[idx_lot] >= 5:
            ax2.text(
                idx_lot,
                sys_vals[idx_lot] / 2.0,
                str(sys_vals[idx_lot]),
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
                color="white",
            )
        if rand_vals[idx_lot] >= 5:
            ax2.text(
                idx_lot,
                sys_vals[idx_lot] + rand_vals[idx_lot] / 2.0,
                str(rand_vals[idx_lot]),
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
                color="white",
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(lots, fontsize=10, fontweight="bold")
    ax2.set_ylim(0, max(totals) * 1.20 + 5)
    ax2.set_ylabel("Flagged QC Records", fontsize=10.5, color="#1e293b")
    ax2.set_title("Error Classification by Reagent Lot Transition", fontsize=12, fontweight="bold", color="#0f172a", pad=10)
    ax2.grid(axis="y", linestyle=":", alpha=0.5, color="#94a3b8", zorder=0)
    ax2.legend(loc="upper left", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=9)

    fig.suptitle(
        "Westgard Multi-Rule Diagnostics: Random Imprecision vs. Systematic Drift",
        fontsize=14.5,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )
    fig.subplots_adjust(top=0.84, bottom=0.11, left=0.06, right=0.98, wspace=0.18)
    fig.savefig(filepath, dpi=160)
    plt.close(fig)
    return filepath


def _plot_patient_ewma_bulls_drift(
    wg_df: pd.DataFrame,
    ewma_df: pd.DataFrame,
    ewma_summary: dict,
    filepath: Path,
) -> Path:
    analytes = list(ANALYTE_SPECS.keys())
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.5), sharex=True)
    axes_flat = axes.ravel()

    # Compute daily mean QC Z-score per analyte across L1 & L2 for visual cross-check
    qc_daily = (
        wg_df.groupby(["analyte_code", "run_seq"], as_index=False)["z_score"]
        .mean()
        .rename(columns={"z_score": "qc_mean_z"})
    )

    for idx, analyte in enumerate(analytes):
        ax = axes_flat[idx]
        sub_e = ewma_df[ewma_df["analyte_code"] == analyte].sort_values("run_seq")
        sub_q = qc_daily[qc_daily["analyte_code"] == analyte].sort_values("run_seq")

        # Control thresholds for EWMA Z
        ax.axhspan(-3.0, 3.0, color="#f1f5f9", alpha=0.7, zorder=0)
        ax.axhline(0.0, color="#64748b", linewidth=0.9, zorder=1)
        ax.axhline(3.0, color="#dc2626", linewidth=1.2, linestyle="--", label="EWMA Alert Limit (±3.0 SE)", zorder=2)
        ax.axhline(-3.0, color="#dc2626", linewidth=1.2, linestyle="--", zorder=2)

        for t_run in LOT_TRANSITION_RUNS:
            ax.axvline(t_run, color="#94a3b8", linewidth=1.0, linestyle=":", zorder=1)

        # Shade bias alert intervals
        alert_runs = sub_e.loc[sub_e["patient_bias_alert"], "run_seq"].to_numpy()
        for r in alert_runs:
            ax.axvspan(r - 0.5, r + 0.5, color="#fecaca", alpha=0.45, zorder=0)

        ax.plot(
            sub_q["run_seq"],
            sub_q["qc_mean_z"],
            color="#64748b",
            linewidth=1.1,
            alpha=0.75,
            label="Daily Mean QC Z-Score",
            zorder=2,
        )
        ax.plot(
            sub_e["run_seq"],
            sub_e["ewma_z"],
            color="#0f766e",
            linewidth=2.0,
            label="Truncated Patient EWMA Z",
            zorder=4,
        )

        a_stats = ewma_summary["per_analyte"][analyte]
        spec = ANALYTE_SPECS[analyte]
        ax.set_title(
            f"{spec['display_name']} ({spec['unit']}) | Alert Runs: {a_stats['combined_bias_alert_runs']} | "
            f"Bull's Max Dev: {a_stats['max_abs_bulls_pct_dev']:.1f}% | Outliers Filtered: {a_stats['clinical_outliers_excluded']}",
            fontsize=10.5,
            fontweight="bold",
            color="#0f172a",
            pad=9,
        )
        y_max = max(8.0, float(sub_e["ewma_z"].abs().max()) * 1.18)
        ax.set_ylim(-y_max, y_max)
        ax.set_xlim(0, 182)
        ax.grid(axis="x", linestyle=":", alpha=0.35, color="#94a3b8")
        if idx >= 2:
            ax.set_xlabel("Sequential Run Day (1..180)", fontsize=10.5, color="#1e293b")
        if idx % 2 == 0:
            ax.set_ylabel("Standardized Z / SE Units", fontsize=10.5, color="#1e293b")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=3,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=9.8,
    )
    fig.suptitle(
        "Patient Moving-Average Cross-Check (Bull's Algorithm & Truncated EWMA vs. Daily QC)",
        fontsize=14.5,
        fontweight="bold",
        color="#0f172a",
        y=0.985,
    )
    fig.subplots_adjust(top=0.86, bottom=0.07, left=0.06, right=0.98, hspace=0.22, wspace=0.12)
    fig.savefig(filepath, dpi=160)
    plt.close(fig)
    return filepath
