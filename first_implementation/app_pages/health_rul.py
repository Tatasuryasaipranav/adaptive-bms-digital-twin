"""Page 3: AI State-of-Health (SOH) Estimation and Remaining Useful Life (RUL) Forecast."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from bms_twin.health_rul import FEATURE_COLUMNS, forecast_rul
from bms_twin.ui_helpers import cached_ageing_and_soh

st.markdown(
    "Trains **Linear Regression**, **Random Forest**, and **MLP Neural Network** models on "
    "**5 partial-charge features** (2.5 A CC charge from 20% SOC) across 60 simulated cells "
    "(4,860 samples) and evaluates them on 20 unseen cells (1,620 samples), then fits the "
    "degradation trend $\\text{SOH}(n) = 100[1 - \\alpha (n/500)^\\beta]$ to forecast 85% SOH End of Life."
)

seed = int(st.session_state.global_seed)
with st.spinner("Generating 80-cell ageing dataset & training ML models..."):
    dataset, soh_bench, rul_bench = cached_ageing_and_soh(seed=seed)

best_metric = next(m for m in soh_bench.metrics if m.model_name == soh_bench.best_model_name)
rul_300 = next((r for r in rul_bench if r.data_used_up_to_cycle == 300), rul_bench[0])

with st.container(horizontal=True):
    st.metric("Dataset size", f"{len(dataset.df):,} samples", "80 cells × 81 cycles", border=True)
    st.metric("Best SOH model", soh_bench.best_model_name, f"RMSE {best_metric.rmse:.2f} pts", border=True)
    st.metric("Unseen test R²", f"{best_metric.r2:.4f}", f"MAE {best_metric.mae:.2f} pts", border=True)
    st.metric(
        "RUL median error (@300 cyc)",
        f"{rul_300.median_abs_error_cycles:.0f} cycles",
        f"MAE {rul_300.mean_abs_error_cycles:.0f} cycles",
        border=True,
    )

st.space("small")

tab_soh, tab_rul, tab_data = st.tabs(
    [
        ":material/analytics: SOH model benchmark (Table 4.2)",
        ":material/timeline: RUL forecasting (Table 4.3)",
        ":material/dataset: Ageing dataset & features",
    ]
)

with tab_soh:
    col_m, col_p = st.columns([1.0, 1.2])
    with col_m:
        with st.container(border=True, height="stretch"):
            st.subheader("Unseen cell SOH metrics (Table 4.2)")
            soh_df = pd.DataFrame(
                [
                    {
                        "Model": m.model_name,
                        "MAE (% pts)": round(m.mae, 2),
                        "RMSE (% pts)": round(m.rmse, 2),
                        "R²": round(m.r2, 4),
                    }
                    for m in soh_bench.metrics
                ]
            )
            st.dataframe(soh_df, hide_index=True, width="stretch", alt="SOH estimation performance on 20 unseen cells")
            selected_model = st.selectbox(
                "Model for parity plot & RUL forecast",
                [m.model_name for m in soh_bench.metrics],
                index=[m.model_name for m in soh_bench.metrics].index(soh_bench.best_model_name),
            )

    with col_p:
        with st.container(border=True, height="stretch"):
            st.subheader("Estimated vs. true SOH on 20 unseen cells (Fig. 4.2)")
            parity_df = pd.DataFrame(
                {
                    "True SOH (%)": soh_bench.test_true_soh,
                    "Estimated SOH (%)": soh_bench.test_predictions[selected_model],
                }
            )
            pts = (
                alt.Chart(parity_df)
                .mark_circle(size=22, opacity=0.45)
                .encode(
                    x=alt.X("True SOH (%):Q", scale=alt.Scale(domain=[62, 102])),
                    y=alt.Y("Estimated SOH (%):Q", scale=alt.Scale(domain=[62, 102])),
                    tooltip=[
                        alt.Tooltip("True SOH (%):Q", format=".2f"),
                        alt.Tooltip("Estimated SOH (%):Q", format=".2f"),
                    ],
                )
            )
            diag_df = pd.DataFrame({"x": [62, 102], "y": [62, 102]})
            diag = (
                alt.Chart(diag_df)
                .mark_line(strokeDash=[5, 4], color="#dc2626", strokeWidth=1.8)
                .encode(x="x:Q", y="y:Q")
            )
            st.altair_chart(
                (pts + diag).properties(height=300),
                width="stretch",
                alt="Estimated versus true SOH parity plot for unseen test cells",
            )

with tab_rul:
    eligible_cells = dataset.cell_params_df[
        (dataset.cell_params_df["split"] == "test")
        & (dataset.cell_params_df["true_eol_cycle"] > 400.0)
        & (dataset.cell_params_df["true_eol_cycle"] <= 800.0)
    ]["cell_id"].tolist()
    if not eligible_cells:
        eligible_cells = sorted(dataset.test_df["cell_id"].unique().tolist())

    col_ctl, col_tbl = st.columns([1.1, 1.0])
    with col_ctl:
        with st.container(border=True, height="stretch"):
            st.subheader("Interactive RUL forecast (Fig. 4.3)")
            c_cell, c_cut = st.columns(2)
            chosen_cell = c_cell.selectbox("Unseen test cell ID", eligible_cells, index=0)
            cutoff_cycle = c_cut.segmented_control(
                "Data used up to cycle",
                options=[200, 300, 400],
                default=300,
            ) or 300

            rul_res = forecast_rul(
                dataset=dataset,
                soh_benchmark=soh_bench,
                cell_id=int(chosen_cell),
                cutoff_cycle=int(cutoff_cycle),
                model_name=selected_model,
            )

            true_eol_str = f"{rul_res.true_eol_cycle:.0f}" if rul_res.true_eol_cycle else "N/A"
            pred_eol_str = f"{rul_res.forecast_eol_cycle:.0f}" if rul_res.forecast_eol_cycle else "N/A"
            err_str = f"{rul_res.abs_error_cycles:.0f} cyc" if rul_res.abs_error_cycles is not None else "N/A"

            m1, m2, m3 = st.columns(3)
            m1.metric("True EOL (85%)", f"Cycle {true_eol_str}")
            m2.metric("Forecast EOL", f"Cycle {pred_eol_str}")
            m3.metric("Absolute error", err_str)

            curve_df = pd.DataFrame(
                {
                    "Cycle": rul_res.cycles_grid,
                    "True SOH": rul_res.soh_true_curve,
                    "Fitted forecast": rul_res.soh_fit_curve,
                    "End-of-life limit (85%)": 85.0,
                }
            ).melt("Cycle", var_name="Curve", value_name="SOH (%)")
            obs_df = pd.DataFrame(
                {"Cycle": rul_res.cycles_obs, "Estimated SOH": rul_res.soh_obs}
            )

            lines = (
                alt.Chart(curve_df)
                .mark_line(strokeWidth=2)
                .encode(
                    x="Cycle:Q",
                    y=alt.Y("SOH (%):Q", scale=alt.Scale(domain=[70, 102])),
                    color="Curve:N",
                    strokeDash=alt.condition(
                        alt.datum.Curve == "True SOH",
                        alt.value([0]),
                        alt.value([5, 4]),
                    ),
                )
            )
            dots = (
                alt.Chart(obs_df)
                .mark_circle(size=45, color="#1d4ed8")
                .encode(x="Cycle:Q", y="Estimated SOH:Q", tooltip=["Cycle:Q", alt.Tooltip("Estimated SOH:Q", format=".2f")])
            )
            st.altair_chart(
                (lines + dots).properties(height=280),
                width="stretch",
                alt="Remaining useful life trajectory and 85% SOH end-of-life forecast",
            )

    with col_tbl:
        with st.container(border=True, height="stretch"):
            st.subheader("RUL forecast error vs. history (Table 4.3)")
            rul_df = pd.DataFrame(
                [
                    {
                        "Data used up to cycle": r.data_used_up_to_cycle,
                        "Evaluated cells": r.n_cells_evaluated,
                        "Mean absolute error (cycles)": round(r.mean_abs_error_cycles, 1),
                        "Median absolute error (cycles)": round(r.median_abs_error_cycles, 1),
                    }
                    for r in rul_bench
                ]
            )
            st.dataframe(rul_df, hide_index=True, width="stretch", alt="RUL forecast accuracy across cycle cutoffs")
            st.info(
                "Forecast accuracy improves sharply once cycle history reaches 300–400 cycles, "
                "reducing sensitivity to early-cycle SOH estimation noise.",
                title="Trend fitting insight",
            )

with tab_data:
    with st.container(border=True):
        st.subheader("Sample partial-charge features from unseen test cells")
        display_cols = ["cell_id", "cycle", "soh_true_pct", *FEATURE_COLUMNS]
        st.dataframe(
            dataset.test_df[display_cols].head(50),
            hide_index=True,
            width="stretch",
            alt="Extracted partial-charge features and true SOH values",
        )
