"""Page 2: Live Digital Twin, Adaptive EKF SOC Estimation, and 30-cycle Benchmark."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from bms_twin.estimators import compute_rmse_pct
from bms_twin.ui_helpers import cached_drive_cycle_benchmark, cached_single_twin_run

st.markdown(
    "Compare **Coulomb counting**, **Standard EKF**, and the **Adaptive EKF Digital Twin** "
    "on a perturbed 2.5 Ah lithium-ion cell with noisy sensors (5 mV voltage noise, "
    "50 mA current bias + 20 mA noise, 0.2 °C temperature noise) and an intentional initial SOC mismatch."
)

# Interactive parameters in a compact control bar
with st.container(border=True):
    c1, c2, c3, c4, c5 = st.columns([1.1, 1.1, 1.0, 1.0, 0.9], vertical_alignment="bottom")
    true_init_pct = c1.slider("True initial SOC (%)", 60, 95, 90, step=1)
    est_init_pct = c2.slider("Estimator start SOC (%)", 40, 95, 75, step=1)
    ambient_c = c3.slider("Ambient temp (°C)", 15.0, 40.0, 25.0, step=1.0)
    duration_min = c4.slider("Drive cycle (min)", 20, 60, 50, step=5)
    perturb_cell = c5.toggle("Cell mismatch", value=True, help="Apply ±15% R/C and ±2% Q mismatch to physical cell.")

seed = int(st.session_state.global_seed)
sim, cc_wrong, cc_correct, ekf, aekf = cached_single_twin_run(
    seed=seed,
    true_initial_soc=true_init_pct / 100.0,
    estimator_initial_soc=est_init_pct / 100.0,
    ambient_temp_c=ambient_c,
    duration_s=duration_min * 60,
    perturb_cell=perturb_cell,
)

settle_idx = min(len(sim.time_s) - 1, 600)
rmse_cc_w = compute_rmse_pct(cc_wrong, sim.soc_true, settle_idx)
rmse_ekf = compute_rmse_pct(ekf.soc_est, sim.soc_true, settle_idx)
rmse_aekf = compute_rmse_pct(aekf.soc_est, sim.soc_true, settle_idx)
r0_true_mohm = sim.cell_params.r0_ohm * 1000.0
r0_est_end_mohm = float(aekf.r0_est_ohm[-1] * 1000.0)

with st.container(horizontal=True):
    st.metric("Coulomb counting RMSE (>10m)", f"{rmse_cc_w:.2f}%", border=True)
    st.metric("Standard EKF RMSE (>10m)", f"{rmse_ekf:.2f}%", border=True)
    st.metric(
        "Adaptive EKF RMSE (>10m)",
        f"{rmse_aekf:.2f}%",
        f"{rmse_aekf - rmse_ekf:+.2f}% vs EKF",
        delta_color="inverse",
        border=True,
    )
    st.metric(
        "Adapted R0 vs true cell",
        f"{r0_est_end_mohm:.1f} mΩ",
        f"True {r0_true_mohm:.1f} mΩ",
        delta_color="off",
        border=True,
    )

st.space("small")

time_min = sim.time_s / 60.0
step = 2  # downsample 1 Hz -> 0.5 Hz for responsive plotting

soc_df = pd.DataFrame(
    {
        "Time (min)": time_min[::step],
        "True SOC (simulated cell)": sim.soc_true[::step] * 100.0,
        "Coulomb counting": cc_wrong[::step] * 100.0,
        "EKF digital twin": ekf.soc_est[::step] * 100.0,
        "Adaptive EKF digital twin": aekf.soc_est[::step] * 100.0,
    }
)
soc_long = soc_df.melt("Time (min)", var_name="Estimator", value_name="SOC (%)")

err_df = pd.DataFrame(
    {
        "Time (min)": time_min[::step],
        "EKF digital twin": (ekf.soc_est[::step] - sim.soc_true[::step]) * 100.0,
        "Adaptive EKF digital twin": (aekf.soc_est[::step] - sim.soc_true[::step]) * 100.0,
    }
)
err_long = err_df.melt("Time (min)", var_name="Twin", value_name="SOC error (%)")

tab_soc, tab_sensors, tab_bench = st.tabs(
    [
        ":material/show_chart: SOC tracking & resistance adaptation",
        ":material/sensors: Simulated sensor inputs",
        ":material/table_chart: 30-cycle benchmark (Table 4.1)",
    ],
    on_change="rerun",
)

with tab_soc:
    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            st.subheader("State-of-charge estimation (Fig. 4.1 top)")
            chart_soc = (
                alt.Chart(soc_long)
                .mark_line(strokeWidth=2)
                .encode(
                    x=alt.X("Time (min):Q"),
                    y=alt.Y("SOC (%):Q", scale=alt.Scale(zero=False)),
                    color=alt.Color("Estimator:N"),
                    tooltip=["Time (min):Q", "Estimator:N", alt.Tooltip("SOC (%):Q", format=".2f")],
                )
                .properties(height=280)
            )
            st.altair_chart(chart_soc, width="stretch", alt="SOC estimation comparison over drive cycle")

        with st.container(border=True):
            st.subheader("Twin SOC estimation error (Fig. 4.1 bottom)")
            chart_err = (
                alt.Chart(err_long)
                .mark_line(strokeWidth=1.8)
                .encode(
                    x=alt.X("Time (min):Q"),
                    y=alt.Y("SOC error (%):Q", scale=alt.Scale(domain=[-2.5, 2.5])),
                    color=alt.Color("Twin:N"),
                    tooltip=["Time (min):Q", "Twin:N", alt.Tooltip("SOC error (%):Q", format=".3f")],
                )
                .properties(height=240)
            )
            st.altair_chart(chart_err, width="stretch", alt="EKF vs Adaptive EKF SOC estimation error")

    with col_right:
        with st.container(border=True):
            st.subheader("Online resistance adaptation (R0)")
            r0_df = pd.DataFrame(
                {
                    "Time (min)": time_min[::step],
                    "Adaptive EKF R0 (mΩ)": aekf.r0_est_ohm[::step] * 1000.0,
                    "True cell R0 (mΩ)": np.full_like(time_min[::step], r0_true_mohm),
                    "Nominal twin R0 (mΩ)": np.full_like(time_min[::step], 45.0),
                }
            ).melt("Time (min)", var_name="Series", value_name="Resistance (mΩ)")
            chart_r0 = (
                alt.Chart(r0_df)
                .mark_line(strokeWidth=2)
                .encode(
                    x="Time (min):Q",
                    y=alt.Y("Resistance (mΩ):Q", scale=alt.Scale(zero=False)),
                    color="Series:N",
                    strokeDash=alt.condition(
                        alt.datum.Series == "Adaptive EKF R0 (mΩ)",
                        alt.value([0]),
                        alt.value([5, 4]),
                    ),
                )
                .properties(height=280)
            )
            st.altair_chart(chart_r0, width="stretch", alt="Online internal resistance adaptation")

        with st.container(border=True):
            st.subheader("Thermal twin vs measured temperature")
            temp_df = pd.DataFrame(
                {
                    "Time (min)": time_min[::step],
                    "Measured temp (°C)": sim.temp_meas_c[::step],
                    "Digital twin expected temp (°C)": aekf.temp_twin_c[::step],
                }
            ).melt("Time (min)", var_name="Signal", value_name="Temperature (°C)")
            chart_temp = (
                alt.Chart(temp_df)
                .mark_line(strokeWidth=1.8)
                .encode(
                    x="Time (min):Q",
                    y=alt.Y("Temperature (°C):Q", scale=alt.Scale(zero=False)),
                    color="Signal:N",
                )
                .properties(height=240)
            )
            st.altair_chart(chart_temp, width="stretch", alt="Measured vs Digital Twin predicted temperature")

with tab_sensors:
    with st.container(border=True):
        st.subheader("Simulated sensor inputs for drive cycle (Fig. 3.2)")
        s_df = pd.DataFrame(
            {
                "Time (min)": time_min[::step],
                "Voltage (V)": sim.voltage_meas_v[::step],
                "Current (A)": sim.current_meas_a[::step],
                "Temperature (°C)": sim.temp_meas_c[::step],
            }
        )
        c_v, c_i, c_t = st.columns(3)
        c_v.line_chart(s_df, x="Time (min)", y="Voltage (V)", height=250, alt="Measured terminal voltage")
        c_i.line_chart(s_df, x="Time (min)", y="Current (A)", height=250, alt="Measured load current")
        c_t.line_chart(s_df, x="Time (min)", y="Temperature (°C)", height=250, alt="Measured cell temperature")

with tab_bench:
    if tab_bench.open:
        with st.container(border=True):
            st.subheader("30-cycle Monte Carlo RMSE evaluation (Table 4.1)")
            st.caption(
                f"Averaged over 30 simulated 3000 s drive cycles (true initial SOC {true_init_pct}%, "
                f"wrong estimator start {est_init_pct}%)."
            )
            with st.spinner("Running 30 perturbed drive-cycle simulations..."):
                bench = cached_drive_cycle_benchmark(
                    n_cycles=30,
                    base_seed=seed + 100,
                    true_initial_soc=true_init_pct / 100.0,
                    wrong_initial_soc=est_init_pct / 100.0,
                )
            bench_df = pd.DataFrame(
                [
                    {
                        "Method": r.method,
                        "RMSE, Full Run (% SOC)": round(r.rmse_full_pct, 2),
                        "RMSE after 10 min (% SOC)": round(r.rmse_after_10min_pct, 2),
                    }
                    for r in bench.rows
                ]
            )
            st.dataframe(bench_df, hide_index=True, width="stretch", alt="30-cycle SOC estimation RMSE summary")
