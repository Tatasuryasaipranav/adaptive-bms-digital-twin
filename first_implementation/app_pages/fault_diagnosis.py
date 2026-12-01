"""Page 4: Residual-based Fault Diagnosis & Condition Filtering."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from bms_twin.ui_helpers import cached_fault_benchmark, cached_fault_diagnosis

st.markdown(
    "Evaluates the **Condition-Based Filtering Mechanism** (Table 3.3). Fixed BMS voltage and "
    "temperature limits often miss incipient faults during a 50-minute drive cycle, whereas "
    "moving-average residuals between the physical cell and its synchronized Digital Twin flag "
    "internal short circuits, cooling loss, and sensor bias early."
)

FAULT_OPTIONS = {
    "Healthy baseline (no fault)": "none",
    "Internal short circuit (20 Ω path)": "internal_short",
    "Cooling failure (80% loss of hA)": "cooling_failure",
    "Voltage sensor bias (+60 mV)": "voltage_bias",
}

with st.container(border=True):
    c1, c2, c3 = st.columns([1.4, 1.0, 1.0], vertical_alignment="bottom")
    fault_label = c1.selectbox("Injected scenario", list(FAULT_OPTIONS.keys()), index=1)
    onset_min = c2.slider("Fault onset (min)", 12, 40, 20, step=1)
    ambient_c = c3.slider("Ambient temp (°C)", 15.0, 40.0, 25.0, step=1.0)

    with st.expander(":material/tune: Residual alarm thresholds (Table 3.3 defaults)"):
        t1, t2, t3 = st.columns(3)
        temp_thresh = t1.number_input("Temp residual threshold (°C)", 0.10, 2.00, 0.47, step=0.05)
        volt_thresh = t2.number_input("Voltage residual threshold (mV)", 1.0, 30.0, 4.4, step=0.5)
        soc_thresh = t3.number_input("SOC divergence threshold (%)", 0.10, 2.50, 0.95, step=0.05)

fault_type = FAULT_OPTIONS[fault_label]
seed = int(st.session_state.global_seed)

diag = cached_fault_diagnosis(
    fault_type=fault_type,
    onset_s=onset_min * 60,
    seed=seed,
    ambient_temp_c=ambient_c,
    temp_thresh_c=float(temp_thresh),
    volt_thresh_mv=float(volt_thresh),
    soc_div_thresh_pct=float(soc_thresh),
)

twin_status = f"Alarm @ {diag.first_twin_alarm_s} s" if diag.first_twin_alarm_s is not None else "No alarm"
fixed_status = f"Alarm @ {diag.first_fixed_alarm_s} s" if diag.first_fixed_alarm_s is not None else "No alarm"
delay_val = f"{diag.detection_delay_s} s" if diag.detection_delay_s is not None else "—"

with st.container(horizontal=True):
    st.metric("Digital Twin alarm", twin_status, border=True)
    st.metric("Fixed-limit alarm", fixed_status, border=True)
    st.metric("Detection delay", delay_val, f"Onset @ {onset_min * 60} s", delta_color="off", border=True)
    st.metric("Peak cell temp", f"{diag.sim.temp_meas_c.max():.1f} °C", "Limit 60 °C", delta_color="off", border=True)

st.space("small")

tab_res, tab_table, tab_bench = st.tabs(
    [
        ":material/ssid_chart: Residual trajectories (Fig. 4.4)",
        ":material/checklist: Condition filtering checks (Table 3.3)",
        ":material/science: Multi-run benchmark (Table 4.4)",
    ],
    on_change="rerun",
)

with tab_res:
    t_min = diag.sim.time_s / 60.0
    step = 2

    col_t, col_v = st.columns(2)
    with col_t:
        with st.container(border=True):
            st.subheader("Temperature residual (60 s avg)")
            df_t = pd.DataFrame(
                {
                    "Time (min)": t_min[::step],
                    "Temperature residual (°C)": diag.temp_residual_60s_c[::step],
                    "Alarm threshold (°C)": float(temp_thresh),
                }
            ).melt("Time (min)", var_name="Series", value_name="Value (°C)")
            chart_t = (
                alt.Chart(df_t)
                .mark_line(strokeWidth=2)
                .encode(
                    x="Time (min):Q",
                    y="Value (°C):Q",
                    color="Series:N",
                    strokeDash=alt.condition(
                        alt.datum.Series == "Alarm threshold (°C)",
                        alt.value([5, 4]),
                        alt.value([0]),
                    ),
                )
            )
            if fault_type != "none":
                rule_t = alt.Chart(pd.DataFrame({"x": [onset_min]})).mark_rule(
                    strokeDash=[3, 3], color="#64748b"
                ).encode(x="x:Q")
                chart_t = chart_t + rule_t
            st.altair_chart(chart_t.properties(height=270), width="stretch", alt="60-second temperature residual")

    with col_v:
        with st.container(border=True):
            st.subheader("Voltage innovation residual (30 s avg)")
            df_v = pd.DataFrame(
                {
                    "Time (min)": t_min[::step],
                    "Voltage residual (mV)": diag.voltage_residual_30s_mv[::step],
                    "Alarm threshold (mV)": float(volt_thresh),
                }
            ).melt("Time (min)", var_name="Series", value_name="Value (mV)")
            chart_v = (
                alt.Chart(df_v)
                .mark_line(strokeWidth=2)
                .encode(
                    x="Time (min):Q",
                    y="Value (mV):Q",
                    color="Series:N",
                    strokeDash=alt.condition(
                        alt.datum.Series == "Alarm threshold (mV)",
                        alt.value([5, 4]),
                        alt.value([0]),
                    ),
                )
            )
            if fault_type != "none":
                rule_v = alt.Chart(pd.DataFrame({"x": [onset_min]})).mark_rule(
                    strokeDash=[3, 3], color="#64748b"
                ).encode(x="x:Q")
                chart_v = chart_v + rule_v
            st.altair_chart(chart_v.properties(height=270), width="stretch", alt="30-second voltage innovation residual")

    with st.container(border=True):
        st.subheader("5-minute SOC divergence (EKF vs. Coulomb counting)")
        df_s = pd.DataFrame(
            {
                "Time (min)": t_min[::step],
                "SOC divergence (%)": diag.soc_divergence_60s_pct[::step],
                "Alarm threshold (%)": float(soc_thresh),
            }
        ).melt("Time (min)", var_name="Series", value_name="Divergence (% SOC)")
        chart_s = (
            alt.Chart(df_s)
            .mark_line(strokeWidth=2)
            .encode(
                x="Time (min):Q",
                y="Divergence (% SOC):Q",
                color="Series:N",
                strokeDash=alt.condition(
                    alt.datum.Series == "Alarm threshold (%)",
                    alt.value([5, 4]),
                    alt.value([0]),
                ),
            )
            .properties(height=220)
        )
        st.altair_chart(chart_s, width="stretch", alt="SOC divergence residual over time")

with tab_table:
    with st.container(border=True):
        st.subheader("Evaluated condition filters (Table 3.3)")
        chk_df = pd.DataFrame(
            [
                {
                    "Check": c.check,
                    "Condition": c.condition,
                    "Action": c.action,
                    "Triggered": "Yes" if c.triggered else "No",
                    "Observed peak": c.peak_value,
                    "First trigger": f"{c.first_trigger_s} s" if c.first_trigger_s is not None else "—",
                }
                for c in diag.condition_checks
            ]
        )
        st.dataframe(chk_df, hide_index=True, width="stretch", alt="Condition-based filter evaluation results")

with tab_bench:
    if tab_bench.open:
        with st.container(border=True):
            st.subheader("Monte Carlo fault detection benchmark (Table 4.4)")
            n_runs = st.slider("Runs per scenario (calibrated + evaluated)", 10, 50, 25, step=5)
            with st.spinner("Calibrating healthy residual thresholds and evaluating fault scenarios..."):
                fb = cached_fault_benchmark(n_runs=n_runs, seed=seed + 900)
            st.caption(
                f"Calibrated thresholds — Temp residual: {fb.thresholds.temp_residual_c:.2f} °C · "
                f"Voltage residual: {fb.thresholds.voltage_residual_mv:.2f} mV · "
                f"SOC divergence: {fb.thresholds.soc_divergence_pct:.2f}%"
            )
            fb_df = pd.DataFrame(
                [
                    {
                        "Test Case": r.test_case,
                        "Twin-Based Alarm (%)": round(r.twin_based_alarm_pct, 1),
                        "Fixed-Limit Alarm (%)": round(r.fixed_limit_alarm_pct, 1),
                        "Median Twin Delay (s)": (
                            f"{r.median_twin_delay_s:.0f}" if r.median_twin_delay_s is not None else "—"
                        ),
                    }
                    for r in fb.rows
                ]
            )
            st.dataframe(fb_df, hide_index=True, width="stretch", alt="Fault detection rates and median delays")
