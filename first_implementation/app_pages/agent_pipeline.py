"""Page 6: Five-Agent Closed-Loop Workflow Execution & Trace Inspector."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from bms_twin.ui_helpers import cached_agent_workflow

st.markdown(
    "Runs the complete **5-Agent Closed-Loop Workflow** (Section 3.5, Fig. 3.3): "
    "**Monitoring Agent** → **Twin Estimation Agent** → **Diagnosis Agent** → "
    "**Health Agent** → **Charging Agent** over a 50-minute (3000 s) drive cycle."
)

FAULT_CHOICES = {
    "None (healthy operation)": "none",
    "Internal short circuit (20 Ω)": "internal_short",
    "Cooling failure (80% loss)": "cooling_failure",
    "Voltage sensor bias (+60 mV)": "voltage_bias",
}

with st.container(border=True):
    c1, c2, c3, c4 = st.columns(4, vertical_alignment="bottom")
    fault_label = c1.selectbox("Fault scenario", list(FAULT_CHOICES.keys()), index=1)
    onset_s = c2.slider("Fault onset (s)", 700, 2400, 1200, step=100)
    ambient_c = c3.slider("Ambient temp (°C)", 20.0, 40.0, 30.0, step=1.0)
    soh_pct = c4.slider("Estimated SOH (%)", 75.0, 100.0, 90.0, step=1.0)

seed = int(st.session_state.global_seed)
wf = cached_agent_workflow(
    fault_type=FAULT_CHOICES[fault_label],
    fault_onset_s=int(onset_s),
    ambient_temp_c=float(ambient_c),
    soh_pct=float(soh_pct),
    forecast_eol_cycle=480,
    current_cycle=210,
    seed=seed,
)

# Latest snapshot summary
last = wf.snapshots[-1]

with st.container(horizontal=True):
    st.metric("1. Monitoring", "OK" if not last.monitoring.hard_limit_violation else "VIOLATION", last.monitoring.reason, delta_color="off", border=True)
    st.metric("2. Twin SOC / R0", f"{last.twin.soc_pct:.1f}%", f"R0 = {last.twin.r0_mohm:.1f} mΩ", delta_color="off", border=True)
    st.metric(
        "3. Diagnosis",
        "ALARM" if wf.first_alarm_s is not None else "Nominal",
        f"First @ {wf.first_alarm_s} s" if wf.first_alarm_s is not None else "No residual trip",
        delta_color="off",
        border=True,
    )
    st.metric("4. Health", f"{last.health.estimated_soh_pct:.0f}% SOH", f"EOL ~cyc {last.health.forecast_eol_cycle}", delta_color="off", border=True)
    st.metric("5. Charging cap", f"{last.charging.recommended_max_charge_a:.2f} A", last.charging.action, delta_color="off", border=True)

st.space("small")

col_left, col_right = st.columns(2)
step = 3
t_min = wf.time_s[::step] / 60.0

with col_left:
    with st.container(border=True):
        st.subheader("Closed-loop SOC & charge allowance")
        df_loop = pd.DataFrame(
            {
                "Time (min)": t_min,
                "Twin SOC (%)": wf.soc_twin_pct[::step],
                "Max Safe Charge Current (A)": wf.recommended_charge_a[::step],
            }
        )
        base = alt.Chart(df_loop).encode(x="Time (min):Q")
        line_soc = base.mark_line(color="#1d4ed8", strokeWidth=2).encode(
            y=alt.Y("Twin SOC (%):Q", scale=alt.Scale(zero=False))
        )
        line_chg = base.mark_line(color="#059669", strokeWidth=2).encode(
            y=alt.Y("Max Safe Charge Current (A):Q", scale=alt.Scale(domain=[0, 4.0]))
        )
        st.altair_chart(
            alt.layer(line_soc, line_chg).resolve_scale(y="independent").properties(height=270),
            width="stretch",
            alt="Twin SOC and adaptive safe charging current limit over time",
        )

with col_right:
    with st.container(border=True):
        st.subheader("Twin residuals triggering agent response")
        df_res = pd.DataFrame(
            {
                "Time (min)": t_min,
                "Temp residual (°C)": wf.temp_res_c[::step],
                "Voltage residual (mV)": wf.volt_res_mv[::step],
            }
        ).melt("Time (min)", var_name="Residual", value_name="Magnitude")
        chart_res = (
            alt.Chart(df_res)
            .mark_line(strokeWidth=2)
            .encode(x="Time (min):Q", y="Magnitude:Q", color="Residual:N")
            .properties(height=270)
        )
        st.altair_chart(chart_res, width="stretch", alt="Temperature and voltage residuals monitored by Diagnosis agent")

with st.container(border=True):
    st.subheader("Five-agent execution trace (sampled every 10 s)")
    trace_rows = [
        {
            "Time (s)": s.time_s,
            "V_meas (V)": round(s.monitoring.voltage_v, 3),
            "T_meas (°C)": round(s.monitoring.temp_c, 2),
            "Twin SOC (%)": round(s.twin.soc_pct, 2),
            "Twin R0 (mΩ)": round(s.twin.r0_mohm, 1),
            "Temp Res (°C)": round(s.diagnosis.temp_residual_c, 3),
            "Volt Res (mV)": round(s.diagnosis.voltage_residual_mv, 2),
            "Diagnosis": s.diagnosis.status_label,
            "Safe Charge (A)": round(s.charging.recommended_max_charge_a, 2),
            "Charging Action": s.charging.action,
        }
        for s in wf.snapshots
    ]
    trace_df = pd.DataFrame(trace_rows)
    st.dataframe(trace_df, hide_index=True, width="stretch", height=300, alt="5-agent closed-loop execution log")
    st.download_button(
        "Download agent trace (CSV)",
        data=trace_df.to_csv(index=False).encode("utf-8"),
        file_name=f"bms_agent_trace_{FAULT_CHOICES[fault_label]}_seed{seed}.csv",
        mime="text/csv",
        icon=":material/download:",
    )
