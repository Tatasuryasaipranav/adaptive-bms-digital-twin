"""Page 5: Health- and Temperature-Aware Adaptive Charging Controller."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from bms_twin.ui_helpers import cached_charging_comparison

st.markdown(
    "Compares **Fixed CC-CV** (3.75 A up to 4.20 V) against the **Adaptive Twin Charging Controller** "
    "(health-derated current + 120 s thermal lookahead keeping predicted temperature ≤ 42 °C and V ≤ 4.20 V) "
    "when charging an aged cell from **10% to 80% SOC**."
)

with st.container(border=True):
    c1, c2, c3, c4 = st.columns(4, vertical_alignment="bottom")
    focus_ambient = c1.segmented_control("Ambient temp (°C)", options=[25.0, 35.0, 40.0], default=35.0) or 35.0
    soh_pct = c2.slider("Cell SOH (%)", 70.0, 100.0, 85.0, step=1.0)
    r_factor = c3.slider("Resistance factor (×R_nom)", 1.0, 2.0, 1.4, step=0.05)
    temp_limit = c4.slider("Max temp target (°C)", 38.0, 46.0, 42.0, step=0.5)

comp = cached_charging_comparison(
    focus_ambient_c=float(focus_ambient),
    soh_pct=float(soh_pct),
    resistance_factor=float(r_factor),
    temp_limit_c=float(temp_limit),
)

fixed = comp.fixed
adapt = comp.adaptive
temp_reduction = fixed.peak_temp_c - adapt.peak_temp_c
time_delta = adapt.charging_time_min - fixed.charging_time_min

with st.container(horizontal=True):
    st.metric("Fixed CC-CV peak temp", f"{fixed.peak_temp_c:.1f} °C", f"{fixed.charging_time_min:.1f} min", delta_color="off", border=True)
    st.metric(
        "Adaptive peak temp",
        f"{adapt.peak_temp_c:.1f} °C",
        f"-{temp_reduction:.1f} °C cooler",
        delta_color="normal",
        border=True,
    )
    st.metric(
        "Adaptive charge time",
        f"{adapt.charging_time_min:.1f} min",
        f"{time_delta:+.1f} min trade-off",
        delta_color="off",
        border=True,
    )
    st.metric(
        "Average current",
        f"{adapt.avg_current_a:.2f} A",
        f"vs {fixed.avg_current_a:.2f} A fixed",
        delta_color="off",
        border=True,
    )

st.space("small")

col_cur, col_tmp = st.columns(2)

# Build combined dataframe for plotting
df_fixed = pd.DataFrame(
    {
        "Time (min)": fixed.time_min[::3],
        "Current (A)": fixed.current_a[::3],
        "Temperature (°C)": fixed.temp_c[::3],
        "Voltage (V)": fixed.voltage_v[::3],
        "SOC (%)": fixed.soc_pct[::3],
        "Strategy": "Fixed CC-CV",
    }
)
df_adapt = pd.DataFrame(
    {
        "Time (min)": adapt.time_min[::3],
        "Current (A)": adapt.current_a[::3],
        "Temperature (°C)": adapt.temp_c[::3],
        "Voltage (V)": adapt.voltage_v[::3],
        "SOC (%)": adapt.soc_pct[::3],
        "Strategy": "Adaptive (twin)",
    }
)
df_all = pd.concat([df_fixed, df_adapt], ignore_index=True)

with col_cur:
    with st.container(border=True):
        st.subheader(f"Charging current profile @ {focus_ambient:.0f} °C (Fig. 4.5 top)")
        chart_i = (
            alt.Chart(df_all)
            .mark_line(strokeWidth=2.2)
            .encode(
                x="Time (min):Q",
                y=alt.Y("Current (A):Q", scale=alt.Scale(domain=[0, 4.1])),
                color="Strategy:N",
                strokeDash=alt.condition(
                    alt.datum.Strategy == "Fixed CC-CV",
                    alt.value([5, 4]),
                    alt.value([0]),
                ),
            )
            .properties(height=280)
        )
        st.altair_chart(chart_i, width="stretch", alt="Fixed vs Adaptive charging current over time")

with col_tmp:
    with st.container(border=True):
        st.subheader(f"Cell temperature vs. {temp_limit:.0f} °C limit (Fig. 4.5 bottom)")
        chart_t = (
            alt.Chart(df_all)
            .mark_line(strokeWidth=2.2)
            .encode(
                x="Time (min):Q",
                y=alt.Y("Temperature (°C):Q", scale=alt.Scale(zero=False)),
                color="Strategy:N",
                strokeDash=alt.condition(
                    alt.datum.Strategy == "Fixed CC-CV",
                    alt.value([5, 4]),
                    alt.value([0]),
                ),
            )
        )
        limit_rule = (
            alt.Chart(pd.DataFrame({"limit": [float(temp_limit)]}))
            .mark_rule(strokeDash=[3, 3], color="#dc2626", strokeWidth=1.6)
            .encode(y="limit:Q")
        )
        st.altair_chart((chart_t + limit_rule).properties(height=280), width="stretch", alt="Cell temperature during charging")

st.space("small")

col_v, col_tbl = st.columns([1.0, 1.1])
with col_v:
    with st.container(border=True, height="stretch"):
        st.subheader("Terminal voltage & SOC progression")
        chart_v = (
            alt.Chart(df_all)
            .mark_line(strokeWidth=2)
            .encode(
                x="Time (min):Q",
                y=alt.Y("Voltage (V):Q", scale=alt.Scale(domain=[3.3, 4.25])),
                color="Strategy:N",
            )
            .properties(height=240)
        )
        st.altair_chart(chart_v, width="stretch", alt="Terminal voltage progression during charging")

with col_tbl:
    with st.container(border=True, height="stretch"):
        st.subheader("Ambient temperature comparison (Table 4.5)")
        tbl_df = pd.DataFrame(
            [
                {
                    "Ambient (°C)": int(r.ambient_c),
                    "Strategy": r.strategy,
                    "Charging Time (min)": round(r.charging_time_min, 1),
                    "Peak Temp. (°C)": round(r.peak_temp_c, 1),
                    "Average Current (A)": round(r.avg_current_a, 2),
                }
                for r in comp.summary_rows
            ]
        )
        st.dataframe(tbl_df, hide_index=True, width="stretch", alt="Comparison of Fixed CC-CV and Adaptive charging")
