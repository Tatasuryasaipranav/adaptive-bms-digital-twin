"""Page 1: System overview, architecture, equations, and nominal parameters."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from bms_twin.models import CellParameters, OCVModel

st.markdown(
    "An interactive software prototype of an **AI-Based Adaptive Battery Management System "
    "using Digital Twin Technology** for a simulated 2.5 Ah lithium-ion cell. "
    "Unlike conventional fixed-rule BMS designs, a live electrical-thermal Digital Twin "
    "runs beside the cell to adapt internal resistance, estimate SOC and SOH, detect faults "
    "via residuals, and regulate charging current."
)

# Project metadata banner
with st.container(border=True):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cell chemistry / rating", "2.5 Ah Li-ion", "3.00–4.20 V OCV")
    c2.metric("Twin sampling rate", "1.0 Hz", "Δt = 1 s")
    c3.metric("Cooperating agents", "5 modules", "Closed-loop pipeline")
    c4.metric("Evaluation basis", "Synthetic", "Reproducible seeded sim")

st.space("small")

# Problem vs Solution comparison
col_prob, col_sol = st.columns(2)
with col_prob:
    with st.container(border=True, height="stretch"):
        st.subheader(":material/error_outline: Limitations of rule-based BMS")
        st.markdown(
            "- **Static thresholds:** Protection only triggers after hard voltage or temperature limits are breached.\n"
            "- **Sensor drift & wrong initial SOC:** Open-loop coulomb counting keeps initial offset errors and drifts under current-sensor bias.\n"
            "- **Ageing blindness:** Fixed charging profiles overheat aged cells with higher internal resistance.\n"
            "- **Late fault visibility:** Incipient internal short circuits or cooling degradation can escalate before fixed cutoffs fire."
        )

with col_sol:
    with st.container(border=True, height="stretch"):
        st.subheader(":material/auto_awesome: Adaptive Digital Twin solution")
        st.markdown(
            "- **3-state Adaptive EKF:** Estimates `[SOC, V1, R0]` online, recovering wrong initial SOC and tracking cell resistance mismatch.\n"
            "- **Coupled lumped thermal twin:** Predicts expected healthy cell temperature in real time.\n"
            "- **ML SOH & RUL forecasting:** Infers capacity fade from 5 partial-charge features and fits the degradation trajectory to 85% EOL.\n"
            "- **Residual diagnosis & thermal-aware charging:** Flags anomalies early and predicts 120 s temperature rise to keep cells ≤ 42 °C."
        )

st.space("small")

# Six-layer architecture diagram
with st.container(border=True):
    st.subheader(":material/schema: Six-layer system architecture (Fig. 3.1)")
    st.markdown(
        """
```mermaid
flowchart TB
    L1["1. Physical Battery Layer\nSimulated 2.5 Ah Li-ion cell (±15% R/C mismatch, ±2% Q mismatch)"]
    L2["2. Data Acquisition Layer\nVoltage (5 mV noise) · Current (50 mA bias, 20 mA noise) · Temp (0.2 °C noise) @ 1 Hz"]
    L3["3. Digital Twin Layer\n1st-Order RC ECM · Lumped Thermal Model · Adaptive EKF (SOC, V1, R0)"]
    L4["4. AI Analytics Layer\nML SOH Estimation · Power-Law RUL Forecast · Residual Fault Diagnosis"]
    L5["5. Adaptive Control Layer\nSOH-Derated Max Current · 120 s Thermal Lookahead (≤ 42 °C, ≤ 4.20 V)"]
    L6["6. Output Layer\nSOC · SOH · EOL Cycle Forecast · Fault Warnings & Protection Alarms"]

    L1 --> L2 --> L3 --> L4 --> L5 --> L6
    L5 -. "current command" .-> L1
```
"""
    )

st.space("small")

# Nominal Parameters & OCV curve
col_table, col_ocv = st.columns([1.15, 1.0])
nominal = CellParameters()

with col_table:
    with st.container(border=True, height="stretch"):
        st.subheader(":material/tune: Nominal parameters (Table 3.1)")
        params_df = pd.DataFrame(
            [
                {"Parameter": "Rated capacity", "Symbol": "Q", "Value": f"{nominal.q_ah:.1f} Ah"},
                {"Parameter": "Series resistance", "Symbol": "R0", "Value": f"{nominal.r0_ohm * 1000:.0f} mΩ"},
                {"Parameter": "Polarisation resistance", "Symbol": "R1", "Value": f"{nominal.r1_ohm * 1000:.0f} mΩ"},
                {"Parameter": "Polarisation capacitance", "Symbol": "C1", "Value": f"{nominal.c1_f:.0f} F"},
                {"Parameter": "Thermal capacitance", "Symbol": "Cth", "Value": f"{nominal.c_th_j_per_k:.0f} J/K"},
                {"Parameter": "Cooling coefficient", "Symbol": "hA", "Value": f"{nominal.ha_w_per_k:.2f} W/K"},
                {"Parameter": "Open-circuit voltage", "Symbol": "OCV", "Value": f"{nominal.ocv_min_v:.2f}–{nominal.ocv_max_v:.2f} V"},
                {"Parameter": "Sampling period", "Symbol": "Δt", "Value": f"{nominal.dt_s:.0f} s"},
            ]
        )
        st.dataframe(
            params_df,
            hide_index=True,
            width="stretch",
            alt="Nominal electrical and thermal parameters of the simulated 2.5 Ah lithium-ion cell",
        )

with col_ocv:
    with st.container(border=True, height="stretch"):
        st.subheader(":material/show_chart: Open-circuit voltage curve OCV(SOC)")
        ocv_model = OCVModel(nominal.ocv_min_v, nominal.ocv_max_v)
        import numpy as np

        soc_grid = np.linspace(0.0, 1.0, 101)
        ocv_df = pd.DataFrame(
            {
                "SOC (%)": soc_grid * 100.0,
                "OCV (V)": ocv_model.ocv(soc_grid),
            }
        )
        st.line_chart(
            ocv_df,
            x="SOC (%)",
            y="OCV (V)",
            height=290,
            alt="Open-circuit voltage versus state of charge from 3.00 V to 4.20 V",
        )

with st.expander(":material/functions: Core mathematical equations implemented in the engine"):
    st.latex(r"\text{SOC}_k = \text{SOC}_{k-1} - \frac{I_k \Delta t}{3600 Q}, \qquad V_{1,k} = a V_{1,k-1} + R_1 (1 - a) I_k, \quad a = \exp\!\left(-\frac{\Delta t}{R_1 C_1}\right)")
    st.latex(r"V_k = \text{OCV}(\text{SOC}_k) - V_{1,k} - R_0 I_k, \qquad C_{\text{th}} \frac{dT}{dt} = I^2 R_0 + \frac{V_1^2}{R_1} - hA(T - T_a)")
    st.latex(r"K_k = P_k H_k^T (H_k P_k H_k^T + R_n)^{-1}, \qquad x_k \leftarrow x_k + K_k (V_{\text{meas},k} - V_{\text{pred},k})")
    st.latex(r"\text{SOH}(n) = 100 \left[ 1 - \alpha \left(\frac{n}{500}\right)^{\beta} \right], \qquad r(k) = \left| \frac{1}{N} \sum_{j} \left(y_{\text{meas}}(j) - y_{\text{twin}}(j)\right) \right|")

st.caption(
    "Project by Tata Surya Sai Pranav (24951A66N6), Merugumala Sri Krishna (24951A66N1), "
    "and Vellanki Shashank (24951A66K8) · Dept. of CSE (AI & ML), IARE, Hyderabad."
)
