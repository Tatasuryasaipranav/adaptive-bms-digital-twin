"""Streamlit multipage entrypoint for the AI-Based Adaptive BMS Digital Twin."""

from __future__ import annotations

import pathlib
import sys

ROOT_DIR = str(pathlib.Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import streamlit as st

st.set_page_config(
    page_title="Adaptive BMS Digital Twin",
    page_icon=":material/battery_charging_full:",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "global_seed" not in st.session_state:
    st.session_state.global_seed = 42

with st.sidebar:
    st.markdown("### :material/battery_charging_full: Adaptive BMS Twin")
    st.caption("2.5 Ah Li-ion Digital Twin Prototype · CSE (AI & ML)")
    st.session_state.global_seed = st.number_input(
        "Simulation random seed",
        min_value=1,
        max_value=9999,
        value=int(st.session_state.global_seed),
        step=1,
        help="Fixed random seed used to generate reproducible synthetic drive cycles and ageing runs.",
    )
    st.divider()

page = st.navigation(
    {
        "System": [
            st.Page(
                "app_pages/overview.py",
                title="System overview and architecture",
                icon=":material/hub:",
                default=True,
            ),
            st.Page(
                "app_pages/agent_pipeline.py",
                title="Five-agent closed-loop workflow",
                icon=":material/account_tree:",
            ),
        ],
        "Digital Twin & AI Modules": [
            st.Page(
                "app_pages/live_twin.py",
                title="Digital twin and SOC estimation",
                icon=":material/monitoring:",
            ),
            st.Page(
                "app_pages/health_rul.py",
                title="AI health (SOH) and RUL forecast",
                icon=":material/health_and_safety:",
            ),
            st.Page(
                "app_pages/fault_diagnosis.py",
                title="Fault diagnosis and filtering",
                icon=":material/warning:",
            ),
            st.Page(
                "app_pages/adaptive_charging.py",
                title="Adaptive charging controller",
                icon=":material/bolt:",
            ),
        ],
    },
    position="sidebar",
)

st.title(page.title, icon=page.icon)
page.run()
