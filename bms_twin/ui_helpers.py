"""Cached wrappers for expensive simulation and ML workflows in Streamlit."""

from __future__ import annotations

import streamlit as st

from bms_twin.agents import AgentWorkflowResult, run_agent_workflow
from bms_twin.charging import ChargingComparisonResult, compare_charging_strategies
from bms_twin.diagnosis import (
    FaultBenchmarkResult,
    FaultDiagnosisResult,
    ResidualThresholds,
    evaluate_fault_detection_benchmark,
    run_fault_diagnosis,
)
from bms_twin.estimators import (
    DriveCycleBenchmarkResult,
    run_adaptive_ekf,
    run_coulomb_counting,
    run_drive_cycle_benchmark,
    run_standard_ekf,
)
from bms_twin.health_rul import (
    AgeingDataset,
    RULBenchmarkRow,
    SOHBenchmarkResult,
    evaluate_rul_benchmark,
    generate_ageing_dataset,
    train_and_evaluate_soh_models,
)
from bms_twin.models import CellParameters, DriveCycleConfig, FaultConfig, OCVModel, simulate_drive_cycle


@st.cache_data(ttl="1h", max_entries=16, show_spinner=False)
def cached_drive_cycle_benchmark(
    n_cycles: int, base_seed: int, true_initial_soc: float, wrong_initial_soc: float
) -> DriveCycleBenchmarkResult:
    return run_drive_cycle_benchmark(
        n_cycles=n_cycles,
        base_seed=base_seed,
        true_initial_soc=true_initial_soc,
        wrong_initial_soc=wrong_initial_soc,
    )


@st.cache_data(ttl="1h", max_entries=32, show_spinner=False)
def cached_single_twin_run(
    seed: int,
    true_initial_soc: float,
    estimator_initial_soc: float,
    ambient_temp_c: float,
    duration_s: int,
    perturb_cell: bool,
):
    nominal = CellParameters()
    ocv = OCVModel(nominal.ocv_min_v, nominal.ocv_max_v)
    cfg = DriveCycleConfig(
        duration_s=duration_s,
        initial_soc=true_initial_soc,
        ambient_temp_c=ambient_temp_c,
        seed=seed,
    )
    sim = simulate_drive_cycle(config=cfg, nominal_params=nominal, perturb_cell=perturb_cell)
    cc_wrong = run_coulomb_counting(
        sim.current_meas_a, dt_s=nominal.dt_s, q_ah=nominal.q_ah, initial_soc=estimator_initial_soc
    )
    cc_correct = run_coulomb_counting(
        sim.current_meas_a, dt_s=nominal.dt_s, q_ah=nominal.q_ah, initial_soc=true_initial_soc
    )
    ekf = run_standard_ekf(
        sim.current_meas_a,
        sim.voltage_meas_v,
        twin_params=nominal,
        ocv_model=ocv,
        initial_soc=estimator_initial_soc,
        ambient_temp_c=ambient_temp_c,
    )
    aekf = run_adaptive_ekf(
        sim.current_meas_a,
        sim.voltage_meas_v,
        twin_params=nominal,
        ocv_model=ocv,
        initial_soc=estimator_initial_soc,
        ambient_temp_c=ambient_temp_c,
    )
    return sim, cc_wrong, cc_correct, ekf, aekf


@st.cache_data(ttl="2h", max_entries=4, show_spinner=False)
def cached_ageing_and_soh(seed: int = 42) -> tuple[AgeingDataset, SOHBenchmarkResult, list[RULBenchmarkRow]]:
    ds = generate_ageing_dataset(seed=seed)
    soh = train_and_evaluate_soh_models(ds, seed=seed)
    rul = evaluate_rul_benchmark(ds, soh)
    return ds, soh, rul


@st.cache_data(ttl="1h", max_entries=32, show_spinner=False)
def cached_fault_diagnosis(
    fault_type: str,
    onset_s: int,
    seed: int,
    ambient_temp_c: float,
    temp_thresh_c: float,
    volt_thresh_mv: float,
    soc_div_thresh_pct: float,
) -> FaultDiagnosisResult:
    cfg = DriveCycleConfig(duration_s=3000, ambient_temp_c=ambient_temp_c, initial_soc=0.90, seed=seed)
    fault = FaultConfig(fault_type=fault_type, onset_s=onset_s)  # type: ignore[arg-type]
    sim = simulate_drive_cycle(config=cfg, nominal_params=CellParameters(), fault=fault, perturb_cell=True)
    thresholds = ResidualThresholds(
        temp_residual_c=temp_thresh_c,
        voltage_residual_mv=volt_thresh_mv,
        soc_divergence_pct=soc_div_thresh_pct,
    )
    return run_fault_diagnosis(sim, thresholds=thresholds)


@st.cache_data(ttl="1h", max_entries=8, show_spinner=False)
def cached_fault_benchmark(n_runs: int, seed: int) -> FaultBenchmarkResult:
    return evaluate_fault_detection_benchmark(n_runs=n_runs, seed=seed)


@st.cache_data(ttl="1h", max_entries=24, show_spinner=False)
def cached_charging_comparison(
    focus_ambient_c: float, soh_pct: float, resistance_factor: float, temp_limit_c: float
) -> ChargingComparisonResult:
    return compare_charging_strategies(
        ambient_temps_c=(25.0, 35.0, 40.0),
        focus_ambient_c=focus_ambient_c,
        soh_pct=soh_pct,
        resistance_factor=resistance_factor,
        temp_limit_c=temp_limit_c,
    )


@st.cache_data(ttl="1h", max_entries=24, show_spinner=False)
def cached_agent_workflow(
    fault_type: str,
    fault_onset_s: int,
    ambient_temp_c: float,
    soh_pct: float,
    forecast_eol_cycle: int,
    current_cycle: int,
    seed: int,
) -> AgentWorkflowResult:
    return run_agent_workflow(
        fault_type=fault_type,
        fault_onset_s=fault_onset_s,
        ambient_temp_c=ambient_temp_c,
        soh_pct=soh_pct,
        forecast_eol_cycle=forecast_eol_cycle,
        current_cycle=current_cycle,
        seed=seed,
    )
