"""Unit tests for the Digital Twin BMS engine and Streamlit multipage UI."""

from __future__ import annotations

import pathlib

import numpy as np
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from bms_twin.agents import run_agent_workflow
from bms_twin.charging import compare_charging_strategies
from bms_twin.diagnosis import run_fault_diagnosis
from bms_twin.estimators import compute_rmse_pct, run_adaptive_ekf, run_coulomb_counting, run_standard_ekf
from bms_twin.health_rul import (
    forecast_rul,
    generate_ageing_dataset,
    train_and_evaluate_soh_models,
)
from bms_twin.models import CellParameters, DriveCycleConfig, FaultConfig, OCVModel, simulate_drive_cycle
from api.index import app as vercel_app
from second_implementation.server import app as ev_app

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_ocv_curve_endpoints_and_monotonicity() -> None:
    ocv = OCVModel(3.00, 4.20)
    assert abs(ocv.ocv_scalar(0.0) - 3.00) < 1e-6
    assert abs(ocv.ocv_scalar(1.0) - 4.20) < 1e-6
    socs = np.linspace(0.0, 1.0, 50)
    vals = ocv.ocv(socs)
    assert np.all(np.diff(vals) > 0.0)
    assert np.all(ocv.docv_dsoc(socs) > 0.0)


def test_adaptive_ekf_recovers_initial_soc_and_beats_coulomb_counting() -> None:
    cfg = DriveCycleConfig(duration_s=1800, initial_soc=0.90, seed=42)
    sim = simulate_drive_cycle(config=cfg, nominal_params=CellParameters(), perturb_cell=True)

    cc = run_coulomb_counting(sim.current_meas_a, dt_s=1.0, q_ah=2.5, initial_soc=0.75)
    ekf = run_standard_ekf(sim.current_meas_a, sim.voltage_meas_v, initial_soc=0.75)
    aekf = run_adaptive_ekf(sim.current_meas_a, sim.voltage_meas_v, initial_soc=0.75)

    rmse_cc = compute_rmse_pct(cc, sim.soc_true, start_idx=600)
    rmse_ekf = compute_rmse_pct(ekf.soc_est, sim.soc_true, start_idx=600)
    rmse_aekf = compute_rmse_pct(aekf.soc_est, sim.soc_true, start_idx=600)

    assert rmse_cc > 10.0
    assert rmse_ekf < 1.5
    assert rmse_aekf < 1.0


def test_soh_models_and_rul_forecast() -> None:
    ds = generate_ageing_dataset(n_cells=40, train_cells=30, max_cycles=800, cycle_step=20, seed=7)
    soh = train_and_evaluate_soh_models(ds, seed=7)
    best = min(soh.metrics, key=lambda m: m.rmse)
    assert best.rmse < 1.5
    assert best.r2 > 0.96

    test_cell = int(ds.test_cell_id[0])
    rul = forecast_rul(ds, soh, cell_id=test_cell, cutoff_cycle=300)
    assert len(rul.cycles_grid) > 10
    assert rul.alpha_fit > 0.0


def test_fault_diagnosis_detects_internal_short_and_voltage_bias() -> None:
    for ftype in ("internal_short", "cooling_failure", "voltage_bias"):
        cfg = DriveCycleConfig(duration_s=3000, initial_soc=0.90, seed=123)
        sim = simulate_drive_cycle(
            config=cfg,
            nominal_params=CellParameters(),
            fault=FaultConfig(fault_type=ftype, onset_s=1200),  # type: ignore[arg-type]
        )
        res = run_fault_diagnosis(sim)
        assert res.first_twin_alarm_s is not None
        assert res.first_twin_alarm_s >= 1200
        assert res.first_fixed_alarm_s is None


def test_adaptive_charging_keeps_temperature_at_or_below_limit() -> None:
    comp = compare_charging_strategies(ambient_temps_c=(35.0,), focus_ambient_c=35.0)
    assert comp.fixed.peak_temp_c > 45.0
    assert comp.adaptive.peak_temp_c <= 42.2
    assert comp.adaptive.charging_time_min > comp.fixed.charging_time_min


def test_five_agent_workflow_runs_end_to_end() -> None:
    wf = run_agent_workflow(fault_type="internal_short", fault_onset_s=1200, seed=42)
    assert len(wf.snapshots) > 100
    assert wf.first_alarm_s is not None and wf.first_alarm_s >= 1200


def test_streamlit_first_implementation_renders_without_errors() -> None:
    at = AppTest.from_file(str(ROOT / "first_implementation" / "streamlit_app.py"), default_timeout=20).run()
    assert not at.exception

    for page_path in (
        "app_pages/agent_pipeline.py",
        "app_pages/live_twin.py",
        "app_pages/health_rul.py",
        "app_pages/fault_diagnosis.py",
        "app_pages/adaptive_charging.py",
    ):
        at.switch_page(page_path).run(timeout=40)
        assert not at.exception, f"Exception on {page_path}: {at.exception}"


def test_ev_cockpit_second_implementation_api() -> None:
    client = TestClient(ev_app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Adaptive BMS Digital Twin Cockpit" in r_home.text

    r_ov = client.get("/api/overview")
    assert r_ov.status_code == 200
    assert r_ov.json()["nominal"]["q_ah"] == 2.5

    r_drv = client.post(
        "/api/simulate-drive",
        json={"seed": 42, "fault_type": "internal_short", "fault_onset_s": 1200},
    )
    assert r_drv.status_code == 200
    drv = r_drv.json()
    assert len(drv["series"]) == 1500
    assert drv["summary"]["first_twin_alarm_s"] >= 1200
    assert drv["summary"]["first_fixed_alarm_s"] is None

    r_chg = client.post("/api/charging", json={"ambient_temp_c": 35.0, "soh_pct": 85.0})
    assert r_chg.status_code == 200
    chg = r_chg.json()
    assert chg["fixed"]["peak_temp_c"] > 45.0
    assert chg["adaptive"]["peak_temp_c"] <= 42.2

    r_hlth = client.get("/api/health-rul?seed=42&cutoff_cycle=300")
    assert r_hlth.status_code == 200
    hlth = r_hlth.json()
    assert hlth["dataset_samples"] == 6480
    assert len(hlth["soh_metrics"]) == 3

    vercel_client = TestClient(vercel_app)
    assert vercel_client.get("/api/overview").status_code == 200
    assert vercel_client.get("/static/car_scene.js").status_code == 200
