"""FastAPI backend serving the EV Car Digital Twin Cockpit (Second Implementation)."""

from __future__ import annotations

import pathlib
import sys
from functools import lru_cache
from typing import Literal

import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from bms_twin.agents import ChargingAgent, DiagnosisAgent, HealthAgent, MonitoringAgent
from bms_twin.charging import compare_charging_strategies
from bms_twin.diagnosis import (
    ResidualThresholds,
    compute_residuals,
    evaluate_fault_detection_benchmark,
)
from bms_twin.estimators import (
    compute_rmse_pct,
    run_adaptive_ekf,
    run_coulomb_counting,
    run_drive_cycle_benchmark,
    run_standard_ekf,
)
from bms_twin.health_rul import (
    evaluate_rul_benchmark,
    forecast_rul,
    generate_ageing_dataset,
    train_and_evaluate_soh_models,
)
from bms_twin.models import CellParameters, DriveCycleConfig, FaultConfig, OCVModel, simulate_drive_cycle

STATIC_DIR = pathlib.Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="EV Car Adaptive BMS Digital Twin",
    version="2.0.0",
    description="Automotive EV cockpit backend powered by the bms_twin physics and AI engine.",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class DriveSimulationRequest(BaseModel):
    seed: int = Field(default=42, ge=1, le=9999)
    true_initial_soc_pct: float = Field(default=90.0, ge=50.0, le=98.0)
    estimator_initial_soc_pct: float = Field(default=75.0, ge=30.0, le=98.0)
    ambient_temp_c: float = Field(default=25.0, ge=10.0, le=45.0)
    duration_s: int = Field(default=3000, ge=600, le=3600)
    perturb_cell: bool = True
    fault_type: Literal["none", "internal_short", "cooling_failure", "voltage_bias"] = "none"
    fault_onset_s: int = Field(default=1200, ge=650, le=2800)
    soh_pct: float = Field(default=92.0, ge=65.0, le=100.0)
    temp_thresh_c: float = Field(default=0.47, ge=0.10, le=2.0)
    volt_thresh_mv: float = Field(default=4.4, ge=1.0, le=30.0)
    soc_div_thresh_pct: float = Field(default=0.95, ge=0.10, le=2.5)


class ChargingRequest(BaseModel):
    ambient_temp_c: float = Field(default=35.0, ge=15.0, le=45.0)
    soh_pct: float = Field(default=85.0, ge=65.0, le=100.0)
    resistance_factor: float = Field(default=1.4, ge=1.0, le=2.2)
    temp_limit_c: float = Field(default=42.0, ge=36.0, le=48.0)


@lru_cache(maxsize=4)
def _cached_ageing_bundle(seed: int):
    ds = generate_ageing_dataset(seed=seed)
    soh = train_and_evaluate_soh_models(ds, seed=seed)
    rul = evaluate_rul_benchmark(ds, soh)
    return ds, soh, rul


@lru_cache(maxsize=6)
def _cached_soc_benchmark(seed: int):
    return run_drive_cycle_benchmark(n_cycles=30, base_seed=seed + 100)


@lru_cache(maxsize=6)
def _cached_fault_benchmark(seed: int, n_runs: int):
    return evaluate_fault_detection_benchmark(n_runs=n_runs, seed=seed + 900, thresholds=ResidualThresholds())


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/overview")
def get_overview() -> dict:
    nom = CellParameters()
    ocv = OCVModel(nom.ocv_min_v, nom.ocv_max_v)
    soc_grid = np.linspace(0.0, 1.0, 51)
    return {
        "nominal": {
            "q_ah": nom.q_ah,
            "r0_mohm": nom.r0_ohm * 1000.0,
            "r1_mohm": nom.r1_ohm * 1000.0,
            "c1_f": nom.c1_f,
            "c_th_j_per_k": nom.c_th_j_per_k,
            "ha_w_per_k": nom.ha_w_per_k,
            "ocv_min_v": nom.ocv_min_v,
            "ocv_max_v": nom.ocv_max_v,
            "dt_s": nom.dt_s,
        },
        "ocv_curve": [
            {"soc_pct": round(float(s * 100.0), 1), "ocv_v": round(float(v), 4)}
            for s, v in zip(soc_grid, ocv.ocv(soc_grid))
        ],
    }


@app.post("/api/simulate-drive")
def simulate_drive(req: DriveSimulationRequest) -> dict:
    nominal = CellParameters()
    ocv = OCVModel(nominal.ocv_min_v, nominal.ocv_max_v)
    cfg = DriveCycleConfig(
        duration_s=req.duration_s,
        initial_soc=req.true_initial_soc_pct / 100.0,
        ambient_temp_c=req.ambient_temp_c,
        seed=req.seed,
    )
    fault = FaultConfig(fault_type=req.fault_type, onset_s=req.fault_onset_s)
    sim = simulate_drive_cycle(
        config=cfg, nominal_params=nominal, fault=fault, perturb_cell=req.perturb_cell
    )

    est_init = req.estimator_initial_soc_pct / 100.0
    # When a fault is injected, fault diagnosis uses synchronized start (Section 3.4) unless user intentionally mismatched
    cc = run_coulomb_counting(
        sim.current_meas_a, dt_s=nominal.dt_s, q_ah=nominal.q_ah, initial_soc=est_init
    )
    ekf = run_standard_ekf(
        sim.current_meas_a,
        sim.voltage_meas_v,
        twin_params=nominal,
        ocv_model=ocv,
        initial_soc=est_init,
        ambient_temp_c=req.ambient_temp_c,
    )
    aekf = run_adaptive_ekf(
        sim.current_meas_a,
        sim.voltage_meas_v,
        twin_params=nominal,
        ocv_model=ocv,
        initial_soc=est_init,
        ambient_temp_c=req.ambient_temp_c,
    )

    # For residual diagnosis, synchronize EKF/CC at true initial SOC as described in Section 3.4
    if abs(est_init - cfg.initial_soc) > 1e-4:
        aekf_diag = run_adaptive_ekf(
            sim.current_meas_a,
            sim.voltage_meas_v,
            twin_params=nominal,
            ocv_model=ocv,
            initial_soc=cfg.initial_soc,
            ambient_temp_c=req.ambient_temp_c,
        )
        cc_diag = run_coulomb_counting(
            sim.current_meas_a, dt_s=nominal.dt_s, q_ah=nominal.q_ah, initial_soc=cfg.initial_soc
        )
    else:
        aekf_diag = aekf
        cc_diag = cc

    temp_res, volt_res_mv, soc_div_pct = compute_residuals(sim, aekf_diag, cc_diag, dt_s=nominal.dt_s)

    thresholds = ResidualThresholds(
        temp_residual_c=req.temp_thresh_c,
        voltage_residual_mv=req.volt_thresh_mv,
        soc_divergence_pct=req.soc_div_thresh_pct,
    )
    monitor = MonitoringAgent()
    diag_agent = DiagnosisAgent(thresholds)
    health_agent = HealthAgent(soh_pct=req.soh_pct, forecast_eol_cycle=480, current_cycle=210)
    charge_agent = ChargingAgent(nominal)
    health_out = health_agent.step()

    stride = 2
    n = len(sim.time_s)
    series: list[dict] = []
    first_twin_alarm_s: int | None = None
    first_fixed_alarm_s: int | None = None

    # Pre-scan 1 Hz for exact first alarm timestamps
    for k in range(n):
        t_s = int(sim.time_s[k])
        mon = monitor.step(float(sim.voltage_meas_v[k]), float(sim.current_meas_a[k]), float(sim.temp_meas_c[k]))
        d = diag_agent.step(t_s, float(temp_res[k]), float(volt_res_mv[k]), float(soc_div_pct[k]))
        if mon.hard_limit_violation and first_fixed_alarm_s is None:
            first_fixed_alarm_s = t_s
        if d.fault_warning and first_twin_alarm_s is None:
            first_twin_alarm_s = t_s

    # Smooth simulated vehicle speed (km/h) derived from load current for EV cockpit feel
    speed_kmh = 0.0
    for k in range(0, n, stride):
        t_s = int(sim.time_s[k])
        v_meas = float(sim.voltage_meas_v[k])
        i_meas = float(sim.current_meas_a[k])
        t_meas = float(sim.temp_meas_c[k])
        mon = monitor.step(v_meas, i_meas, t_meas)
        d = diag_agent.step(t_s, float(temp_res[k]), float(volt_res_mv[k]), float(soc_div_pct[k]))
        chg = charge_agent.step(
            monitoring=mon,
            diagnosis=d,
            health=health_out,
            soc_est=float(aekf.soc_est[k]),
            v1_est_v=float(aekf.v1_est_v[k]),
            r0_est_ohm=float(aekf.r0_est_ohm[k]),
            temp_c=t_meas,
            ambient_temp_c=req.ambient_temp_c,
        )

        # Map cell current [-1.5, 3.5] A to plausible EV cruising/regen speed (0..115 km/h)
        target_speed = max(0.0, min(120.0, 42.0 + i_meas * 18.0))
        speed_kmh = 0.72 * speed_kmh + 0.28 * target_speed

        series.append(
            {
                "t_s": t_s,
                "v_meas": round(v_meas, 3),
                "i_meas": round(i_meas, 3),
                "t_meas": round(t_meas, 2),
                "t_twin": round(float(aekf_diag.temp_twin_c[k]), 2),
                "soc_true": round(float(sim.soc_true[k] * 100.0), 2),
                "soc_cc": round(float(cc[k] * 100.0), 2),
                "soc_ekf": round(float(ekf.soc_est[k] * 100.0), 2),
                "soc_aekf": round(float(aekf.soc_est[k] * 100.0), 2),
                "r0_est_mohm": round(float(aekf.r0_est_ohm[k] * 1000.0), 2),
                "temp_res_c": round(float(temp_res[k]), 3),
                "volt_res_mv": round(float(volt_res_mv[k]), 2),
                "soc_div_pct": round(float(soc_div_pct[k]), 3),
                "hard_alarm": mon.hard_limit_violation,
                "hard_reason": mon.reason,
                "twin_alarm": d.fault_warning,
                "diag_status": d.status_label,
                "safe_charge_a": round(chg.recommended_max_charge_a, 2),
                "charge_action": chg.action,
                "speed_kmh": round(speed_kmh, 1),
                "pack_power_kw": round(v_meas * i_meas * 0.96, 2),  # 96s10p EV pack equivalent scale
            }
        )

    settle_idx = min(n - 1, 600)
    return {
        "summary": {
            "true_r0_mohm": round(sim.cell_params.r0_ohm * 1000.0, 2),
            "true_q_ah": round(sim.cell_params.q_ah, 3),
            "adapted_r0_mohm": round(float(aekf.r0_est_ohm[-1] * 1000.0), 2),
            "rmse_cc_post10": round(compute_rmse_pct(cc, sim.soc_true, settle_idx), 2),
            "rmse_ekf_post10": round(compute_rmse_pct(ekf.soc_est, sim.soc_true, settle_idx), 2),
            "rmse_aekf_post10": round(compute_rmse_pct(aekf.soc_est, sim.soc_true, settle_idx), 2),
            "first_twin_alarm_s": first_twin_alarm_s,
            "first_fixed_alarm_s": first_fixed_alarm_s,
            "detection_delay_s": (
                (first_twin_alarm_s - req.fault_onset_s)
                if (req.fault_type != "none" and first_twin_alarm_s is not None and first_twin_alarm_s >= req.fault_onset_s)
                else None
            ),
            "peak_temp_c": round(float(np.max(sim.temp_meas_c)), 2),
            "fault_type": req.fault_type,
            "fault_onset_s": req.fault_onset_s,
            "soh_pct": req.soh_pct,
            "thresholds": {
                "temp_res_c": req.temp_thresh_c,
                "volt_res_mv": req.volt_thresh_mv,
                "soc_div_pct": req.soc_div_thresh_pct,
            },
        },
        "series": series,
    }


@app.get("/api/health-rul")
def get_health_rul(
    seed: int = 42,
    cell_id: int | None = None,
    cutoff_cycle: int = 300,
    model_name: str | None = None,
) -> dict:
    ds, soh_bench, rul_bench = _cached_ageing_bundle(seed)
    chosen_model = model_name if model_name in soh_bench.test_predictions else soh_bench.best_model_name

    eligible = ds.cell_params_df[
        (ds.cell_params_df["split"] == "test")
        & (ds.cell_params_df["true_eol_cycle"] > 400.0)
        & (ds.cell_params_df["true_eol_cycle"] <= 800.0)
    ]["cell_id"].tolist()
    if not eligible:
        eligible = sorted(ds.test_df["cell_id"].unique().tolist())

    chosen_cell = cell_id if (cell_id in eligible) else int(eligible[0])
    rul_res = forecast_rul(
        dataset=ds,
        soh_benchmark=soh_bench,
        cell_id=chosen_cell,
        cutoff_cycle=cutoff_cycle,
        model_name=chosen_model,
    )

    y_true = soh_bench.test_true_soh
    y_pred = soh_bench.test_predictions[chosen_model]
    parity_step = max(1, len(y_true) // 450)

    return {
        "best_model": soh_bench.best_model_name,
        "selected_model": chosen_model,
        "dataset_samples": int(len(ds.df)),
        "soh_metrics": [
            {
                "model": m.model_name,
                "mae": round(m.mae, 2),
                "rmse": round(m.rmse, 2),
                "r2": round(m.r2, 4),
            }
            for m in soh_bench.metrics
        ],
        "parity_points": [
            {"true_soh": round(float(t), 2), "pred_soh": round(float(p), 2)}
            for t, p in zip(y_true[::parity_step], y_pred[::parity_step])
        ],
        "eligible_cells": [int(c) for c in eligible],
        "selected_cell": chosen_cell,
        "cutoff_cycle": cutoff_cycle,
        "rul_forecast": {
            "true_eol": round(rul_res.true_eol_cycle, 1) if rul_res.true_eol_cycle else None,
            "forecast_eol": round(rul_res.forecast_eol_cycle, 1) if rul_res.forecast_eol_cycle else None,
            "abs_error": round(rul_res.abs_error_cycles, 1) if rul_res.abs_error_cycles is not None else None,
            "alpha_fit": round(rul_res.alpha_fit, 4),
            "beta_fit": round(rul_res.beta_fit, 4),
            "observed": [
                {"cycle": int(c), "soh": round(float(s), 2)}
                for c, s in zip(rul_res.cycles_obs, rul_res.soh_obs)
            ],
            "curves": [
                {
                    "cycle": round(float(c), 1),
                    "true_soh": round(float(st_val), 2),
                    "fit_soh": round(float(sf_val), 2),
                }
                for c, st_val, sf_val in zip(
                    rul_res.cycles_grid[::2], rul_res.soh_true_curve[::2], rul_res.soh_fit_curve[::2]
                )
            ],
        },
        "rul_benchmark": [
            {
                "cutoff": r.data_used_up_to_cycle,
                "n_cells": r.n_cells_evaluated,
                "mae": round(r.mean_abs_error_cycles, 1),
                "medae": round(r.median_abs_error_cycles, 1),
            }
            for r in rul_bench
        ],
    }


@app.post("/api/charging")
def run_charging(req: ChargingRequest) -> dict:
    comp = compare_charging_strategies(
        ambient_temps_c=(25.0, 35.0, 40.0),
        focus_ambient_c=req.ambient_temp_c,
        soh_pct=req.soh_pct,
        resistance_factor=req.resistance_factor,
        temp_limit_c=req.temp_limit_c,
    )

    def _pack_trace(sim_res) -> list[dict]:
        stride = max(1, len(sim_res.time_min) // 240)
        out = []
        for idx in range(0, len(sim_res.time_min), stride):
            out.append(
                {
                    "t_min": round(float(sim_res.time_min[idx]), 2),
                    "current_a": round(float(sim_res.current_a[idx]), 3),
                    "temp_c": round(float(sim_res.temp_c[idx]), 2),
                    "voltage_v": round(float(sim_res.voltage_v[idx]), 3),
                    "soc_pct": round(float(sim_res.soc_pct[idx]), 2),
                }
            )
        # Ensure final sample is included
        if len(sim_res.time_min) > 0:
            last = len(sim_res.time_min) - 1
            if (last % stride) != 0:
                out.append(
                    {
                        "t_min": round(float(sim_res.time_min[last]), 2),
                        "current_a": round(float(sim_res.current_a[last]), 3),
                        "temp_c": round(float(sim_res.temp_c[last]), 2),
                        "voltage_v": round(float(sim_res.voltage_v[last]), 3),
                        "soc_pct": round(float(sim_res.soc_pct[last]), 2),
                    }
                )
        return out

    return {
        "fixed": {
            "charging_time_min": round(comp.fixed.charging_time_min, 1),
            "peak_temp_c": round(comp.fixed.peak_temp_c, 1),
            "avg_current_a": round(comp.fixed.avg_current_a, 2),
            "trace": _pack_trace(comp.fixed),
        },
        "adaptive": {
            "charging_time_min": round(comp.adaptive.charging_time_min, 1),
            "peak_temp_c": round(comp.adaptive.peak_temp_c, 1),
            "avg_current_a": round(comp.adaptive.avg_current_a, 2),
            "trace": _pack_trace(comp.adaptive),
        },
        "table": [
            {
                "ambient_c": int(r.ambient_c),
                "strategy": r.strategy,
                "charging_time_min": round(r.charging_time_min, 1),
                "peak_temp_c": round(r.peak_temp_c, 1),
                "avg_current_a": round(r.avg_current_a, 2),
            }
            for r in comp.summary_rows
        ],
    }


@app.post("/api/benchmarks/soc")
def benchmark_soc(seed: int = 42) -> dict:
    bench = _cached_soc_benchmark(seed)
    return {
        "rows": [
            {
                "method": r.method,
                "rmse_full_pct": round(r.rmse_full_pct, 2),
                "rmse_after_10min_pct": round(r.rmse_after_10min_pct, 2),
            }
            for r in bench.rows
        ]
    }


@app.post("/api/benchmarks/faults")
def benchmark_faults(seed: int = 42, n_runs: int = 20) -> dict:
    fb = _cached_fault_benchmark(seed, min(35, max(10, n_runs)))
    return {
        "rows": [
            {
                "test_case": r.test_case,
                "twin_alarm_pct": round(r.twin_based_alarm_pct, 1),
                "fixed_alarm_pct": round(r.fixed_limit_alarm_pct, 1),
                "median_delay_s": round(r.median_twin_delay_s, 0) if r.median_twin_delay_s is not None else None,
            }
            for r in fb.rows
        ]
    }
