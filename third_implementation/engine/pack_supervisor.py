"""Real-vehicle longitudinal dynamics + 12-cell series pack supervisor with cell balancing."""

from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .cell_2rc import Cell2RCParams, OCVCurve, arrhenius_scale, run_adaptive_ekf_2rc

DATA_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "ev_cycles_and_vehicles.json"

BalanceMode = Literal["off", "passive", "active"]
PackFaultType = Literal[
    "none",
    "internal_short",
    "cooling_failure",
    "voltage_bias",
    "current_drift",
    "weak_cell_imbalance",
]


def load_ev_catalog() -> dict:
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


@dataclass
class PackSimulationResult:
    summary: dict
    series: list[dict]


def _vehicle_cell_params(veh: dict) -> Cell2RCParams:
    q = float(veh["cell_capacity_ah"])
    # Scale typical internal resistance inversely with cell Ah capacity (18650/2170 vs 60 Ah pouch)
    r0 = float(np.clip(0.115 / max(1.5, q**0.72), 0.0014, 0.055))
    r1 = r0 * 0.42
    r2 = r0 * 0.58
    c1 = 1500.0 * (q / 4.8)
    c2 = 16000.0 * (q / 4.8)
    c_th = 46.0 * (q / 2.5) ** 0.85
    ha = 0.11 * (q / 2.5) ** 0.70
    return Cell2RCParams(
        q_ah=q,
        r0_ref_ohm=r0,
        r1_ref_ohm=r1,
        c1_f=c1,
        r2_ref_ohm=r2,
        c2_f=c2,
        c_th_j_per_k=c_th,
        ha_w_per_k=ha,
        v_min=float(veh["v_min_cell"]),
        v_max=float(veh["v_max_cell"]),
        chemistry=str(veh["chemistry"]),
    )


def simulate_ev_pack_drive(
    vehicle_key: str = "Tesla_2022_Model3_LongRangeAWD",
    cycle_key: str = "US06",
    ambient_temp_c: float = 25.0,
    road_grade_pct: float = 0.0,
    initial_soc_pct: float = 82.0,
    estimator_start_soc_pct: float = 68.0,
    balance_mode: BalanceMode = "active",
    fault_type: PackFaultType = "none",
    fault_onset_s: int = 250,
    seed: int = 42,
) -> PackSimulationResult:
    """Simulate a real OEM EV on an official EPA drive schedule with 12-cell pack twin & balancing."""
    catalog = load_ev_catalog()
    veh = catalog["vehicles"][vehicle_key]
    samples = catalog["drive_cycles"][cycle_key]["samples"]

    rng = np.random.default_rng(seed)
    nom = _vehicle_cell_params(veh)
    ocv_curve = OCVCurve(chemistry=nom.chemistry, v_min=nom.v_min, v_max=nom.v_max)

    n = len(samples)
    time_s = np.array([float(s["t_s"]) for s in samples], dtype=float)
    speed_mps = np.array([float(s["speed_mps"]) for s in samples], dtype=float)
    speed_mph = np.array([float(s["speed_mph"]) for s in samples], dtype=float)

    # Vehicle longitudinal physics constants
    mass_eff = float(veh["mass_kg"]) * 1.04
    mass_g = float(veh["mass_kg"]) * 9.80665
    rho_air = 1.225
    cda = float(veh["c_d"]) * float(veh["frontal_area_m2"])
    c_rr = float(veh["roll_coeff"])
    theta = math.atan(road_grade_pct / 100.0)
    eta_prop = float(veh["drivetrain_eff"]) * float(veh["motor_eff"]) * float(veh["inverter_eff"])
    regen_eff = float(veh["regen_frac"]) * float(veh["drivetrain_eff"]) * float(veh["inverter_eff"])
    aux_w = float(veh["aux_power_w"])

    n_series = int(veh["n_series"])
    n_parallel = int(veh["n_parallel"])

    # Representative 12-cell series monitoring string (Cell #6 is index 6 -> Cell 7)
    n_cells = 12
    q_cells = nom.q_ah * rng.uniform(0.985, 1.015, size=n_cells)
    r0_cells = nom.r0_ref_ohm * rng.uniform(0.92, 1.08, size=n_cells)
    r1_cells = nom.r1_ref_ohm * rng.uniform(0.92, 1.08, size=n_cells)
    r2_cells = nom.r2_ref_ohm * rng.uniform(0.92, 1.08, size=n_cells)
    ha_cells = nom.ha_w_per_k * rng.uniform(0.92, 1.08, size=n_cells)

    # Realistic initial cell-to-cell SOC imbalance (~2.5% spread before balancing)
    soc_cells = np.clip(
        (initial_soc_pct / 100.0) + rng.uniform(-0.014, 0.014, size=n_cells),
        0.05,
        0.98,
    )
    if fault_type == "weak_cell_imbalance":
        q_cells[6] = nom.q_ah * 0.84
        r0_cells[6] = nom.r0_ref_ohm * 1.75
        soc_cells[6] = max(0.05, (initial_soc_pct / 100.0) - 0.055)

    v1_cells = np.zeros(n_cells, dtype=float)
    v2_cells = np.zeros(n_cells, dtype=float)
    vh_cells = np.zeros(n_cells, dtype=float)
    temp_cells = np.full(n_cells, float(ambient_temp_c), dtype=float)

    # Storage for monitored weakest/reference cell (Cell #7 index 6) and pack totals
    v_meas_ref = np.zeros(n, dtype=float)
    i_meas_ref = np.zeros(n, dtype=float)
    t_meas_ref = np.zeros(n, dtype=float)
    soc_true_min = np.zeros(n, dtype=float)
    soc_true_avg = np.zeros(n, dtype=float)
    pack_power_kw = np.zeros(n, dtype=float)
    pack_voltage_v = np.zeros(n, dtype=float)
    v_spread_mv = np.zeros(n, dtype=float)
    soc_spread_pct = np.zeros(n, dtype=float)
    temp_max_c = np.zeros(n, dtype=float)
    balance_power_w = np.zeros(n, dtype=float)
    cell_snap_rows: list[list[dict]] = []

    for k in range(n):
        dt = float(time_s[k] - time_s[k - 1]) if k > 0 else 1.0
        dt = max(0.1, dt)
        v_veh = float(speed_mps[k])
        accel = (float(speed_mps[k] - speed_mps[k - 1]) / dt) if k > 0 else 0.0

        f_aero = 0.5 * rho_air * cda * (v_veh * v_veh)
        f_roll = c_rr * mass_g * math.cos(theta) if v_veh > 0.05 else 0.0
        f_grade = mass_g * math.sin(theta)
        f_total = mass_eff * accel + f_aero + f_roll + f_grade
        p_wheel = f_total * v_veh

        if p_wheel >= 0.0:
            p_pack_w = (p_wheel / eta_prop) + aux_w
        else:
            p_pack_w = (p_wheel * regen_eff) + aux_w
        pack_power_kw[k] = p_pack_w / 1000.0

        # Estimate current pack voltage from cell states
        v_cells_prev = np.array(
            [
                ocv_curve.ocv(float(soc_cells[c])) + vh_cells[c] - v1_cells[c] - v2_cells[c]
                for c in range(n_cells)
            ],
            dtype=float,
        )
        v_pack_est = max(n_series * nom.v_min, float(np.mean(v_cells_prev)) * n_series)
        i_pack = p_pack_w / v_pack_est
        i_cell_load = i_pack / n_parallel

        # Cell balancing currents
        i_bal = np.zeros(n_cells, dtype=float)
        if balance_mode == "passive":
            v_min_now = float(np.min(v_cells_prev))
            for c in range(n_cells):
                if v_cells_prev[c] > v_min_now + 0.012:
                    i_bal[c] = 0.12  # 120 mA passive bleed resistor
        elif balance_mode == "active":
            soc_mean = float(np.mean(soc_cells))
            # Transfer up to 2.5 A from high-SOC cells to low-SOC cells (zero net sum)
            raw_bal = np.clip((soc_cells - soc_mean) * 80.0, -2.5, 2.5)
            i_bal = raw_bal - float(np.mean(raw_bal))

        balance_power_w[k] = float(np.sum(np.abs(i_bal) * v_cells_prev) * (n_series / n_cells))

        fault_on = fault_type != "none" and time_s[k] >= fault_onset_s
        v_cells_now = np.zeros(n_cells, dtype=float)

        for c in range(n_cells):
            i_c = i_cell_load + i_bal[c]
            extra_heat = 0.0
            i_short = 0.0
            ha_eff = ha_cells[c] * (0.20 if (fault_on and fault_type == "cooling_failure") else 1.0)

            if fault_on and fault_type == "internal_short" and c == 6:
                v_approx = float(v_cells_prev[c]) - r0_cells[c] * i_c
                r_short = max(2.5, 18.0 * (nom.q_ah / 2.5))
                i_short = max(0.0, v_approx) / r_short
                extra_heat = (max(0.0, v_approx) ** 2) / r_short

            s_r0 = arrhenius_scale(float(temp_cells[c]), nom.ea_r0_j_mol)
            s_r1 = arrhenius_scale(float(temp_cells[c]), nom.ea_r1_j_mol)
            s_r2 = arrhenius_scale(float(temp_cells[c]), nom.ea_r2_j_mol)

            r0_e = r0_cells[c] * s_r0
            r1_e = r1_cells[c] * s_r1
            r2_e = r2_cells[c] * s_r2

            a1 = math.exp(-dt / max(0.2, r1_e * nom.c1_f))
            a2 = math.exp(-dt / max(0.5, r2_e * nom.c2_f))

            if abs(i_c) > 0.02:
                eh = math.exp(-nom.hyst_gamma * abs(i_c) * dt)
                vh_cells[c] = eh * vh_cells[c] - (1.0 - eh) * nom.hyst_max_v * (1.0 if i_c > 0 else -1.0)

            soc_cells[c] = float(np.clip(soc_cells[c] - ((i_c + i_short) * dt) / (3600.0 * q_cells[c]), 0.0, 1.0))
            v1_cells[c] = a1 * v1_cells[c] + r1_e * (1.0 - a1) * i_c
            v2_cells[c] = a2 * v2_cells[c] + r2_e * (1.0 - a2) * i_c
            v_cells_now[c] = ocv_curve.ocv(float(soc_cells[c])) + vh_cells[c] - v1_cells[c] - v2_cells[c] - r0_e * i_c

            q_gen = (i_c * i_c) * r0_e + (v1_cells[c] ** 2) / max(1e-4, r1_e) + (v2_cells[c] ** 2) / max(1e-4, r2_e) + extra_heat
            temp_cells[c] = temp_cells[c] + ((q_gen - ha_eff * (temp_cells[c] - ambient_temp_c)) / nom.c_th_j_per_k) * dt

        # Measured signals on monitored cell #7 (index 6) with realistic automotive BMS sensor noise
        v_bias = 0.065 if (fault_on and fault_type == "voltage_bias") else 0.0
        i_drift = 0.25 if (fault_on and fault_type == "current_drift") else 0.0

        v_meas_ref[k] = float(v_cells_now[6]) + v_bias + float(rng.normal(0.0, 0.0025))
        i_meas_ref[k] = i_cell_load + i_drift + float(rng.normal(0.0, 0.015))
        t_meas_ref[k] = float(temp_cells[6]) + float(rng.normal(0.0, 0.15))

        soc_true_min[k] = float(np.min(soc_cells))
        soc_true_avg[k] = float(np.mean(soc_cells))
        pack_voltage_v[k] = float(np.mean(v_cells_now)) * n_series
        v_spread_mv[k] = float((np.max(v_cells_now) - np.min(v_cells_now)) * 1000.0)
        soc_spread_pct[k] = float((np.max(soc_cells) - np.min(soc_cells)) * 100.0)
        temp_max_c[k] = float(np.max(temp_cells))

        cell_snap_rows.append(
            [
                {
                    "cell": c + 1,
                    "v": round(float(v_cells_now[c]), 3),
                    "soc": round(float(soc_cells[c] * 100.0), 1),
                    "t": round(float(temp_cells[c]), 1),
                    "bal_a": round(float(i_bal[c]), 2),
                }
                for c in range(n_cells)
            ]
        )

    # Run 4-state 2-RC Adaptive EKF on Cell #7 measurements
    ekf = run_adaptive_ekf_2rc(
        time_s=time_s,
        current_meas_a=i_meas_ref,
        voltage_meas_v=v_meas_ref,
        temp_meas_c=t_meas_ref,
        params=nom,
        ocv_curve=ocv_curve,
        initial_soc=estimator_start_soc_pct / 100.0,
        ambient_temp_c=ambient_temp_c,
        meas_noise_std_v=0.008,
    )

    # Open-loop Coulomb Counting for comparison
    cc_soc = np.zeros(n, dtype=float)
    s_cc = estimator_start_soc_pct / 100.0
    for k in range(n):
        dt = float(time_s[k] - time_s[k - 1]) if k > 0 else 1.0
        s_cc = max(0.0, min(1.0, s_cc - (i_meas_ref[k] * dt) / (3600.0 * nom.q_ah)))
        cc_soc[k] = s_cc

    settle_idx = min(n - 5, int(np.searchsorted(time_s, 180.0)))
    rmse_ekf = float(np.sqrt(np.mean(((ekf.soc_est[settle_idx:] - soc_true_min[settle_idx:]) * 100.0) ** 2)))
    rmse_cc = float(np.sqrt(np.mean(((cc_soc[settle_idx:] - soc_true_min[settle_idx:]) * 100.0) ** 2)))

    # Residual signals for multi-class fault classifier:
    # Measure recent 120s divergence rate (EKF vs CC) so initial SOC recovery doesn't mimic current drift
    temp_res = np.abs(t_meas_ref - ekf.temp_twin_c)
    volt_innov_mv = np.abs(ekf.innovation_v) * 1000.0
    gap_pct = (ekf.soc_est - cc_soc) * 100.0
    w_div = min(n - 1, 120)
    soc_div = np.zeros(n, dtype=float)
    settle_gate = min(n - 1, 180)
    for k in range(settle_gate, n):
        ref_k = max(settle_gate - 1, k - w_div)
        soc_div[k] = abs(gap_pct[k] - gap_pct[ref_k])

    stride = max(1, n // 300)
    series_out = []
    for k in range(0, n, stride):
        series_out.append(
            {
                "t_s": round(float(time_s[k]), 1),
                "speed_mph": round(float(speed_mph[k]), 1),
                "speed_kmh": round(float(speed_mph[k] * 1.60934), 1),
                "pack_kw": round(float(pack_power_kw[k]), 1),
                "pack_v": round(float(pack_voltage_v[k]), 1),
                "i_cell": round(float(i_meas_ref[k]), 2),
                "v_cell": round(float(v_meas_ref[k]), 4),
                "t_cell": round(float(t_meas_ref[k]), 2),
                "t_twin": round(float(ekf.temp_twin_c[k]), 2),
                "t_max": round(float(temp_max_c[k]), 2),
                "soc_true_min": round(float(soc_true_min[k] * 100.0), 2),
                "soc_true_avg": round(float(soc_true_avg[k] * 100.0), 2),
                "soc_ekf": round(float(ekf.soc_est[k] * 100.0), 2),
                "soc_cc": round(float(cc_soc[k] * 100.0), 2),
                "r0_ref_mohm": round(float(ekf.r0_ref_est_ohm[k] * 1000.0), 2),
                "r0_eff_mohm": round(float(ekf.r0_eff_est_ohm[k] * 1000.0), 2),
                "v_spread_mv": round(float(v_spread_mv[k]), 1),
                "soc_spread_pct": round(float(soc_spread_pct[k]), 2),
                "temp_res_c": round(float(temp_res[k]), 3),
                "volt_innov_mv": round(float(volt_innov_mv[k]), 2),
                "soc_div_pct": round(float(soc_div[k]), 2),
                "cells": cell_snap_rows[k],
            }
        )

    dist_miles = float(np.trapezoid(speed_mph, time_s) / 3600.0)
    energy_kwh = float(np.trapezoid(pack_power_kw, time_s) / 3600.0)

    return PackSimulationResult(
        summary={
            "vehicle_label": veh["label"],
            "chemistry": veh["chemistry"],
            "pack_config": f"{n_series}S{n_parallel}P ({veh['pack_kwh']} kWh)",
            "cycle_name": catalog["drive_cycles"][cycle_key]["name"],
            "distance_km": round(dist_miles * 1.60934, 2),
            "energy_kwh": round(energy_kwh, 3),
            "wh_per_km": round((energy_kwh * 1000.0) / max(0.1, dist_miles * 1.60934), 1),
            "rmse_ekf_pct": round(rmse_ekf, 2),
            "rmse_cc_pct": round(rmse_cc, 2),
            "final_v_spread_mv": round(float(v_spread_mv[-1]), 1),
            "final_soc_spread_pct": round(float(soc_spread_pct[-1]), 2),
            "peak_temp_c": round(float(np.max(temp_max_c)), 1),
            "true_r0_ref_mohm": round(float(r0_cells[6] * 1000.0), 2),
            "adapted_r0_ref_mohm": round(float(ekf.r0_ref_est_ohm[-1] * 1000.0), 2),
            "fault_type": fault_type,
            "fault_onset_s": fault_onset_s,
            "balance_mode": balance_mode,
        },
        series=series_out,
    )
