"""Health- and temperature-aware adaptive charging controller (Sections 3.2 & 4.1.5)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .models import CellParameters, OCVModel


@dataclass
class ChargingSimulationResult:
    """Time-series output of one charging simulation from start_soc to target_soc."""

    strategy: str
    ambient_temp_c: float
    soh_pct: float
    time_min: np.ndarray
    current_a: np.ndarray
    voltage_v: np.ndarray
    temp_c: np.ndarray
    soc_pct: np.ndarray
    charging_time_min: float
    peak_temp_c: float
    avg_current_a: float


@dataclass
class ChargingComparisonRow:
    """Summary row matching Table 4.5."""

    ambient_c: float
    strategy: str
    charging_time_min: float
    peak_temp_c: float
    avg_current_a: float


@dataclass
class ChargingComparisonResult:
    """Comparison between Fixed CC-CV and Adaptive (twin) charging."""

    fixed: ChargingSimulationResult
    adaptive: ChargingSimulationResult
    summary_rows: list[ChargingComparisonRow]


def _aged_cell_params(
    nominal: CellParameters,
    soh_pct: float,
    resistance_factor: float,
) -> CellParameters:
    return CellParameters(
        q_ah=nominal.q_ah * (soh_pct / 100.0),
        r0_ohm=nominal.r0_ohm * resistance_factor,
        r1_ohm=nominal.r1_ohm * resistance_factor,
        c1_f=nominal.c1_f,
        c_th_j_per_k=nominal.c_th_j_per_k,
        ha_w_per_k=nominal.ha_w_per_k,
        ocv_min_v=nominal.ocv_min_v,
        ocv_max_v=nominal.ocv_max_v,
        dt_s=nominal.dt_s,
    )


def _predict_temp_horizon(
    temp_now_c: float,
    v1_now_v: float,
    i_chg_a: float,
    params: CellParameters,
    ambient_temp_c: float,
    horizon_s: int = 120,
) -> float:
    """Predict peak temperature over the next horizon_s seconds under constant current i_chg_a."""
    dt = params.dt_s
    n_steps = max(1, int(horizon_s / dt))
    r0 = params.r0_ohm
    r1 = params.r1_ohm
    ha = params.ha_w_per_k
    c_th = params.c_th_j_per_k
    a_rc = math.exp(-dt / (r1 * params.c1_f))
    i_cell = -abs(i_chg_a)  # discharge > 0 convention
    i2_r0 = i_cell * i_cell * r0
    r1_one_minus_a = r1 * (1.0 - a_rc) * i_cell
    v1 = v1_now_v
    temp = temp_now_c
    max_t = temp

    for _ in range(n_steps):
        v1 = a_rc * v1 + r1_one_minus_a
        heat_gen = i2_r0 + (v1 * v1) / r1
        temp = temp + ((heat_gen - ha * (temp - ambient_temp_c)) / c_th) * dt
        if temp > max_t:
            max_t = temp
    return max_t


def _select_adaptive_current(
    soc: float,
    v1_v: float,
    temp_c: float,
    i_max_a: float,
    params: CellParameters,
    ocv_model: OCVModel,
    ambient_temp_c: float,
    temp_limit_c: float,
    volt_limit_v: float,
    horizon_s: int,
) -> float:
    """Select the largest current <= i_max_a keeping T(t + horizon_s) <= temp_limit_c and V <= volt_limit_v."""
    # Voltage ceiling constraint: OCV(soc) - v1 + i_chg * R0 <= volt_limit_v (since i_cell = -i_chg)
    v_ocv = ocv_model.ocv_scalar(soc)
    # Note: v1 during charge is negative, so -v1 is positive polarization overpotential
    i_volt_cap = max(0.0, (volt_limit_v - v_ocv + v1_v) / params.r0_ohm)
    hi = min(i_max_a, i_volt_cap)

    if hi <= 0.05:
        return max(0.0, hi)

    if _predict_temp_horizon(temp_c, v1_v, hi, params, ambient_temp_c, horizon_s) <= temp_limit_c:
        return hi

    if _predict_temp_horizon(temp_c, v1_v, 0.0, params, ambient_temp_c, horizon_s) > temp_limit_c:
        return 0.0

    lo = 0.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        t_pred = _predict_temp_horizon(temp_c, v1_v, mid, params, ambient_temp_c, horizon_s)
        if t_pred <= temp_limit_c:
            lo = mid
        else:
            hi = mid
    return lo


def _simulate_charge(
    strategy: str,
    ambient_temp_c: float,
    soh_pct: float = 85.0,
    resistance_factor: float = 1.4,
    start_soc: float = 0.10,
    target_soc: float = 0.80,
    base_cc_current_a: float = 3.75,
    volt_limit_v: float = 4.20,
    temp_limit_c: float = 42.0,
    horizon_s: int = 120,
    max_duration_s: int = 7200,
) -> ChargingSimulationResult:
    nominal = CellParameters()
    params = _aged_cell_params(nominal, soh_pct=soh_pct, resistance_factor=resistance_factor)
    ocv_model = OCVModel(params.ocv_min_v, params.ocv_max_v)

    dt = params.dt_s
    a_rc = float(np.exp(-dt / (params.r1_ohm * params.c1_f)))

    soc = float(start_soc)
    v1 = 0.0
    temp = float(ambient_temp_c)

    t_list: list[float] = []
    i_list: list[float] = []
    v_list: list[float] = []
    temp_list: list[float] = []
    soc_list: list[float] = []

    is_adaptive = strategy.lower().startswith("adaptive")
    i_soh_cap = base_cc_current_a * (soh_pct / 100.0) if is_adaptive else base_cc_current_a

    step = 0
    while soc < target_soc and step < max_duration_s:
        if is_adaptive:
            i_chg = _select_adaptive_current(
                soc=soc,
                v1_v=v1,
                temp_c=temp,
                i_max_a=i_soh_cap,
                params=params,
                ocv_model=ocv_model,
                ambient_temp_c=ambient_temp_c,
                temp_limit_c=temp_limit_c,
                volt_limit_v=volt_limit_v,
                horizon_s=horizon_s,
            )
        else:
            v_ocv = ocv_model.ocv_scalar(soc)
            i_volt_cap = max(0.0, (volt_limit_v - v_ocv + v1) / params.r0_ohm)
            i_chg = min(i_soh_cap, i_volt_cap)

        i_cell = -i_chg
        soc = max(0.0, min(1.0, soc - (i_cell * dt) / (3600.0 * params.q_ah)))
        v1 = a_rc * v1 + params.r1_ohm * (1.0 - a_rc) * i_cell
        v_term = ocv_model.ocv_scalar(soc) - v1 - params.r0_ohm * i_cell

        heat_gen = (i_cell**2) * params.r0_ohm + (v1**2) / params.r1_ohm
        temp = temp + ((heat_gen - params.ha_w_per_k * (temp - ambient_temp_c)) / params.c_th_j_per_k) * dt

        t_list.append(step * dt / 60.0)
        i_list.append(i_chg)
        v_list.append(v_term)
        temp_list.append(temp)
        soc_list.append(soc * 100.0)
        step += 1

        if i_chg < 0.02 and temp >= temp_limit_c:
            break

    t_arr = np.asarray(t_list, dtype=float)
    i_arr = np.asarray(i_list, dtype=float)
    v_arr = np.asarray(v_list, dtype=float)
    temp_arr = np.asarray(temp_list, dtype=float)
    soc_arr = np.asarray(soc_list, dtype=float)

    return ChargingSimulationResult(
        strategy=strategy,
        ambient_temp_c=ambient_temp_c,
        soh_pct=soh_pct,
        time_min=t_arr,
        current_a=i_arr,
        voltage_v=v_arr,
        temp_c=temp_arr,
        soc_pct=soc_arr,
        charging_time_min=float(len(t_arr) * dt / 60.0),
        peak_temp_c=float(np.max(temp_arr)) if len(temp_arr) else ambient_temp_c,
        avg_current_a=float(np.mean(i_arr)) if len(i_arr) else 0.0,
    )


def simulate_fixed_cc_cv(
    ambient_temp_c: float = 35.0,
    soh_pct: float = 85.0,
    resistance_factor: float = 1.4,
    start_soc: float = 0.10,
    target_soc: float = 0.80,
) -> ChargingSimulationResult:
    """Simulate Fixed CC-CV charging (3.75 A CC up to 4.20 V CV)."""
    return _simulate_charge(
        strategy="Fixed CC-CV",
        ambient_temp_c=ambient_temp_c,
        soh_pct=soh_pct,
        resistance_factor=resistance_factor,
        start_soc=start_soc,
        target_soc=target_soc,
    )


def simulate_adaptive_charging(
    ambient_temp_c: float = 35.0,
    soh_pct: float = 85.0,
    resistance_factor: float = 1.4,
    start_soc: float = 0.10,
    target_soc: float = 0.80,
    temp_limit_c: float = 42.0,
    horizon_s: int = 120,
) -> ChargingSimulationResult:
    """Simulate Adaptive (twin) charging with SOH derating and 120 s thermal prediction."""
    return _simulate_charge(
        strategy="Adaptive (twin)",
        ambient_temp_c=ambient_temp_c,
        soh_pct=soh_pct,
        resistance_factor=resistance_factor,
        start_soc=start_soc,
        target_soc=target_soc,
        temp_limit_c=temp_limit_c,
        horizon_s=horizon_s,
    )


def compare_charging_strategies(
    ambient_temps_c: tuple[float, ...] = (25.0, 35.0, 40.0),
    focus_ambient_c: float = 35.0,
    soh_pct: float = 85.0,
    resistance_factor: float = 1.4,
    temp_limit_c: float = 42.0,
) -> ChargingComparisonResult:
    """Run Fixed CC-CV vs Adaptive charging across ambient temperatures (Table 4.5 & Fig. 4.5)."""
    rows: list[ChargingComparisonRow] = []
    focus_fixed = None
    focus_adaptive = None

    for amb in ambient_temps_c:
        fixed = simulate_fixed_cc_cv(
            ambient_temp_c=amb, soh_pct=soh_pct, resistance_factor=resistance_factor
        )
        adaptive = simulate_adaptive_charging(
            ambient_temp_c=amb,
            soh_pct=soh_pct,
            resistance_factor=resistance_factor,
            temp_limit_c=temp_limit_c,
        )
        rows.append(
            ChargingComparisonRow(
                ambient_c=amb,
                strategy="Fixed CC-CV",
                charging_time_min=fixed.charging_time_min,
                peak_temp_c=fixed.peak_temp_c,
                avg_current_a=fixed.avg_current_a,
            )
        )
        rows.append(
            ChargingComparisonRow(
                ambient_c=amb,
                strategy="Adaptive (twin)",
                charging_time_min=adaptive.charging_time_min,
                peak_temp_c=adaptive.peak_temp_c,
                avg_current_a=adaptive.avg_current_a,
            )
        )
        if abs(amb - focus_ambient_c) < 1e-6:
            focus_fixed = fixed
            focus_adaptive = adaptive

    if focus_fixed is None:
        focus_fixed = simulate_fixed_cc_cv(
            ambient_temp_c=focus_ambient_c, soh_pct=soh_pct, resistance_factor=resistance_factor
        )
    if focus_adaptive is None:
        focus_adaptive = simulate_adaptive_charging(
            ambient_temp_c=focus_ambient_c,
            soh_pct=soh_pct,
            resistance_factor=resistance_factor,
            temp_limit_c=temp_limit_c,
        )

    return ChargingComparisonResult(
        fixed=focus_fixed,
        adaptive=focus_adaptive,
        summary_rows=rows,
    )
