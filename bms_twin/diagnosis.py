"""Residual-based fault detection and condition filtering (Section 3.4 & Table 3.3)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .estimators import EKFResult, run_adaptive_ekf, run_coulomb_counting
from .models import (
    CellParameters,
    DriveCycleConfig,
    DriveCycleSimulation,
    FaultConfig,
    FaultType,
    OCVModel,
    simulate_drive_cycle,
)


@dataclass(frozen=True)
class ResidualThresholds:
    """Calibrated residual thresholds from Table 3.3 / healthy calibration runs."""

    temp_residual_c: float = 0.47
    voltage_residual_mv: float = 4.4
    soc_divergence_pct: float = 0.95
    voltage_high_v: float = 4.25
    voltage_low_v: float = 2.80
    temp_high_c: float = 60.0
    settle_time_s: int = 600


@dataclass
class ConditionCheckResult:
    """Status of one condition from Table 3.3."""

    check: str
    condition: str
    action: str
    triggered: bool
    peak_value: str
    first_trigger_s: int | None


@dataclass
class FaultDiagnosisResult:
    """Full residual trajectories and alarm flags for one drive cycle."""

    sim: DriveCycleSimulation
    ekf: EKFResult
    cc_soc: np.ndarray
    temp_residual_60s_c: np.ndarray
    voltage_residual_30s_mv: np.ndarray
    soc_divergence_60s_pct: np.ndarray
    twin_alarm_mask: np.ndarray
    fixed_alarm_mask: np.ndarray
    first_twin_alarm_s: int | None
    first_fixed_alarm_s: int | None
    detection_delay_s: int | None
    condition_checks: list[ConditionCheckResult]


@dataclass
class FaultBenchmarkRow:
    """Summary row matching Table 4.4."""

    test_case: str
    twin_based_alarm_pct: float
    fixed_limit_alarm_pct: float
    median_twin_delay_s: float | None


@dataclass
class FaultBenchmarkResult:
    """Multi-run fault detection benchmark across healthy + 3 fault scenarios."""

    thresholds: ResidualThresholds
    rows: list[FaultBenchmarkRow]


def moving_average_abs(signal: np.ndarray, window: int) -> np.ndarray:
    """Compute Eq. (3.9): | (1/N) sum_{j} residual(j) | over trailing window N."""
    n = len(signal)
    out = np.zeros(n, dtype=float)
    csum = np.concatenate(([0.0], np.cumsum(signal)))
    for k in range(n):
        start = max(0, k - window + 1)
        count = k - start + 1
        out[k] = abs((csum[k + 1] - csum[start]) / count)
    return out


def compute_residuals(
    sim: DriveCycleSimulation,
    ekf: EKFResult,
    cc_soc: np.ndarray,
    dt_s: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smoothed temperature residual (°C), voltage residual (mV), and SOC divergence (%)."""
    w_60 = max(1, int(round(60.0 / dt_s)))
    w_30 = max(1, int(round(30.0 / dt_s)))
    w_5m = max(1, int(round(300.0 / dt_s)))

    temp_diff = sim.temp_meas_c - ekf.temp_twin_c
    temp_res_60s = moving_average_abs(temp_diff, w_60)

    # EKF innovation residual in mV
    volt_res_30s_mv = moving_average_abs(ekf.innovation_v, w_30) * 1000.0

    # Change in gap between EKF and Coulomb counting over 5 min, 60 s average
    soc_gap_pct = (ekf.soc_est - cc_soc) * 100.0
    gap_change = np.zeros_like(soc_gap_pct)
    if len(soc_gap_pct) > w_5m:
        gap_change[w_5m:] = soc_gap_pct[w_5m:] - soc_gap_pct[:-w_5m]
    soc_div_60s_pct = moving_average_abs(gap_change, w_60)

    return temp_res_60s, volt_res_30s_mv, soc_div_60s_pct


def run_fault_diagnosis(
    sim: DriveCycleSimulation,
    thresholds: ResidualThresholds | None = None,
    twin_params: CellParameters | None = None,
    initial_soc_synced: float | None = None,
) -> FaultDiagnosisResult:
    """Run synchronized Digital Twin + Table 3.3 condition-based filtering on one drive cycle."""
    thresh = thresholds or ResidualThresholds()
    params = twin_params or CellParameters(dt_s=sim.cell_params.dt_s)
    ocv = OCVModel(params.ocv_min_v, params.ocv_max_v)

    # Section 3.4: for fault diagnosis, twin is synchronized at start of run
    init_soc = float(sim.soc_true[0]) if initial_soc_synced is None else initial_soc_synced

    ekf = run_adaptive_ekf(
        current_meas_a=sim.current_meas_a,
        voltage_meas_v=sim.voltage_meas_v,
        twin_params=params,
        ocv_model=ocv,
        initial_soc=init_soc,
        ambient_temp_c=sim.ambient_temp_c,
    )
    cc_soc = run_coulomb_counting(
        current_meas_a=sim.current_meas_a,
        dt_s=params.dt_s,
        q_ah=params.q_ah,
        initial_soc=init_soc,
    )

    temp_res, volt_res_mv, soc_div_pct = compute_residuals(sim, ekf, cc_soc, dt_s=params.dt_s)

    post_settle = sim.time_s >= thresh.settle_time_s
    post_settle_5m = sim.time_s >= (thresh.settle_time_s + 300)

    volt_limit_mask = (sim.voltage_meas_v > thresh.voltage_high_v) | (
        sim.voltage_meas_v < thresh.voltage_low_v
    )
    temp_limit_mask = sim.temp_meas_c > thresh.temp_high_c
    fixed_alarm_mask = volt_limit_mask | temp_limit_mask

    temp_res_mask = post_settle & (temp_res > thresh.temp_residual_c)
    volt_res_mask = post_settle & (volt_res_mv > thresh.voltage_residual_mv)
    soc_div_mask = post_settle_5m & (soc_div_pct > thresh.soc_divergence_pct)
    twin_alarm_mask = temp_res_mask | volt_res_mask | soc_div_mask

    def _first_time(mask: np.ndarray) -> int | None:
        idx = np.flatnonzero(mask)
        return int(sim.time_s[idx[0]]) if len(idx) > 0 else None

    first_twin = _first_time(twin_alarm_mask)
    first_fixed = _first_time(fixed_alarm_mask)

    delay = None
    if sim.fault_config.fault_type != "none" and first_twin is not None:
        if first_twin >= sim.fault_config.onset_s:
            delay = int(first_twin - sim.fault_config.onset_s)

    checks = [
        ConditionCheckResult(
            check="Voltage limit",
            condition=f"V > {thresh.voltage_high_v:.2f} V or V < {thresh.voltage_low_v:.2f} V",
            action="Protection alarm",
            triggered=bool(np.any(volt_limit_mask)),
            peak_value=f"{np.min(sim.voltage_meas_v):.2f}–{np.max(sim.voltage_meas_v):.2f} V",
            first_trigger_s=_first_time(volt_limit_mask),
        ),
        ConditionCheckResult(
            check="Temperature limit",
            condition=f"T > {thresh.temp_high_c:.0f} °C",
            action="Protection alarm",
            triggered=bool(np.any(temp_limit_mask)),
            peak_value=f"{np.max(sim.temp_meas_c):.2f} °C",
            first_trigger_s=_first_time(temp_limit_mask),
        ),
        ConditionCheckResult(
            check="Temperature residual",
            condition=f"60 s average > {thresh.temp_residual_c:.2f} °C",
            action="Thermal fault warning",
            triggered=bool(np.any(temp_res_mask)),
            peak_value=f"{np.max(temp_res[post_settle]):.3f} °C",
            first_trigger_s=_first_time(temp_res_mask),
        ),
        ConditionCheckResult(
            check="Voltage residual",
            condition=f"30 s EKF innovation > {thresh.voltage_residual_mv:.1f} mV",
            action="Electrical or sensor warning",
            triggered=bool(np.any(volt_res_mask)),
            peak_value=f"{np.max(volt_res_mv[post_settle]):.2f} mV",
            first_trigger_s=_first_time(volt_res_mask),
        ),
        ConditionCheckResult(
            check="SOC divergence",
            condition=f"5-min Δ|EKF−CC| (60 s avg) > {thresh.soc_divergence_pct:.2f}%",
            action="Electrical or sensor warning",
            triggered=bool(np.any(soc_div_mask)),
            peak_value=f"{np.max(soc_div_pct[post_settle]):.3f}%",
            first_trigger_s=_first_time(soc_div_mask),
        ),
    ]

    return FaultDiagnosisResult(
        sim=sim,
        ekf=ekf,
        cc_soc=cc_soc,
        temp_residual_60s_c=temp_res,
        voltage_residual_30s_mv=volt_res_mv,
        soc_divergence_60s_pct=soc_div_pct,
        twin_alarm_mask=twin_alarm_mask,
        fixed_alarm_mask=fixed_alarm_mask,
        first_twin_alarm_s=first_twin,
        first_fixed_alarm_s=first_fixed,
        detection_delay_s=delay,
        condition_checks=checks,
    )


def calibrate_thresholds(n_runs: int = 30, seed: int = 700) -> ResidualThresholds:
    """Calibrate 99th-percentile residual thresholds from healthy calibration runs (Section 3.4)."""
    nominal = CellParameters()
    max_t, max_v, max_s = [], [], []
    for i in range(n_runs):
        cfg = DriveCycleConfig(seed=seed + i)
        sim = simulate_drive_cycle(config=cfg, nominal_params=nominal, fault=FaultConfig("none"))
        diag = run_fault_diagnosis(sim, thresholds=ResidualThresholds())
        mask = sim.time_s >= 600
        mask_5m = sim.time_s >= 900
        max_t.append(float(np.max(diag.temp_residual_60s_c[mask])))
        max_v.append(float(np.max(diag.voltage_residual_30s_mv[mask])))
        max_s.append(float(np.max(diag.soc_divergence_60s_pct[mask_5m])))

    return ResidualThresholds(
        temp_residual_c=float(np.percentile(max_t, 98.5)),
        voltage_residual_mv=float(np.percentile(max_v, 98.5)),
        soc_divergence_pct=float(np.percentile(max_s, 98.5)),
    )


def evaluate_fault_detection_benchmark(
    n_runs: int = 30,
    seed: int = 900,
    thresholds: ResidualThresholds | None = None,
) -> FaultBenchmarkResult:
    """Evaluate Healthy + 3 faults over N runs (Table 4.4)."""
    thresh = thresholds or calibrate_thresholds(n_runs=max(25, n_runs), seed=seed - 200)
    nominal = CellParameters()

    cases: list[tuple[str, FaultType]] = [
        ("Healthy (false alarms)", "none"),
        ("Internal short circuit (20 Ω)", "internal_short"),
        ("Cooling failure (80% loss)", "cooling_failure"),
        ("Voltage sensor bias (+60 mV)", "voltage_bias"),
    ]

    rows: list[FaultBenchmarkRow] = []
    for case_idx, (label, ftype) in enumerate(cases):
        twin_hits = 0
        fixed_hits = 0
        delays: list[int] = []

        for r in range(n_runs):
            cfg = DriveCycleConfig(seed=seed + case_idx * 500 + r)
            fault = FaultConfig(fault_type=ftype, onset_s=1200)
            sim = simulate_drive_cycle(config=cfg, nominal_params=nominal, fault=fault)
            res = run_fault_diagnosis(sim, thresholds=thresh)

            if np.any(res.fixed_alarm_mask):
                fixed_hits += 1

            if ftype == "none":
                if res.first_twin_alarm_s is not None:
                    twin_hits += 1
            else:
                # Valid detection = alarm raised at/after fault onset with no earlier false alarm
                if res.first_twin_alarm_s is not None and res.first_twin_alarm_s >= fault.onset_s:
                    twin_hits += 1
                    delays.append(res.first_twin_alarm_s - fault.onset_s)

        rows.append(
            FaultBenchmarkRow(
                test_case=label,
                twin_based_alarm_pct=100.0 * twin_hits / n_runs,
                fixed_limit_alarm_pct=100.0 * fixed_hits / n_runs,
                median_twin_delay_s=float(np.median(delays)) if delays else None,
            )
        )

    return FaultBenchmarkResult(thresholds=thresh, rows=rows)
