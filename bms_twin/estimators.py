"""SOC estimation and digital twin state/parameter adaptation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import (
    CellParameters,
    DriveCycleConfig,
    DriveCycleSimulation,
    OCVModel,
    simulate_drive_cycle,
)


@dataclass
class EKFResult:
    """Output trajectory of a Digital Twin estimator."""

    soc_est: np.ndarray
    v1_est_v: np.ndarray
    r0_est_ohm: np.ndarray
    v_pred_v: np.ndarray
    innovation_v: np.ndarray
    temp_twin_c: np.ndarray


@dataclass
class BenchmarkRow:
    """Aggregated RMSE metrics across multiple drive cycles."""

    method: str
    rmse_full_pct: float
    rmse_after_10min_pct: float


@dataclass
class DriveCycleBenchmarkResult:
    """Summary of Table 4.1 across N simulated drive cycles."""

    rows: list[BenchmarkRow]
    sample_sim: DriveCycleSimulation
    sample_cc_wrong: np.ndarray
    sample_cc_correct: np.ndarray
    sample_ekf: EKFResult
    sample_adaptive_ekf: EKFResult


def run_coulomb_counting(
    current_meas_a: np.ndarray,
    dt_s: float = 1.0,
    q_ah: float = 2.5,
    initial_soc: float = 0.75,
) -> np.ndarray:
    """Integrate measured current over time (Eq. 3.1)."""
    n = len(current_meas_a)
    soc = np.zeros(n, dtype=float)
    s = float(np.clip(initial_soc, 0.0, 1.0))
    for k in range(n):
        s = float(np.clip(s - (float(current_meas_a[k]) * dt_s) / (3600.0 * q_ah), 0.0, 1.0))
        soc[k] = s
    return soc


def _run_ekf_core(
    current_meas_a: np.ndarray,
    voltage_meas_v: np.ndarray,
    twin_params: CellParameters,
    ocv_model: OCVModel,
    initial_soc: float,
    ambient_temp_c: float,
    adaptive: bool,
    measurement_noise_var: float = 0.008**2,
) -> EKFResult:
    """Shared EKF loop for 2-state [SOC, V1] and 3-state [SOC, V1, R0] digital twins."""
    n = len(current_meas_a)
    dt = twin_params.dt_s
    a_rc = float(np.exp(-dt / (twin_params.r1_ohm * twin_params.c1_f)))

    if adaptive:
        x = np.array([float(initial_soc), 0.0, twin_params.r0_ohm], dtype=float)
        p = np.diag([0.15**2, 0.01**2, 0.015**2])
        q_proc = np.diag([1.2e-7, 1.0e-7, 1.5e-8])
    else:
        x = np.array([float(initial_soc), 0.0], dtype=float)
        p = np.diag([0.15**2, 0.01**2])
        q_proc = np.diag([1.2e-7, 1.0e-7])

    soc_est = np.zeros(n, dtype=float)
    v1_est = np.zeros(n, dtype=float)
    r0_est = np.zeros(n, dtype=float)
    v_pred = np.zeros(n, dtype=float)
    innovation = np.zeros(n, dtype=float)
    temp_twin = np.zeros(n, dtype=float)

    t_twin = float(ambient_temp_c)

    for k in range(n):
        i_k = float(current_meas_a[k])
        v_meas = float(voltage_meas_v[k])

        # Time update (prediction)
        x_pred = x.copy()
        x_pred[0] = float(np.clip(x[0] - (i_k * dt) / (3600.0 * twin_params.q_ah), 0.0, 1.0))
        x_pred[1] = a_rc * x[1] + twin_params.r1_ohm * (1.0 - a_rc) * i_k

        if adaptive:
            f_mat = np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, a_rc, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            )
            r0_pred = float(x_pred[2])
        else:
            f_mat = np.array(
                [
                    [1.0, 0.0],
                    [0.0, a_rc],
                ],
                dtype=float,
            )
            r0_pred = twin_params.r0_ohm

        p_pred = f_mat @ p @ f_mat.T + q_proc

        # Measurement prediction (Eq. 3.3)
        v_hat = ocv_model.ocv_scalar(float(x_pred[0])) - float(x_pred[1]) - r0_pred * i_k
        docv = ocv_model.docv_dsoc_scalar(float(x_pred[0]))

        if adaptive:
            h_mat = np.array([[docv, -1.0, -i_k]], dtype=float)
        else:
            h_mat = np.array([[docv, -1.0]], dtype=float)

        # Kalman gain and state correction (Eqs. 3.5 - 3.6)
        s_inn = float((h_mat @ p_pred @ h_mat.T)[0, 0] + measurement_noise_var)
        k_gain = (p_pred @ h_mat.T) / s_inn
        innov = v_meas - v_hat
        x = x_pred + (k_gain[:, 0] * innov)

        x[0] = float(np.clip(x[0], 0.0, 1.0))
        if adaptive:
            x[2] = float(np.clip(x[2], 0.015, 0.180))

        eye = np.eye(len(x), dtype=float)
        p = (eye - k_gain @ h_mat) @ p_pred

        r0_curr = float(x[2]) if adaptive else twin_params.r0_ohm

        # Coupled lumped thermal twin prediction (Eq. 3.4)
        heat_gen = (i_k**2) * r0_curr + (float(x[1]) ** 2) / twin_params.r1_ohm
        heat_loss = twin_params.ha_w_per_k * (t_twin - ambient_temp_c)
        t_twin = t_twin + ((heat_gen - heat_loss) / twin_params.c_th_j_per_k) * dt

        soc_est[k] = float(x[0])
        v1_est[k] = float(x[1])
        r0_est[k] = r0_curr
        v_pred[k] = v_hat
        innovation[k] = innov
        temp_twin[k] = t_twin

    return EKFResult(
        soc_est=soc_est,
        v1_est_v=v1_est,
        r0_est_ohm=r0_est,
        v_pred_v=v_pred,
        innovation_v=innovation,
        temp_twin_c=temp_twin,
    )


def run_standard_ekf(
    current_meas_a: np.ndarray,
    voltage_meas_v: np.ndarray,
    twin_params: CellParameters | None = None,
    ocv_model: OCVModel | None = None,
    initial_soc: float = 0.75,
    ambient_temp_c: float = 25.0,
) -> EKFResult:
    """Run the 2-state [SOC, V1] Extended Kalman Filter digital twin."""
    params = twin_params or CellParameters()
    ocv = ocv_model or OCVModel(params.ocv_min_v, params.ocv_max_v)
    return _run_ekf_core(
        current_meas_a=current_meas_a,
        voltage_meas_v=voltage_meas_v,
        twin_params=params,
        ocv_model=ocv,
        initial_soc=initial_soc,
        ambient_temp_c=ambient_temp_c,
        adaptive=False,
    )


def run_adaptive_ekf(
    current_meas_a: np.ndarray,
    voltage_meas_v: np.ndarray,
    twin_params: CellParameters | None = None,
    ocv_model: OCVModel | None = None,
    initial_soc: float = 0.75,
    ambient_temp_c: float = 25.0,
) -> EKFResult:
    """Run the 3-state [SOC, V1, R0] Adaptive Extended Kalman Filter digital twin."""
    params = twin_params or CellParameters()
    ocv = ocv_model or OCVModel(params.ocv_min_v, params.ocv_max_v)
    return _run_ekf_core(
        current_meas_a=current_meas_a,
        voltage_meas_v=voltage_meas_v,
        twin_params=params,
        ocv_model=ocv,
        initial_soc=initial_soc,
        ambient_temp_c=ambient_temp_c,
        adaptive=True,
    )


def compute_rmse_pct(est_soc: np.ndarray, true_soc: np.ndarray, start_idx: int = 0) -> float:
    """Compute RMSE in % SOC units from start_idx onward."""
    diff_pct = (est_soc[start_idx:] - true_soc[start_idx:]) * 100.0
    return float(np.sqrt(np.mean(diff_pct**2)))


def run_drive_cycle_benchmark(
    n_cycles: int = 30,
    base_seed: int = 100,
    true_initial_soc: float = 0.90,
    wrong_initial_soc: float = 0.75,
    settle_s: int = 600,
) -> DriveCycleBenchmarkResult:
    """Evaluate all 4 SOC estimators across N perturbed drive cycles (Table 4.1)."""
    nominal = CellParameters()
    ocv = OCVModel(nominal.ocv_min_v, nominal.ocv_max_v)

    rmse_cc_wrong_full, rmse_cc_wrong_post = [], []
    rmse_cc_ok_full, rmse_cc_ok_post = [], []
    rmse_ekf_full, rmse_ekf_post = [], []
    rmse_aekf_full, rmse_aekf_post = [], []

    sample_sim = None
    sample_cc_wrong = None
    sample_cc_correct = None
    sample_ekf = None
    sample_adaptive_ekf = None

    settle_idx = int(settle_s / nominal.dt_s)

    for idx in range(n_cycles):
        cfg = DriveCycleConfig(initial_soc=true_initial_soc, seed=base_seed + idx)
        sim = simulate_drive_cycle(config=cfg, nominal_params=nominal, perturb_cell=True)

        cc_wrong = run_coulomb_counting(
            sim.current_meas_a, dt_s=nominal.dt_s, q_ah=nominal.q_ah, initial_soc=wrong_initial_soc
        )
        cc_ok = run_coulomb_counting(
            sim.current_meas_a, dt_s=nominal.dt_s, q_ah=nominal.q_ah, initial_soc=true_initial_soc
        )
        ekf_res = run_standard_ekf(
            sim.current_meas_a,
            sim.voltage_meas_v,
            twin_params=nominal,
            ocv_model=ocv,
            initial_soc=wrong_initial_soc,
            ambient_temp_c=sim.ambient_temp_c,
        )
        aekf_res = run_adaptive_ekf(
            sim.current_meas_a,
            sim.voltage_meas_v,
            twin_params=nominal,
            ocv_model=ocv,
            initial_soc=wrong_initial_soc,
            ambient_temp_c=sim.ambient_temp_c,
        )

        rmse_cc_wrong_full.append(compute_rmse_pct(cc_wrong, sim.soc_true, 0))
        rmse_cc_wrong_post.append(compute_rmse_pct(cc_wrong, sim.soc_true, settle_idx))
        rmse_cc_ok_full.append(compute_rmse_pct(cc_ok, sim.soc_true, 0))
        rmse_cc_ok_post.append(compute_rmse_pct(cc_ok, sim.soc_true, settle_idx))
        rmse_ekf_full.append(compute_rmse_pct(ekf_res.soc_est, sim.soc_true, 0))
        rmse_ekf_post.append(compute_rmse_pct(ekf_res.soc_est, sim.soc_true, settle_idx))
        rmse_aekf_full.append(compute_rmse_pct(aekf_res.soc_est, sim.soc_true, 0))
        rmse_aekf_post.append(compute_rmse_pct(aekf_res.soc_est, sim.soc_true, settle_idx))

        if idx == 0:
            sample_sim = sim
            sample_cc_wrong = cc_wrong
            sample_cc_correct = cc_ok
            sample_ekf = ekf_res
            sample_adaptive_ekf = aekf_res

    rows = [
        BenchmarkRow(
            method="Coulomb counting (wrong initial SOC)",
            rmse_full_pct=float(np.mean(rmse_cc_wrong_full)),
            rmse_after_10min_pct=float(np.mean(rmse_cc_wrong_post)),
        ),
        BenchmarkRow(
            method="Coulomb counting (correct initial SOC)",
            rmse_full_pct=float(np.mean(rmse_cc_ok_full)),
            rmse_after_10min_pct=float(np.mean(rmse_cc_ok_post)),
        ),
        BenchmarkRow(
            method="EKF digital twin (wrong initial SOC)",
            rmse_full_pct=float(np.mean(rmse_ekf_full)),
            rmse_after_10min_pct=float(np.mean(rmse_ekf_post)),
        ),
        BenchmarkRow(
            method="Adaptive EKF digital twin (wrong initial SOC)",
            rmse_full_pct=float(np.mean(rmse_aekf_full)),
            rmse_after_10min_pct=float(np.mean(rmse_aekf_post)),
        ),
    ]

    assert sample_sim is not None
    assert sample_cc_wrong is not None
    assert sample_cc_correct is not None
    assert sample_ekf is not None
    assert sample_adaptive_ekf is not None

    return DriveCycleBenchmarkResult(
        rows=rows,
        sample_sim=sample_sim,
        sample_cc_wrong=sample_cc_wrong,
        sample_cc_correct=sample_cc_correct,
        sample_ekf=sample_ekf,
        sample_adaptive_ekf=sample_adaptive_ekf,
    )
