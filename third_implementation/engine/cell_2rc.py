"""Dual-polarization 2-RC Equivalent Circuit Model with Arrhenius thermal scaling & 4-state EKF."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

R_GAS = 8.314462618  # J / (mol * K)
T_REF_K = 298.15     # 25.0 °C


@dataclass(frozen=True)
class Cell2RCParams:
    """Automotive 2-RC + hysteresis + Arrhenius thermal cell parameters."""

    q_ah: float = 2.0
    r0_ref_ohm: float = 0.090
    r1_ref_ohm: float = 0.025
    c1_f: float = 1200.0
    r2_ref_ohm: float = 0.035
    c2_f: float = 18000.0
    ea_r0_j_mol: float = 28000.0
    ea_r1_j_mol: float = 36000.0
    ea_r2_j_mol: float = 32000.0
    hyst_max_v: float = 0.018
    hyst_gamma: float = 0.0025
    c_th_j_per_k: float = 42.0
    ha_w_per_k: float = 0.10
    v_min: float = 2.70
    v_max: float = 4.20
    chemistry: str = "NMC"


class OCVCurve:
    """Chemistry-aware OCV(SOC) curve with exact analytical dOCV/dSOC."""

    _NASA_SOC = np.array([0.00, 0.05, 0.10, 0.15, 0.23, 0.31, 0.39, 0.47, 0.55, 0.63, 0.71, 0.78, 0.86, 0.94, 1.00])
    _NASA_OCV = np.array([3.26, 3.44, 3.55, 3.61, 3.655, 3.686, 3.714, 3.746, 3.785, 3.832, 3.876, 3.930, 3.990, 4.063, 4.192])

    def __init__(self, chemistry: str = "NMC", v_min: float = 2.70, v_max: float = 4.20) -> None:
        self.chemistry = chemistry.upper()
        self.v_min = v_min
        self.v_max = v_max
        self._nasa_pchip = PchipInterpolator(self._NASA_SOC, self._NASA_OCV)
        self._nasa_deriv = self._nasa_pchip.derivative()
        self._g0 = self._raw_g(0.0)
        self._g1 = self._raw_g(1.0)

    def _raw_g(self, soc: float) -> float:
        s = 0.0 if soc < 0.0 else (1.0 if soc > 1.0 else soc)
        if "LFP" in self.chemistry:
            return 0.14 * s + 0.36 * math.tanh(18.0 * (s - 0.04)) + 0.10 * math.tanh(14.0 * (s - 0.94)) + 0.06 * math.tanh(6.0 * (s - 0.50))
        return 0.68 * s + 0.20 * math.tanh(11.0 * (s - 0.07)) + 0.12 * (s * s * s)

    def _raw_dg(self, soc: float) -> float:
        s = 0.0 if soc < 0.0 else (1.0 if soc > 1.0 else soc)
        if "LFP" in self.chemistry:
            c1 = math.cosh(18.0 * (s - 0.04))
            c2 = math.cosh(14.0 * (s - 0.94))
            c3 = math.cosh(6.0 * (s - 0.50))
            return 0.14 + (0.36 * 18.0) / (c1 * c1) + (0.10 * 14.0) / (c2 * c2) + (0.06 * 6.0) / (c3 * c3)
        c1 = math.cosh(11.0 * (s - 0.07))
        return 0.68 + (0.20 * 11.0) / (c1 * c1) + 0.36 * (s * s)

    def ocv(self, soc: float) -> float:
        s = 0.0 if soc < 0.0 else (1.0 if soc > 1.0 else soc)
        if "NASA" in self.chemistry or "LCO" in self.chemistry:
            return float(self._nasa_pchip(s))
        g = self._raw_g(s)
        return self.v_min + (self.v_max - self.v_min) * (g - self._g0) / (self._g1 - self._g0)

    def docv_dsoc(self, soc: float) -> float:
        s = 0.0 if soc < 0.0 else (1.0 if soc > 1.0 else soc)
        if "NASA" in self.chemistry or "LCO" in self.chemistry:
            return max(0.05, float(self._nasa_deriv(s)))
        dg = self._raw_dg(s)
        return (self.v_max - self.v_min) * dg / (self._g1 - self._g0)


def arrhenius_scale(temp_c: float, ea_j_mol: float) -> float:
    """Compute Arrhenius multiplier relative to 25 °C (298.15 K)."""
    t_k = max(233.15, min(353.15, temp_c + 273.15))
    return math.exp((ea_j_mol / R_GAS) * (1.0 / t_k - 1.0 / T_REF_K))


@dataclass
class EKF2RCResult:
    """Output of the 4-state [SOC, V1, V2, R0_ref] Adaptive Dual-Polarization EKF."""

    time_s: np.ndarray
    soc_est: np.ndarray
    v1_est_v: np.ndarray
    v2_est_v: np.ndarray
    r0_ref_est_ohm: np.ndarray
    r0_eff_est_ohm: np.ndarray
    v_pred_v: np.ndarray
    innovation_v: np.ndarray
    temp_twin_c: np.ndarray
    hyst_v: np.ndarray


def run_adaptive_ekf_2rc(
    time_s: np.ndarray,
    current_meas_a: np.ndarray,
    voltage_meas_v: np.ndarray,
    temp_meas_c: np.ndarray,
    params: Cell2RCParams,
    ocv_curve: OCVCurve,
    initial_soc: float = 0.80,
    ambient_temp_c: float = 24.0,
    meas_noise_std_v: float = 0.012,
) -> EKF2RCResult:
    """Run 4-state [SOC, V1, V2, R0_ref] Adaptive EKF supporting non-uniform timestamps."""
    n = len(time_s)
    x = np.array([float(np.clip(initial_soc, 0.0, 1.0)), 0.0, 0.0, params.r0_ref_ohm], dtype=float)
    p = np.diag([0.20**2, 0.015**2, 0.015**2, (0.4 * params.r0_ref_ohm) ** 2])

    soc_out = np.zeros(n, dtype=float)
    v1_out = np.zeros(n, dtype=float)
    v2_out = np.zeros(n, dtype=float)
    r0_ref_out = np.zeros(n, dtype=float)
    r0_eff_out = np.zeros(n, dtype=float)
    v_pred_out = np.zeros(n, dtype=float)
    innov_out = np.zeros(n, dtype=float)
    temp_twin_out = np.zeros(n, dtype=float)
    hyst_out = np.zeros(n, dtype=float)

    vh = 0.0
    t_twin = float(temp_meas_c[0]) if n > 0 else float(ambient_temp_c)
    rn = meas_noise_std_v**2

    for k in range(n):
        dt = float(time_s[k] - time_s[k - 1]) if k > 0 else 1.0
        dt = max(0.05, min(60.0, dt))
        i_k = float(current_meas_a[k])
        v_meas = float(voltage_meas_v[k])
        t_c = float(temp_meas_c[k])

        scale_r0 = arrhenius_scale(t_c, params.ea_r0_j_mol)
        scale_r1 = arrhenius_scale(t_c, params.ea_r1_j_mol)
        scale_r2 = arrhenius_scale(t_c, params.ea_r2_j_mol)

        r1_eff = params.r1_ref_ohm * scale_r1
        r2_eff = params.r2_ref_ohm * scale_r2
        a1 = math.exp(-dt / max(0.2, r1_eff * params.c1_f))
        a2 = math.exp(-dt / max(0.5, r2_eff * params.c2_f))

        # Hysteresis state
        if abs(i_k) > 0.02:
            eh = math.exp(-params.hyst_gamma * abs(i_k) * dt)
            vh = eh * vh - (1.0 - eh) * params.hyst_max_v * (1.0 if i_k > 0 else -1.0)

        # Time update
        x_pred = x.copy()
        x_pred[0] = float(np.clip(x[0] - (i_k * dt) / (3600.0 * params.q_ah), 0.0, 1.0))
        x_pred[1] = a1 * x[1] + r1_eff * (1.0 - a1) * i_k
        x_pred[2] = a2 * x[2] + r2_eff * (1.0 - a2) * i_k

        f_mat = np.diag([1.0, a1, a2, 1.0])
        q_proc = np.diag([8e-8 * dt, 2e-7 * dt, 2e-7 * dt, (3e-5 * params.r0_ref_ohm) ** 2 * dt])
        p_pred = f_mat @ p @ f_mat.T + q_proc

        r0_eff = float(x_pred[3]) * scale_r0
        v_hat = ocv_curve.ocv(float(x_pred[0])) + vh - float(x_pred[1]) - float(x_pred[2]) - r0_eff * i_k
        docv = ocv_curve.docv_dsoc(float(x_pred[0]))
        h_mat = np.array([[docv, -1.0, -1.0, -scale_r0 * i_k]], dtype=float)

        s_inn = float((h_mat @ p_pred @ h_mat.T)[0, 0] + rn)
        k_gain = (p_pred @ h_mat.T) / s_inn
        innov = v_meas - v_hat

        x = x_pred + k_gain[:, 0] * innov
        x[0] = float(np.clip(x[0], 0.0, 1.0))
        x[3] = float(np.clip(x[3], 0.15 * params.r0_ref_ohm, 3.5 * params.r0_ref_ohm))

        p = (np.eye(4) - k_gain @ h_mat) @ p_pred

        # Coupled lumped thermal twin prediction
        r0_curr_eff = float(x[3]) * scale_r0
        heat_gen = (i_k * i_k) * r0_curr_eff + (x[1] * x[1]) / max(1e-4, r1_eff) + (x[2] * x[2]) / max(1e-4, r2_eff)
        t_twin = t_twin + ((heat_gen - params.ha_w_per_k * (t_twin - ambient_temp_c)) / params.c_th_j_per_k) * dt

        soc_out[k] = float(x[0])
        v1_out[k] = float(x[1])
        v2_out[k] = float(x[2])
        r0_ref_out[k] = float(x[3])
        r0_eff_out[k] = r0_curr_eff
        v_pred_out[k] = v_hat
        innov_out[k] = innov
        temp_twin_out[k] = t_twin
        hyst_out[k] = vh

    return EKF2RCResult(
        time_s=time_s,
        soc_est=soc_out,
        v1_est_v=v1_out,
        v2_est_v=v2_out,
        r0_ref_est_ohm=r0_ref_out,
        r0_eff_est_ohm=r0_eff_out,
        v_pred_v=v_pred_out,
        innovation_v=innov_out,
        temp_twin_c=temp_twin_out,
        hyst_v=hyst_out,
    )


def identify_2rc_from_real_waveform(
    time_s: np.ndarray,
    current_a: np.ndarray,
    voltage_v: np.ndarray,
    capacity_ah: float,
    initial_soc: float = 1.0,
    v_min: float = 3.26,
    v_max: float = 4.19,
    chemistry: str = "NASA_LCO",
) -> tuple[Cell2RCParams, np.ndarray, float]:
    """Identify optimal 2-RC parameters [R0, R1, C1, R2, C2] directly from real lab voltage/current."""
    ocv_curve = OCVCurve(chemistry=chemistry, v_min=v_min, v_max=v_max)

    # Precompute open-loop SOC trajectory from measured current & capacity
    soc_arr = np.zeros(len(time_s), dtype=float)
    s = float(initial_soc)
    for k in range(len(time_s)):
        dt = float(time_s[k] - time_s[k - 1]) if k > 0 else 0.0
        s = max(0.0, min(1.0, s - (float(current_a[k]) * dt) / (3600.0 * capacity_ah)))
        soc_arr[k] = s
    ocv_arr = np.array([ocv_curve.ocv(float(x)) for x in soc_arr], dtype=float)

    def _simulate_v(theta: np.ndarray) -> np.ndarray:
        r0, r1, c1, r2, c2 = theta
        v1, v2 = 0.0, 0.0
        v_sim = np.zeros(len(time_s), dtype=float)
        for k in range(len(time_s)):
            dt = float(time_s[k] - time_s[k - 1]) if k > 0 else 0.0
            i_k = float(current_a[k])
            if dt > 0.0:
                a1 = math.exp(-dt / max(0.2, r1 * c1))
                a2 = math.exp(-dt / max(0.5, r2 * c2))
                v1 = a1 * v1 + r1 * (1.0 - a1) * i_k
                v2 = a2 * v2 + r2 * (1.0 - a2) * i_k
            v_sim[k] = ocv_arr[k] - v1 - v2 - r0 * i_k
        return v_sim

    res = least_squares(
        lambda th: _simulate_v(th) - voltage_v,
        x0=np.array([0.095, 0.030, 800.0, 0.045, 12000.0]),
        bounds=(
            np.array([0.045, 0.008, 80.0, 0.008, 1000.0]),
            np.array([0.300, 0.180, 12000.0, 0.220, 35000.0]),
        ),
        max_nfev=60,
    )
    r0, r1, c1, r2, c2 = [float(v) for v in res.x]
    v_fit = _simulate_v(res.x)
    rmse_mv = float(np.sqrt(np.mean((v_fit - voltage_v) ** 2)) * 1000.0)

    params = Cell2RCParams(
        q_ah=capacity_ah,
        r0_ref_ohm=r0,
        r1_ref_ohm=r1,
        c1_f=c1,
        r2_ref_ohm=r2,
        c2_f=c2,
        v_min=v_min,
        v_max=v_max,
        chemistry=chemistry,
    )
    return params, v_fit, rmse_mv


def dry_test_on_real_waveform(
    waveform: dict,
    capacity_ah: float,
    mode: str = "discharge",
    wrong_initial_soc: float = 0.72,
    ambient_temp_c: float = 24.0,
) -> dict:
    """Run 2-RC parameter ID + 4-state Adaptive EKF dry-test against real NASA PCoE telemetry."""
    time_s = np.asarray(waveform["time_s"], dtype=float)
    voltage_v = np.asarray(waveform["voltage_v"], dtype=float)
    current_a = np.asarray(waveform["current_a"], dtype=float)
    temp_c = np.asarray(waveform["temp_c"], dtype=float)
    cum_ah = np.asarray(waveform["cum_ah"], dtype=float)

    true_init_soc = 1.0 if mode == "discharge" else max(0.05, 1.0 - abs(float(cum_ah[-1])) / capacity_ah)
    if mode == "discharge":
        soc_ref = np.clip(1.0 + cum_ah / capacity_ah, 0.0, 1.0)
    else:
        soc_ref = np.clip(true_init_soc + cum_ah / capacity_ah, 0.0, 1.0)

    params, v_fit, id_rmse_mv = identify_2rc_from_real_waveform(
        time_s=time_s,
        current_a=current_a,
        voltage_v=voltage_v,
        capacity_ah=capacity_ah,
        initial_soc=float(soc_ref[0]),
    )
    ocv = OCVCurve(chemistry=params.chemistry, v_min=params.v_min, v_max=params.v_max)
    ekf = run_adaptive_ekf_2rc(
        time_s=time_s,
        current_meas_a=current_a,
        voltage_meas_v=voltage_v,
        temp_meas_c=temp_c,
        params=params,
        ocv_curve=ocv,
        initial_soc=wrong_initial_soc,
        ambient_temp_c=ambient_temp_c,
    )

    # Coulomb counting starting from wrong initial SOC
    cc = np.zeros_like(soc_ref)
    s_cc = float(wrong_initial_soc)
    for k in range(len(time_s)):
        dt = float(time_s[k] - time_s[k - 1]) if k > 0 else 0.0
        s_cc = max(0.0, min(1.0, s_cc - (float(current_a[k]) * dt) / (3600.0 * capacity_ah)))
        cc[k] = s_cc

    settle_idx = int(np.searchsorted(time_s, 600.0))
    settle_idx = min(settle_idx, max(0, len(time_s) - 5))

    soc_rmse_ekf = float(np.sqrt(np.mean(((ekf.soc_est[settle_idx:] - soc_ref[settle_idx:]) * 100.0) ** 2)))
    soc_rmse_cc = float(np.sqrt(np.mean(((cc[settle_idx:] - soc_ref[settle_idx:]) * 100.0) ** 2)))
    volt_rmse_ekf_mv = float(np.sqrt(np.mean((ekf.v_pred_v[settle_idx:] - voltage_v[settle_idx:]) ** 2)) * 1000.0)

    return {
        "identified_params": {
            "q_ah": round(params.q_ah, 4),
            "r0_mohm": round(params.r0_ref_ohm * 1000.0, 2),
            "r1_mohm": round(params.r1_ref_ohm * 1000.0, 2),
            "c1_f": round(params.c1_f, 1),
            "r2_mohm": round(params.r2_ref_ohm * 1000.0, 2),
            "c2_f": round(params.c2_f, 1),
            "model_fit_rmse_mv": round(id_rmse_mv, 2),
            "ekf_volt_rmse_mv": round(volt_rmse_ekf_mv, 2),
            "ekf_soc_rmse_pct": round(soc_rmse_ekf, 2),
            "cc_soc_rmse_pct": round(soc_rmse_cc, 2),
        },
        "series": [
            {
                "t_s": round(float(time_s[k]), 1),
                "v_real": round(float(voltage_v[k]), 4),
                "v_2rc_fit": round(float(v_fit[k]), 4),
                "v_ekf_pred": round(float(ekf.v_pred_v[k]), 4),
                "i_real": round(float(current_a[k]), 3),
                "t_real": round(float(temp_c[k]), 2),
                "t_twin": round(float(ekf.temp_twin_c[k]), 2),
                "soc_ref": round(float(soc_ref[k] * 100.0), 2),
                "soc_ekf": round(float(ekf.soc_est[k] * 100.0), 2),
                "soc_cc": round(float(cc[k] * 100.0), 2),
                "r0_est_mohm": round(float(ekf.r0_eff_est_ohm[k] * 1000.0), 2),
            }
            for k in range(len(time_s))
        ],
    }
