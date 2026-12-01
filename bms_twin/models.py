"""Physical cell and digital twin electrical/thermal models."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

FaultType = Literal["none", "internal_short", "cooling_failure", "voltage_bias"]


@dataclass(frozen=True)
class CellParameters:
    """Nominal or perturbed parameters for the 2.5 Ah lithium-ion cell (Table 3.1)."""

    q_ah: float = 2.5
    r0_ohm: float = 0.045
    r1_ohm: float = 0.020
    c1_f: float = 2000.0
    c_th_j_per_k: float = 46.0
    ha_w_per_k: float = 0.08
    ocv_min_v: float = 3.00
    ocv_max_v: float = 4.20
    dt_s: float = 1.0

    def perturbed(self, rng: np.random.Generator) -> CellParameters:
        """Return a cell variant with random parameter mismatch (Section 3.3)."""
        return CellParameters(
            q_ah=self.q_ah * float(rng.uniform(0.98, 1.02)),
            r0_ohm=self.r0_ohm * float(rng.uniform(0.85, 1.15)),
            r1_ohm=self.r1_ohm * float(rng.uniform(0.85, 1.15)),
            c1_f=self.c1_f * float(rng.uniform(0.85, 1.15)),
            c_th_j_per_k=self.c_th_j_per_k * float(rng.uniform(0.95, 1.05)),
            ha_w_per_k=self.ha_w_per_k * float(rng.uniform(0.90, 1.10)),
            ocv_min_v=self.ocv_min_v,
            ocv_max_v=self.ocv_max_v,
            dt_s=self.dt_s,
        )


@dataclass(frozen=True)
class SensorNoiseConfig:
    """Simulated sensor errors from Table 3.2."""

    voltage_noise_std_v: float = 0.005
    current_bias_a: float = 0.050
    current_noise_std_a: float = 0.020
    temp_noise_std_c: float = 0.20


@dataclass(frozen=True)
class DriveCycleConfig:
    """Configuration for a synthetic drive cycle (Section 3.3)."""

    duration_s: int = 3000
    dt_s: float = 1.0
    initial_soc: float = 0.90
    ambient_temp_c: float = 25.0
    min_current_a: float = -1.5
    max_current_a: float = 3.5
    segment_min_s: int = 30
    segment_max_s: int = 120
    seed: int = 42


@dataclass(frozen=True)
class FaultConfig:
    """Fault injection configuration (Section 3.3)."""

    fault_type: FaultType = "none"
    onset_s: int = 1200
    short_resistance_ohm: float = 20.0
    cooling_loss_fraction: float = 0.80
    voltage_bias_v: float = 0.060


class OCVModel:
    """Smooth, monotonic Li-ion OCV(SOC) curve from 3.00 V to 4.20 V."""

    def __init__(self, v_min: float = 3.00, v_max: float = 4.20) -> None:
        self.v_min = v_min
        self.v_max = v_max
        self._g0 = self._raw_g(0.0)
        self._g1 = self._raw_g(1.0)

    @staticmethod
    def _raw_g(soc: np.ndarray | float) -> np.ndarray | float:
        s = np.clip(soc, 0.0, 1.0)
        return 0.72 * s + 0.16 * np.tanh(12.0 * (s - 0.06)) + 0.12 * (s**3)

    @staticmethod
    def _raw_dg(soc: np.ndarray | float) -> np.ndarray | float:
        s = np.clip(soc, 0.0, 1.0)
        sech2 = 1.0 / np.cosh(12.0 * (s - 0.06)) ** 2
        return 0.72 + 0.16 * 12.0 * sech2 + 0.36 * (s**2)

    def ocv(self, soc: np.ndarray | float) -> np.ndarray | float:
        """Compute open-circuit voltage (V) at a given SOC in [0, 1]."""
        g = self._raw_g(soc)
        return self.v_min + (self.v_max - self.v_min) * (g - self._g0) / (self._g1 - self._g0)

    def ocv_scalar(self, soc: float) -> float:
        """Fast scalar OCV(SOC) evaluation using math.tanh."""
        s = 0.0 if soc < 0.0 else (1.0 if soc > 1.0 else soc)
        g = 0.72 * s + 0.16 * math.tanh(12.0 * (s - 0.06)) + 0.12 * (s * s * s)
        return self.v_min + (self.v_max - self.v_min) * (g - self._g0) / (self._g1 - self._g0)

    def docv_dsoc(self, soc: np.ndarray | float) -> np.ndarray | float:
        """Compute analytical derivative dOCV/dSOC (V per unit SOC)."""
        dg = self._raw_dg(soc)
        return (self.v_max - self.v_min) * dg / (self._g1 - self._g0)

    def docv_dsoc_scalar(self, soc: float) -> float:
        """Fast scalar dOCV/dSOC evaluation using math.cosh."""
        s = 0.0 if soc < 0.0 else (1.0 if soc > 1.0 else soc)
        ch = math.cosh(12.0 * (s - 0.06))
        dg = 0.72 + 1.92 / (ch * ch) + 0.36 * (s * s)
        return (self.v_max - self.v_min) * dg / (self._g1 - self._g0)


@dataclass
class DriveCycleSimulation:
    """True and measured signals from one simulated drive cycle."""

    time_s: np.ndarray
    current_true_a: np.ndarray
    current_meas_a: np.ndarray
    voltage_true_v: np.ndarray
    voltage_meas_v: np.ndarray
    temp_true_c: np.ndarray
    temp_meas_c: np.ndarray
    soc_true: np.ndarray
    v1_true_v: np.ndarray
    cell_params: CellParameters
    ambient_temp_c: float
    fault_config: FaultConfig = field(default_factory=FaultConfig)


def generate_piecewise_current(
    duration_s: int,
    dt_s: float,
    rng: np.random.Generator,
    min_current_a: float = -1.5,
    max_current_a: float = 3.5,
    segment_min_s: int = 30,
    segment_max_s: int = 120,
) -> np.ndarray:
    """Generate a piecewise-constant drive-cycle current profile (discharge > 0)."""
    n_steps = int(duration_s / dt_s)
    current = np.zeros(n_steps, dtype=float)
    idx = 0
    while idx < n_steps:
        seg_len = int(rng.integers(segment_min_s, segment_max_s + 1))
        # Mix discharge pulses, rest periods, and regen charging pulses
        mode = float(rng.random())
        if mode < 0.15:
            val = 0.0
        elif mode < 0.40:
            val = float(rng.uniform(min_current_a, -0.2))
        else:
            val = float(rng.uniform(0.3, max_current_a))
        end = min(idx + seg_len, n_steps)
        current[idx:end] = val
        idx = end
    return current


class SimulatedCell:
    """First-order RC + lumped thermal model acting as the physical battery."""

    def __init__(
        self,
        params: CellParameters,
        ocv_model: OCVModel | None = None,
        noise_config: SensorNoiseConfig | None = None,
    ) -> None:
        self.params = params
        self.ocv_model = ocv_model or OCVModel(params.ocv_min_v, params.ocv_max_v)
        self.noise_config = noise_config or SensorNoiseConfig()

    def simulate_profile(
        self,
        current_a: np.ndarray,
        initial_soc: float = 0.90,
        ambient_temp_c: float = 25.0,
        fault: FaultConfig | None = None,
        rng: np.random.Generator | None = None,
        add_noise: bool = True,
    ) -> DriveCycleSimulation:
        """Simulate the cell over a current profile and return true + noisy signals."""
        rng = rng or np.random.default_rng(42)
        fault = fault or FaultConfig()

        n = len(current_a)
        dt = self.params.dt_s
        time_s = np.arange(n, dtype=float) * dt

        soc = np.zeros(n, dtype=float)
        v1 = np.zeros(n, dtype=float)
        voltage_true = np.zeros(n, dtype=float)
        temp_true = np.zeros(n, dtype=float)

        soc_curr = float(initial_soc)
        if soc_curr < 0.0:
            soc_curr = 0.0
        elif soc_curr > 1.0:
            soc_curr = 1.0
        v1_curr = 0.0
        temp_curr = float(ambient_temp_c)

        a_rc = math.exp(-dt / (self.params.r1_ohm * self.params.c1_f))
        r0 = self.params.r0_ohm
        r1 = self.params.r1_ohm
        q_as = 3600.0 * self.params.q_ah
        ha_nom = self.params.ha_w_per_k
        c_th = self.params.c_th_j_per_k
        ocv_scalar = self.ocv_model.ocv_scalar

        for k in range(n):
            t_s = time_s[k]
            i_load = float(current_a[k])

            fault_active = fault.fault_type != "none" and t_s >= fault.onset_s
            ha_eff = ha_nom
            extra_heat_w = 0.0
            i_short = 0.0

            if fault_active and fault.fault_type == "cooling_failure":
                ha_eff = ha_nom * (1.0 - fault.cooling_loss_fraction)

            if fault_active and fault.fault_type == "internal_short":
                v_est = ocv_scalar(soc_curr) - v1_curr - r0 * i_load
                if v_est > 0.0:
                    i_short = v_est / fault.short_resistance_ohm
                    extra_heat_w = (v_est * v_est) / fault.short_resistance_ohm

            i_total = i_load + i_short

            # Equations (3.1) - (3.3)
            soc_curr = soc_curr - (i_total * dt) / q_as
            if soc_curr < 0.0:
                soc_curr = 0.0
            elif soc_curr > 1.0:
                soc_curr = 1.0
            v1_curr = a_rc * v1_curr + r1 * (1.0 - a_rc) * i_load
            v_term = ocv_scalar(soc_curr) - v1_curr - r0 * i_load

            # Equation (3.4) Lumped thermal model
            heat_gen = (i_load * i_load) * r0 + (v1_curr * v1_curr) / r1 + extra_heat_w
            heat_loss = ha_eff * (temp_curr - ambient_temp_c)
            temp_curr = temp_curr + ((heat_gen - heat_loss) / c_th) * dt

            soc[k] = soc_curr
            v1[k] = v1_curr
            voltage_true[k] = v_term
            temp_true[k] = temp_curr

        if add_noise:
            v_noise = rng.normal(0.0, self.noise_config.voltage_noise_std_v, size=n)
            i_noise = self.noise_config.current_bias_a + rng.normal(
                0.0, self.noise_config.current_noise_std_a, size=n
            )
            t_noise = rng.normal(0.0, self.noise_config.temp_noise_std_c, size=n)
        else:
            v_noise = np.zeros(n)
            i_noise = np.zeros(n)
            t_noise = np.zeros(n)

        voltage_meas = voltage_true + v_noise
        if fault.fault_type == "voltage_bias":
            mask = time_s >= fault.onset_s
            voltage_meas = voltage_meas + np.where(mask, fault.voltage_bias_v, 0.0)

        current_meas = current_a + i_noise
        temp_meas = temp_true + t_noise

        return DriveCycleSimulation(
            time_s=time_s,
            current_true_a=current_a.copy(),
            current_meas_a=current_meas,
            voltage_true_v=voltage_true,
            voltage_meas_v=voltage_meas,
            temp_true_c=temp_true,
            temp_meas_c=temp_meas,
            soc_true=soc,
            v1_true_v=v1,
            cell_params=self.params,
            ambient_temp_c=ambient_temp_c,
            fault_config=fault,
        )


def simulate_drive_cycle(
    config: DriveCycleConfig | None = None,
    nominal_params: CellParameters | None = None,
    fault: FaultConfig | None = None,
    perturb_cell: bool = True,
) -> DriveCycleSimulation:
    """Convenience helper to simulate a single perturbed cell drive cycle."""
    cfg = config or DriveCycleConfig()
    nom = nominal_params or CellParameters(dt_s=cfg.dt_s)
    rng = np.random.default_rng(cfg.seed)
    cell_params = nom.perturbed(rng) if perturb_cell else nom
    current = generate_piecewise_current(
        duration_s=cfg.duration_s,
        dt_s=cfg.dt_s,
        rng=rng,
        min_current_a=cfg.min_current_a,
        max_current_a=cfg.max_current_a,
        segment_min_s=cfg.segment_min_s,
        segment_max_s=cfg.segment_max_s,
    )
    cell = SimulatedCell(cell_params)
    return cell.simulate_profile(
        current_a=current,
        initial_soc=cfg.initial_soc,
        ambient_temp_c=cfg.ambient_temp_c,
        fault=fault,
        rng=rng,
        add_noise=True,
    )
