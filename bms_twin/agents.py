"""Five-agent closed-loop workflow methodology (Section 3.5 & Fig. 3.3)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .charging import _select_adaptive_current
from .diagnosis import ResidualThresholds, compute_residuals
from .estimators import run_adaptive_ekf, run_coulomb_counting
from .models import CellParameters, DriveCycleConfig, FaultConfig, OCVModel, simulate_drive_cycle


@dataclass
class MonitoringOutput:
    """Output from Agent 1: Monitoring agent."""

    voltage_v: float
    current_a: float
    temp_c: float
    hard_limit_violation: bool
    reason: str


@dataclass
class TwinEstimationOutput:
    """Output from Agent 2: Twin estimation agent."""

    soc_pct: float
    v1_v: float
    r0_mohm: float
    temp_twin_c: float
    innovation_mv: float


@dataclass
class DiagnosisOutput:
    """Output from Agent 3: Diagnosis agent."""

    temp_residual_c: float
    voltage_residual_mv: float
    soc_divergence_pct: float
    fault_warning: bool
    status_label: str


@dataclass
class HealthOutput:
    """Output from Agent 4: Health agent."""

    estimated_soh_pct: float
    forecast_eol_cycle: int
    current_cycle: int


@dataclass
class ChargingOutput:
    """Output from Agent 5: Charging agent."""

    recommended_max_charge_a: float
    action: str


@dataclass
class AgentStepSnapshot:
    """Complete snapshot of all 5 agents at one sample instant."""

    time_s: int
    monitoring: MonitoringOutput
    twin: TwinEstimationOutput
    diagnosis: DiagnosisOutput
    health: HealthOutput
    charging: ChargingOutput


@dataclass
class AgentWorkflowResult:
    """End-to-end closed-loop execution log across all 5 cooperating agents."""

    snapshots: list[AgentStepSnapshot]
    time_s: np.ndarray
    voltage_meas_v: np.ndarray
    current_meas_a: np.ndarray
    temp_meas_c: np.ndarray
    soc_true_pct: np.ndarray
    soc_twin_pct: np.ndarray
    r0_twin_mohm: np.ndarray
    temp_twin_c: np.ndarray
    temp_res_c: np.ndarray
    volt_res_mv: np.ndarray
    recommended_charge_a: np.ndarray
    alarm_active: np.ndarray
    first_alarm_s: int | None


class MonitoringAgent:
    """Agent 1: Reads sensor data and checks fixed protection limits."""

    def __init__(self, v_high: float = 4.25, v_low: float = 2.80, t_high: float = 60.0) -> None:
        self.v_high = v_high
        self.v_low = v_low
        self.t_high = t_high

    def step(self, voltage_v: float, current_a: float, temp_c: float) -> MonitoringOutput:
        reasons: list[str] = []
        if voltage_v > self.v_high:
            reasons.append(f"Overvoltage ({voltage_v:.2f} V > {self.v_high:.2f} V)")
        elif voltage_v < self.v_low:
            reasons.append(f"Undervoltage ({voltage_v:.2f} V < {self.v_low:.2f} V)")
        if temp_c > self.t_high:
            reasons.append(f"Overtemperature ({temp_c:.1f} °C > {self.t_high:.1f} °C)")
        violated = len(reasons) > 0
        return MonitoringOutput(
            voltage_v=voltage_v,
            current_a=current_a,
            temp_c=temp_c,
            hard_limit_violation=violated,
            reason="; ".join(reasons) if reasons else "Within safe range",
        )


class TwinEstimationAgent:
    """Agent 2: Updates SOC, resistance R0, and expected temperature via Adaptive EKF + thermal model."""

    def __init__(self, params: CellParameters | None = None) -> None:
        self.params = params or CellParameters()
        self.ocv = OCVModel(self.params.ocv_min_v, self.params.ocv_max_v)

    def run_sequence(
        self,
        current_meas_a: np.ndarray,
        voltage_meas_v: np.ndarray,
        initial_soc: float,
        ambient_temp_c: float,
    ):
        ekf = run_adaptive_ekf(
            current_meas_a=current_meas_a,
            voltage_meas_v=voltage_meas_v,
            twin_params=self.params,
            ocv_model=self.ocv,
            initial_soc=initial_soc,
            ambient_temp_c=ambient_temp_c,
        )
        cc = run_coulomb_counting(
            current_meas_a=current_meas_a,
            dt_s=self.params.dt_s,
            q_ah=self.params.q_ah,
            initial_soc=initial_soc,
        )
        return ekf, cc


class DiagnosisAgent:
    """Agent 3: Evaluates smoothed residuals against calibrated thresholds."""

    def __init__(self, thresholds: ResidualThresholds | None = None) -> None:
        self.thresholds = thresholds or ResidualThresholds()

    def step(
        self,
        time_s: int,
        temp_res_c: float,
        volt_res_mv: float,
        soc_div_pct: float,
    ) -> DiagnosisOutput:
        if time_s < self.thresholds.settle_time_s:
            return DiagnosisOutput(
                temp_residual_c=temp_res_c,
                voltage_residual_mv=volt_res_mv,
                soc_divergence_pct=soc_div_pct,
                fault_warning=False,
                status_label="Filter settling (< 600 s)",
            )

        warnings: list[str] = []
        if temp_res_c > self.thresholds.temp_residual_c:
            warnings.append("Thermal residual")
        if volt_res_mv > self.thresholds.voltage_residual_mv:
            warnings.append("Voltage innovation")
        if time_s >= (self.thresholds.settle_time_s + 300) and soc_div_pct > self.thresholds.soc_divergence_pct:
            warnings.append("SOC divergence")

        fault = len(warnings) > 0
        return DiagnosisOutput(
            temp_residual_c=temp_res_c,
            voltage_residual_mv=volt_res_mv,
            soc_divergence_pct=soc_div_pct,
            fault_warning=fault,
            status_label=", ".join(warnings) if fault else "Nominal",
        )


class HealthAgent:
    """Agent 4: Provides session SOH estimate and RUL forecast."""

    def __init__(self, soh_pct: float = 92.0, forecast_eol_cycle: int = 520, current_cycle: int = 180) -> None:
        self.soh_pct = soh_pct
        self.forecast_eol_cycle = forecast_eol_cycle
        self.current_cycle = current_cycle

    def step(self) -> HealthOutput:
        return HealthOutput(
            estimated_soh_pct=self.soh_pct,
            forecast_eol_cycle=self.forecast_eol_cycle,
            current_cycle=self.current_cycle,
        )


class ChargingAgent:
    """Agent 5: Selects safe charging current respecting health, temperature, and fault status."""

    def __init__(
        self,
        params: CellParameters | None = None,
        base_cc_a: float = 3.75,
        temp_limit_c: float = 42.0,
        volt_limit_v: float = 4.20,
    ) -> None:
        self.params = params or CellParameters()
        self.ocv = OCVModel(self.params.ocv_min_v, self.params.ocv_max_v)
        self.base_cc_a = base_cc_a
        self.temp_limit_c = temp_limit_c
        self.volt_limit_v = volt_limit_v

    def step(
        self,
        monitoring: MonitoringOutput,
        diagnosis: DiagnosisOutput,
        health: HealthOutput,
        soc_est: float,
        v1_est_v: float,
        r0_est_ohm: float,
        temp_c: float,
        ambient_temp_c: float,
    ) -> ChargingOutput:
        if monitoring.hard_limit_violation:
            return ChargingOutput(
                recommended_max_charge_a=0.0,
                action="STOP charge (protection limit violated)",
            )

        i_soh_cap = self.base_cc_a * (health.estimated_soh_pct / 100.0)
        if diagnosis.fault_warning:
            i_soh_cap *= 0.50

        eff_params = CellParameters(
            q_ah=self.params.q_ah * (health.estimated_soh_pct / 100.0),
            r0_ohm=r0_est_ohm,
            r1_ohm=self.params.r1_ohm,
            c1_f=self.params.c1_f,
            c_th_j_per_k=self.params.c_th_j_per_k,
            ha_w_per_k=self.params.ha_w_per_k,
        )
        i_safe = _select_adaptive_current(
            soc=soc_est,
            v1_v=v1_est_v,
            temp_c=temp_c,
            i_max_a=i_soh_cap,
            params=eff_params,
            ocv_model=self.ocv,
            ambient_temp_c=ambient_temp_c,
            temp_limit_c=self.temp_limit_c,
            volt_limit_v=self.volt_limit_v,
            horizon_s=120,
        )

        if diagnosis.fault_warning:
            action = f"Derated 50% due to fault ({diagnosis.status_label})"
        elif i_safe < i_soh_cap - 0.05:
            action = "Thermal/voltage prediction throttle active"
        else:
            action = "Health-derated normal charge allowance"

        return ChargingOutput(recommended_max_charge_a=float(i_safe), action=action)


def run_agent_workflow(
    fault_type: str = "none",
    fault_onset_s: int = 1200,
    ambient_temp_c: float = 30.0,
    soh_pct: float = 90.0,
    forecast_eol_cycle: int = 480,
    current_cycle: int = 210,
    seed: int = 42,
    sample_stride_s: int = 10,
) -> AgentWorkflowResult:
    """Execute the 5-agent closed-loop pipeline over a 3000 s drive cycle."""
    nominal = CellParameters()
    cfg = DriveCycleConfig(duration_s=3000, ambient_temp_c=ambient_temp_c, initial_soc=0.90, seed=seed)
    fault_cfg = FaultConfig(fault_type=fault_type, onset_s=fault_onset_s)  # type: ignore[arg-type]
    sim = simulate_drive_cycle(config=cfg, nominal_params=nominal, fault=fault_cfg, perturb_cell=True)

    monitor = MonitoringAgent()
    twin_agent = TwinEstimationAgent(nominal)
    diag_agent = DiagnosisAgent()
    health_agent = HealthAgent(
        soh_pct=soh_pct, forecast_eol_cycle=forecast_eol_cycle, current_cycle=current_cycle
    )
    charge_agent = ChargingAgent(nominal)

    ekf, cc = twin_agent.run_sequence(
        current_meas_a=sim.current_meas_a,
        voltage_meas_v=sim.voltage_meas_v,
        initial_soc=0.90,
        ambient_temp_c=ambient_temp_c,
    )
    temp_res, volt_res_mv, soc_div_pct = compute_residuals(sim, ekf, cc, dt_s=nominal.dt_s)

    n = len(sim.time_s)
    rec_charge = np.zeros(n, dtype=float)
    alarm_active = np.zeros(n, dtype=bool)
    snapshots: list[AgentStepSnapshot] = []
    first_alarm = None

    for k in range(n):
        t_s = int(sim.time_s[k])
        mon_out = monitor.step(
            voltage_v=float(sim.voltage_meas_v[k]),
            current_a=float(sim.current_meas_a[k]),
            temp_c=float(sim.temp_meas_c[k]),
        )
        diag_out = diag_agent.step(
            time_s=t_s,
            temp_res_c=float(temp_res[k]),
            volt_res_mv=float(volt_res_mv[k]),
            soc_div_pct=float(soc_div_pct[k]),
        )
        hlth_out = health_agent.step()
        chg_out = charge_agent.step(
            monitoring=mon_out,
            diagnosis=diag_out,
            health=hlth_out,
            soc_est=float(ekf.soc_est[k]),
            v1_est_v=float(ekf.v1_est_v[k]),
            r0_est_ohm=float(ekf.r0_est_ohm[k]),
            temp_c=float(sim.temp_meas_c[k]),
            ambient_temp_c=ambient_temp_c,
        )

        rec_charge[k] = chg_out.recommended_max_charge_a
        is_alarm = mon_out.hard_limit_violation or diag_out.fault_warning
        alarm_active[k] = is_alarm
        if is_alarm and first_alarm is None:
            first_alarm = t_s

        if k % sample_stride_s == 0 or (is_alarm and (k == 0 or not alarm_active[k - 1])):
            snapshots.append(
                AgentStepSnapshot(
                    time_s=t_s,
                    monitoring=mon_out,
                    twin=TwinEstimationOutput(
                        soc_pct=float(ekf.soc_est[k] * 100.0),
                        v1_v=float(ekf.v1_est_v[k]),
                        r0_mohm=float(ekf.r0_est_ohm[k] * 1000.0),
                        temp_twin_c=float(ekf.temp_twin_c[k]),
                        innovation_mv=float(ekf.innovation_v[k] * 1000.0),
                    ),
                    diagnosis=diag_out,
                    health=hlth_out,
                    charging=chg_out,
                )
            )

    return AgentWorkflowResult(
        snapshots=snapshots,
        time_s=sim.time_s,
        voltage_meas_v=sim.voltage_meas_v,
        current_meas_a=sim.current_meas_a,
        temp_meas_c=sim.temp_meas_c,
        soc_true_pct=sim.soc_true * 100.0,
        soc_twin_pct=ekf.soc_est * 100.0,
        r0_twin_mohm=ekf.r0_est_ohm * 1000.0,
        temp_twin_c=ekf.temp_twin_c,
        temp_res_c=temp_res,
        volt_res_mv=volt_res_mv,
        recommended_charge_a=rec_charge,
        alarm_active=alarm_active,
        first_alarm_s=first_alarm,
    )
