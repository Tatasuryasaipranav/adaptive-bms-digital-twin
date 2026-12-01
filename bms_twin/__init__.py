"""AI-Based Adaptive Battery Management System using Digital Twin Technology."""

from .models import CellParameters, DriveCycleConfig, FaultConfig, OCVModel, SimulatedCell
from .estimators import (
    EKFResult,
    run_adaptive_ekf,
    run_coulomb_counting,
    run_drive_cycle_benchmark,
    run_standard_ekf,
)
from .health_rul import (
    AgeingDataset,
    RULForecastResult,
    SOHBenchmarkResult,
    forecast_rul,
    generate_ageing_dataset,
    train_and_evaluate_soh_models,
)
from .diagnosis import (
    ConditionCheckResult,
    FaultBenchmarkResult,
    FaultDiagnosisResult,
    calibrate_thresholds,
    evaluate_fault_detection_benchmark,
    run_fault_diagnosis,
)
from .charging import (
    ChargingComparisonResult,
    ChargingSimulationResult,
    compare_charging_strategies,
    simulate_adaptive_charging,
    simulate_fixed_cc_cv,
)
from .agents import (
    AgentWorkflowResult,
    ChargingAgent,
    DiagnosisAgent,
    HealthAgent,
    MonitoringAgent,
    TwinEstimationAgent,
    run_agent_workflow,
)

__all__ = [
    "CellParameters",
    "DriveCycleConfig",
    "FaultConfig",
    "OCVModel",
    "SimulatedCell",
    "EKFResult",
    "run_adaptive_ekf",
    "run_coulomb_counting",
    "run_drive_cycle_benchmark",
    "run_standard_ekf",
    "AgeingDataset",
    "RULForecastResult",
    "SOHBenchmarkResult",
    "forecast_rul",
    "generate_ageing_dataset",
    "train_and_evaluate_soh_models",
    "ConditionCheckResult",
    "FaultBenchmarkResult",
    "FaultDiagnosisResult",
    "calibrate_thresholds",
    "evaluate_fault_detection_benchmark",
    "run_fault_diagnosis",
    "ChargingComparisonResult",
    "ChargingSimulationResult",
    "compare_charging_strategies",
    "simulate_adaptive_charging",
    "simulate_fixed_cc_cv",
    "AgentWorkflowResult",
    "ChargingAgent",
    "DiagnosisAgent",
    "HealthAgent",
    "MonitoringAgent",
    "TwinEstimationAgent",
    "run_agent_workflow",
]
