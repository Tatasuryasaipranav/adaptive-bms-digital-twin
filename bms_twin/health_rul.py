"""AI State-of-Health (SOH) estimation and Remaining Useful Life (RUL) forecasting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .models import CellParameters, OCVModel


FEATURE_COLUMNS = [
    "time_390_400_s",
    "time_400_415_s",
    "r_step_ohm",
    "temp_rise_c",
    "ambient_temp_c",
]


@dataclass
class AgeingDataset:
    """Synthetic ageing dataset covering 80 cells over 800 cycles (pure NumPy, zero pandas overhead)."""

    n_total_samples: int
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    test_cell_id: np.ndarray
    test_cycle: np.ndarray
    cell_meta: dict[int, dict[str, float | int | str]]

    def eligible_test_cells(self) -> list[int]:
        """Return test cell IDs whose true 85% EOL lies in (400, 800] cycles."""
        eligible = [
            int(cid)
            for cid, meta in self.cell_meta.items()
            if meta["split"] == "test" and 400.0 < float(meta["true_eol_cycle"]) <= 800.0
        ]
        if eligible:
            return sorted(eligible)
        return sorted({int(c) for c in self.test_cell_id.tolist()})

    def test_sample_rows(self, limit: int = 50) -> list[dict[str, float | int]]:
        """Return sample test rows as dictionaries for tabular display."""
        count = min(limit, len(self.y_test))
        rows: list[dict[str, float | int]] = []
        for idx in range(count):
            row: dict[str, float | int] = {
                "cell_id": int(self.test_cell_id[idx]),
                "cycle": int(self.test_cycle[idx]),
                "soh_true_pct": float(self.y_test[idx]),
            }
            for f_idx, col in enumerate(FEATURE_COLUMNS):
                row[col] = float(self.x_test[idx, f_idx])
            rows.append(row)
        return rows


@dataclass
class SOHModelMetric:
    """Performance metrics on the 20 unseen test cells (Table 4.2)."""

    model_name: str
    mae: float
    rmse: float
    r2: float


@dataclass
class SOHBenchmarkResult:
    """Trained models and unseen-cell evaluation metrics."""

    metrics: list[SOHModelMetric]
    best_model_name: str
    test_predictions: dict[str, np.ndarray]
    test_true_soh: np.ndarray
    trained_models: dict[str, object]


@dataclass
class RULForecastResult:
    """RUL curve fit result for one cell at a given cycle cutoff."""

    cell_id: int
    cutoff_cycle: int
    cycles_obs: np.ndarray
    soh_obs: np.ndarray
    cycles_grid: np.ndarray
    soh_true_curve: np.ndarray
    soh_fit_curve: np.ndarray
    true_eol_cycle: float | None
    forecast_eol_cycle: float | None
    abs_error_cycles: float | None
    alpha_fit: float
    beta_fit: float


@dataclass
class RULBenchmarkRow:
    """Aggregated RUL forecast errors at cycle 200, 300, 400 (Table 4.3)."""

    data_used_up_to_cycle: int
    mean_abs_error_cycles: float
    median_abs_error_cycles: float
    n_cells_evaluated: int


def soh_degradation_law(n: np.ndarray | float, alpha: float, beta: float) -> np.ndarray | float:
    """Empirical degradation law from Eq. (3.8): SOH(n) = 100 * [1 - alpha * (n / 500)^beta]."""
    n_arr = np.asarray(n, dtype=float)
    return 100.0 * (1.0 - alpha * np.power(np.maximum(n_arr, 0.0) / 500.0, beta))


def true_eol_from_params(alpha: float, beta: float, eol_soh: float = 85.0) -> float:
    """Exact cycle number where SOH(n) reaches eol_soh (85%)."""
    ratio = (1.0 - eol_soh / 100.0) / alpha
    if ratio <= 0.0:
        return float("inf")
    return float(500.0 * (ratio ** (1.0 / beta)))


def extract_partial_charge_features(
    q_present_ah: float,
    r0_ohm: float,
    r1_ohm: float,
    c1_f: float,
    c_th_j_per_k: float,
    ha_w_per_k: float,
    ambient_temp_c: float,
    ocv_model: OCVModel | None = None,
    rng: np.random.Generator | None = None,
    charge_current_a: float = 2.5,
    start_soc: float = 0.20,
) -> dict[str, float]:
    """Simulate a 2.5 A CC partial charge from 20% SOC and extract the 5 ML features (Section 3.1)."""
    ocv_model = ocv_model or OCVModel()
    rng = rng or np.random.default_rng(0)

    dt = 5.0
    i_chg = -abs(charge_current_a)
    soc = float(start_soc)
    v1 = 0.0
    temp = float(ambient_temp_c)
    a_rc = float(np.exp(-dt / (r1_ohm * c1_f)))
    q_as = 3600.0 * q_present_ah
    ocv_scalar = ocv_model.ocv_scalar

    v_rest = ocv_scalar(soc)
    v_step = v_rest - v1 - r0_ohm * i_chg + float(rng.normal(0.0, 0.0025))
    r_step_ohm = (v_step - v_rest) / abs(i_chg)

    t_s = 0.0
    v_prev = v_step
    t_390 = None
    t_400 = None
    t_415 = None

    max_steps = int(5000 / dt)
    for _ in range(max_steps):
        soc = soc - (i_chg * dt) / q_as
        if soc > 1.0:
            soc = 1.0
        v1 = a_rc * v1 + r1_ohm * (1.0 - a_rc) * i_chg
        v_term = ocv_scalar(soc) - v1 - r0_ohm * i_chg

        heat_gen = (i_chg * i_chg) * r0_ohm + (v1 * v1) / r1_ohm
        temp = temp + ((heat_gen - ha_w_per_k * (temp - ambient_temp_c)) / c_th_j_per_k) * dt
        t_prev = t_s
        t_s += dt

        if t_390 is None and v_term >= 3.90:
            frac = (3.90 - v_prev) / max(1e-9, v_term - v_prev)
            t_390 = t_prev + dt * max(0.0, min(1.0, frac))
        if t_400 is None and v_term >= 4.00:
            frac = (4.00 - v_prev) / max(1e-9, v_term - v_prev)
            t_400 = t_prev + dt * max(0.0, min(1.0, frac))
        if t_415 is None and v_term >= 4.15:
            frac = (4.15 - v_prev) / max(1e-9, v_term - v_prev)
            t_415 = t_prev + dt * max(0.0, min(1.0, frac))
            break
        v_prev = v_term
        if soc >= 0.995:
            break

    t_390_val = t_390 if t_390 is not None else t_s
    t_400_val = t_400 if t_400 is not None else t_s
    t_415_val = t_415 if t_415 is not None else t_s

    time_390_400 = max(1.0, (t_400_val - t_390_val) + float(rng.normal(0.0, 2.5)))
    time_400_415 = max(1.0, (t_415_val - t_400_val) + float(rng.normal(0.0, 3.0)))
    temp_rise = max(0.05, (temp - ambient_temp_c) + float(rng.normal(0.0, 0.12)))

    return {
        "time_390_400_s": float(time_390_400),
        "time_400_415_s": float(time_400_415),
        "r_step_ohm": float(max(0.01, r_step_ohm)),
        "temp_rise_c": float(temp_rise),
        "ambient_temp_c": float(ambient_temp_c),
    }


def generate_ageing_dataset(
    n_cells: int = 80,
    train_cells: int = 60,
    max_cycles: int = 800,
    cycle_step: int = 10,
    seed: int = 42,
) -> AgeingDataset:
    """Generate the 80-cell synthetic ageing dataset (6,480 charging samples, Section 3.3)."""
    rng = np.random.default_rng(seed)
    nominal = CellParameters()
    ocv_model = OCVModel(nominal.ocv_min_v, nominal.ocv_max_v)

    cycles = np.arange(0, max_cycles + 1, cycle_step, dtype=int)
    x_train_list: list[list[float]] = []
    y_train_list: list[float] = []
    x_test_list: list[list[float]] = []
    y_test_list: list[float] = []
    test_cell_ids: list[int] = []
    test_cycles: list[int] = []
    cell_meta: dict[int, dict[str, float | int | str]] = {}

    for cell_id in range(n_cells):
        alpha = float(rng.uniform(0.10, 0.22))
        beta = float(rng.uniform(0.65, 1.15))
        r0_base = nominal.r0_ohm * float(rng.uniform(0.95, 1.05))
        r1_base = nominal.r1_ohm * float(rng.uniform(0.95, 1.05))
        c1_base = nominal.c1_f * float(rng.uniform(0.95, 1.05))
        r_growth_gain = float(rng.uniform(1.8, 2.6))
        split = "train" if cell_id < train_cells else "test"
        eol_true = true_eol_from_params(alpha, beta, eol_soh=85.0)

        cell_meta[cell_id] = {
            "cell_id": cell_id,
            "split": split,
            "alpha": alpha,
            "beta": beta,
            "true_eol_cycle": eol_true,
        }

        for cyc in cycles:
            soh_true = float(np.clip(float(soh_degradation_law(cyc, alpha, beta)), 55.0, 100.0))
            q_present = nominal.q_ah * (soh_true / 100.0)
            fade_frac = max(0.0, 1.0 - soh_true / 100.0)
            r0_curr = r0_base * (1.0 + r_growth_gain * fade_frac)
            ambient = float(rng.uniform(20.0, 35.0))

            feats = extract_partial_charge_features(
                q_present_ah=q_present,
                r0_ohm=r0_curr,
                r1_ohm=r1_base,
                c1_f=c1_base,
                c_th_j_per_k=nominal.c_th_j_per_k,
                ha_w_per_k=nominal.ha_w_per_k,
                ambient_temp_c=ambient,
                ocv_model=ocv_model,
                rng=rng,
            )
            vec = [feats[c] for c in FEATURE_COLUMNS]

            if split == "train":
                x_train_list.append(vec)
                y_train_list.append(soh_true)
            else:
                x_test_list.append(vec)
                y_test_list.append(soh_true)
                test_cell_ids.append(cell_id)
                test_cycles.append(int(cyc))

    return AgeingDataset(
        n_total_samples=len(y_train_list) + len(y_test_list),
        x_train=np.asarray(x_train_list, dtype=float),
        y_train=np.asarray(y_train_list, dtype=float),
        x_test=np.asarray(x_test_list, dtype=float),
        y_test=np.asarray(y_test_list, dtype=float),
        test_cell_id=np.asarray(test_cell_ids, dtype=int),
        test_cycle=np.asarray(test_cycles, dtype=int),
        cell_meta=cell_meta,
    )


def train_and_evaluate_soh_models(
    dataset: AgeingDataset,
    seed: int = 42,
) -> SOHBenchmarkResult:
    """Train Linear Regression, Random Forest, and MLP on 60 cells and evaluate on 20 unseen cells."""
    x_train = dataset.x_train
    y_train = dataset.y_train
    x_test = dataset.x_test
    y_test = dataset.y_test

    models: dict[str, object] = {
        "Linear regression": Pipeline(
            [("scaler", StandardScaler()), ("model", LinearRegression())]
        ),
        "Random forest": RandomForestRegressor(
            n_estimators=60, max_depth=14, min_samples_leaf=3, random_state=seed, n_jobs=1
        ),
        "Neural network (MLP)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPRegressor(
                        hidden_layer_sizes=(64, 32),
                        max_iter=400,
                        random_state=seed,
                        early_stopping=True,
                    ),
                ),
            ]
        ),
    }

    metrics: list[SOHModelMetric] = []
    predictions: dict[str, np.ndarray] = {}

    for name, est in models.items():
        est.fit(x_train, y_train)
        y_pred = est.predict(x_test)
        predictions[name] = y_pred
        metrics.append(
            SOHModelMetric(
                model_name=name,
                mae=float(mean_absolute_error(y_test, y_pred)),
                rmse=float(root_mean_squared_error(y_test, y_pred)),
                r2=float(r2_score(y_test, y_pred)),
            )
        )

    best = min(metrics, key=lambda m: m.rmse)
    return SOHBenchmarkResult(
        metrics=metrics,
        best_model_name=best.model_name,
        test_predictions=predictions,
        test_true_soh=y_test,
        trained_models=models,
    )


def forecast_rul(
    dataset: AgeingDataset,
    soh_benchmark: SOHBenchmarkResult,
    cell_id: int,
    cutoff_cycle: int = 300,
    model_name: str | None = None,
    eol_soh: float = 85.0,
) -> RULForecastResult:
    """Fit Eq. (3.8) to estimated SOH up to cutoff_cycle and forecast 85% SOH EOL."""
    model_key = model_name or soh_benchmark.best_model_name
    preds = soh_benchmark.test_predictions[model_key]

    mask = (dataset.test_cell_id == cell_id) & (dataset.test_cycle <= cutoff_cycle)
    cycles_obs = dataset.test_cycle[mask].astype(float)
    soh_obs = preds[mask].astype(float)
    order = np.argsort(cycles_obs)
    cycles_obs = cycles_obs[order]
    soh_obs = soh_obs[order]

    meta = dataset.cell_meta[cell_id]
    alpha_true = float(meta["alpha"])
    beta_true = float(meta["beta"])
    true_eol_raw = float(meta["true_eol_cycle"])
    true_eol = true_eol_raw if 0.0 < true_eol_raw <= 1200.0 else None

    try:
        popt, _ = curve_fit(
            soh_degradation_law,
            cycles_obs,
            soh_obs,
            p0=[0.15, 0.90],
            bounds=([0.02, 0.30], [0.50, 2.00]),
            maxfev=5000,
        )
        alpha_fit, beta_fit = float(popt[0]), float(popt[1])
    except RuntimeError:
        alpha_fit, beta_fit = 0.15, 0.90

    forecast_eol_raw = true_eol_from_params(alpha_fit, beta_fit, eol_soh=eol_soh)
    forecast_eol = forecast_eol_raw if 0.0 < forecast_eol_raw <= 1500.0 else None

    abs_err = (
        abs(forecast_eol - true_eol)
        if (forecast_eol is not None and true_eol is not None)
        else None
    )

    cycles_grid = np.linspace(0.0, 800.0, 161)
    soh_true_curve = np.asarray(soh_degradation_law(cycles_grid, alpha_true, beta_true), dtype=float)
    soh_fit_curve = np.asarray(soh_degradation_law(cycles_grid, alpha_fit, beta_fit), dtype=float)

    return RULForecastResult(
        cell_id=cell_id,
        cutoff_cycle=cutoff_cycle,
        cycles_obs=cycles_obs,
        soh_obs=soh_obs,
        cycles_grid=cycles_grid,
        soh_true_curve=soh_true_curve,
        soh_fit_curve=soh_fit_curve,
        true_eol_cycle=true_eol,
        forecast_eol_cycle=forecast_eol,
        abs_error_cycles=abs_err,
        alpha_fit=alpha_fit,
        beta_fit=beta_fit,
    )


def evaluate_rul_benchmark(
    dataset: AgeingDataset,
    soh_benchmark: SOHBenchmarkResult,
    cutoffs: tuple[int, ...] = (200, 300, 400),
    model_name: str | None = None,
) -> list[RULBenchmarkRow]:
    """Evaluate RUL forecast error across test cells with EOL in (400, 800] (Table 4.3)."""
    cell_ids = dataset.eligible_test_cells()
    rows: list[RULBenchmarkRow] = []
    for cutoff in cutoffs:
        errs = []
        for cid in cell_ids:
            res = forecast_rul(dataset, soh_benchmark, cell_id=cid, cutoff_cycle=cutoff, model_name=model_name)
            if res.abs_error_cycles is not None:
                errs.append(res.abs_error_cycles)
        rows.append(
            RULBenchmarkRow(
                data_used_up_to_cycle=cutoff,
                mean_abs_error_cycles=float(np.mean(errs)) if errs else float("nan"),
                median_abs_error_cycles=float(np.median(errs)) if errs else float("nan"),
                n_cells_evaluated=len(errs),
            )
        )
    return rows
