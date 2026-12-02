"""Real NASA PCoE ML SOH/RUL trainer and Multi-Class Fault Signature Classifier."""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import curve_fit
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NASA_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "nasa_pcoe_data.json"

REAL_SOH_FEATURES = [
    "t_385_400_s",
    "t_400_415_s",
    "cc_duration_s",
    "cv_duration_s",
    "r0_mohm",
    "temp_peak_c",
    "cc_dv_dt_v_per_min",
]

FAULT_CLASSES = [
    "Nominal",
    "Internal Short Circuit",
    "Thermal Cooling Failure",
    "Voltage Sensor Bias",
    "Current Sensor Drift",
    "Weak Cell Imbalance",
]


@lru_cache(maxsize=2)
def load_nasa_data() -> dict:
    return json.loads(NASA_PATH.read_text(encoding="utf-8"))


def _nasa_degradation_curve(n: np.ndarray | float, c0: float, alpha: float, beta: float) -> np.ndarray | float:
    n_arr = np.asarray(n, dtype=float)
    return c0 - alpha * np.power(np.maximum(n_arr, 0.0) / 100.0, beta)


@dataclass
class RealSOHRULResult:
    train_cells: list[str]
    test_cell: str
    best_model: str
    metrics: list[dict]
    predictions_series: list[dict]
    rul_forecast: dict
    all_cell_curves: dict[str, list[dict]]


def train_and_dry_test_real_nasa(
    train_cells: tuple[str, ...] = ("B0005", "B0007"),
    test_cell: str = "B0006",
    cutoff_cycle: int = 80,
    eol_soh_pct: float = 75.0,
    selected_model: str | None = None,
    seed: int = 42,
) -> RealSOHRULResult:
    """Train SOH estimators on real NASA PCoE cell(s) and dry-test on an unseen real NASA cell."""
    nasa = load_nasa_data()["cells"]

    # Exclude cycle 1 (initial partial top-up from 3.87V) for consistent CC-CV feature extraction
    x_tr, y_tr = [], []
    for cid in train_cells:
        for row in nasa[cid]["cycles"]:
            if row["cycle"] < 2:
                continue
            x_tr.append([float(row[f]) for f in REAL_SOH_FEATURES])
            y_tr.append(float(row["soh_pct"]))

    test_rows = [r for r in nasa[test_cell]["cycles"] if r["cycle"] >= 2]
    x_te = np.asarray([[float(r[f]) for f in REAL_SOH_FEATURES] for r in test_rows], dtype=float)
    y_te = np.asarray([float(r["soh_pct"]) for r in test_rows], dtype=float)
    cyc_te = np.asarray([int(r["cycle"]) for r in test_rows], dtype=int)

    x_tr_arr = np.asarray(x_tr, dtype=float)
    y_tr_arr = np.asarray(y_tr, dtype=float)

    models = {
        "Ridge regression": Pipeline([("scaler", StandardScaler()), ("m", Ridge(alpha=5.0))]),
        "Random forest": RandomForestRegressor(n_estimators=120, max_depth=10, min_samples_leaf=2, random_state=seed),
        "Extra trees": ExtraTreesRegressor(n_estimators=140, max_depth=10, min_samples_leaf=2, random_state=seed),
        "Gradient boosting": GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.06, max_depth=3, random_state=seed
        ),
    }

    metrics = []
    preds_map: dict[str, np.ndarray] = {}
    for name, est in models.items():
        est.fit(x_tr_arr, y_tr_arr)
        pred = np.clip(est.predict(x_te), 40.0, 110.0)
        preds_map[name] = pred
        metrics.append(
            {
                "model": name,
                "mae": round(float(mean_absolute_error(y_te, pred)), 2),
                "rmse": round(float(root_mean_squared_error(y_te, pred)), 2),
                "r2": round(float(r2_score(y_te, pred)), 4),
            }
        )

    best = min(metrics, key=lambda m: m["rmse"])["model"]
    active_model = selected_model if selected_model in preds_map else best
    y_pred_active = preds_map[active_model]

    # True EOL cycle on the real unseen cell (first cycle <= eol_soh_pct)
    eol_hits = np.flatnonzero(y_te <= eol_soh_pct)
    true_eol = int(cyc_te[eol_hits[0]]) if len(eol_hits) > 0 else None

    # RUL curve fit using estimated SOH available up to cutoff_cycle
    obs_mask = cyc_te <= cutoff_cycle
    c_obs = cyc_te[obs_mask].astype(float)
    s_obs = y_pred_active[obs_mask].astype(float)

    try:
        popt, _ = curve_fit(
            _nasa_degradation_curve,
            c_obs,
            s_obs,
            p0=[float(s_obs[0]), 16.0, 1.15],
            bounds=([75.0, 1.0, 0.4], [110.0, 60.0, 2.5]),
            maxfev=5000,
        )
        c0_f, a_f, b_f = [float(v) for v in popt]
    except RuntimeError:
        c0_f, a_f, b_f = float(s_obs[0]), 16.0, 1.1

    grid = np.arange(2, 181, 2, dtype=float)
    fit_curve = _nasa_degradation_curve(grid, c0_f, a_f, b_f)
    fit_hits = np.flatnonzero(fit_curve <= eol_soh_pct)
    pred_eol = int(grid[fit_hits[0]]) if len(fit_hits) > 0 else None

    all_curves = {}
    for cid in ("B0005", "B0006", "B0007"):
        all_curves[cid] = [
            {"cycle": r["cycle"], "soh_pct": r["soh_pct"], "r0_mohm": r["r0_mohm"]}
            for r in nasa[cid]["cycles"]
        ]

    return RealSOHRULResult(
        train_cells=list(train_cells),
        test_cell=test_cell,
        best_model=best,
        metrics=metrics,
        predictions_series=[
            {
                "cycle": int(cyc_te[i]),
                "true_soh": round(float(y_te[i]), 2),
                "pred_soh": round(float(y_pred_active[i]), 2),
                "r0_mohm": round(float(test_rows[i]["r0_mohm"]), 2),
            }
            for i in range(len(cyc_te))
        ],
        rul_forecast={
            "cutoff_cycle": cutoff_cycle,
            "eol_threshold_pct": eol_soh_pct,
            "true_eol_cycle": true_eol,
            "forecast_eol_cycle": pred_eol,
            "abs_error_cycles": abs(pred_eol - true_eol) if (pred_eol is not None and true_eol is not None) else None,
            "curve": [
                {"cycle": int(grid[i]), "fit_soh": round(float(fit_curve[i]), 2)}
                for i in range(len(grid))
            ],
        },
        all_cell_curves=all_curves,
    )


@dataclass
class FaultClassifierBenchmark:
    model: RandomForestClassifier
    accuracy: float
    macro_f1: float
    confusion_matrix: list[list[int]]
    classes: list[str]
    feature_importances: dict[str, float]


@lru_cache(maxsize=2)
def train_fault_classifier(seed: int = 42) -> FaultClassifierBenchmark:
    """Train a 6-class fault signature classifier on residual vectors (Chapter 5.2)."""
    rng = np.random.default_rng(seed)

    # Generate balanced train/test signature samples grounded in physical residual behavior
    # Features: [temp_res_c, d_temp_res_dt_c_min, volt_innov_mv, soc_div_pct, r0_ratio, v_spread_mv]
    def _sample_class(cls_idx: int, n: int) -> np.ndarray:
        if cls_idx == 0:  # Nominal
            return np.column_stack([
                rng.uniform(0.02, 0.35, n),
                rng.uniform(-0.08, 0.08, n),
                rng.uniform(0.5, 4.2, n),
                rng.uniform(0.05, 0.60, n),
                rng.uniform(0.88, 1.15, n),
                rng.uniform(4.0, 22.0, n),
            ])
        if cls_idx == 1:  # Internal Short Circuit (high temp rise + dT/dt + high cell spread + moderate V drop)
            return np.column_stack([
                rng.uniform(0.80, 7.50, n),
                rng.uniform(0.25, 2.20, n),
                rng.uniform(3.0, 14.0, n),
                rng.uniform(0.40, 2.50, n),
                rng.uniform(0.95, 1.25, n),
                rng.uniform(28.0, 110.0, n),
            ])
        if cls_idx == 2:  # Thermal Cooling Failure (steady temp rise, low voltage innov, normal cell spread)
            return np.column_stack([
                rng.uniform(0.65, 5.50, n),
                rng.uniform(0.10, 0.85, n),
                rng.uniform(0.8, 4.5, n),
                rng.uniform(0.05, 0.65, n),
                rng.uniform(0.90, 1.12, n),
                rng.uniform(5.0, 25.0, n),
            ])
        if cls_idx == 3:  # Voltage Sensor Bias (high voltage innov, normal temp, high cell spread)
            return np.column_stack([
                rng.uniform(0.02, 0.38, n),
                rng.uniform(-0.06, 0.06, n),
                rng.uniform(12.0, 68.0, n),
                rng.uniform(0.20, 1.40, n),
                rng.uniform(1.05, 1.65, n),
                rng.uniform(45.0, 95.0, n),
            ])
        if cls_idx == 4:  # Current Sensor Drift (normal temp, low/moderate innov, large SOC divergence)
            return np.column_stack([
                rng.uniform(0.03, 0.42, n),
                rng.uniform(-0.06, 0.08, n),
                rng.uniform(1.5, 8.5, n),
                rng.uniform(1.10, 6.50, n),
                rng.uniform(0.92, 1.22, n),
                rng.uniform(5.0, 24.0, n),
            ])
        # Weak Cell Imbalance (large cell voltage spread + elevated R0 ratio, modest temp residual)
        return np.column_stack([
            rng.uniform(0.15, 1.10, n),
            rng.uniform(0.0, 0.25, n),
            rng.uniform(4.0, 24.0, n),
            rng.uniform(0.30, 2.20, n),
            rng.uniform(1.38, 2.15, n),
            rng.uniform(35.0, 145.0, n),
        ])

    x_tr_l, y_tr_l, x_te_l, y_te_l = [], [], [], []
    for c_idx in range(len(FAULT_CLASSES)):
        x_tr_l.append(_sample_class(c_idx, 220))
        y_tr_l.append(np.full(220, c_idx, dtype=int))
        x_te_l.append(_sample_class(c_idx, 80))
        y_te_l.append(np.full(80, c_idx, dtype=int))

    x_tr = np.vstack(x_tr_l)
    y_tr = np.concatenate(y_tr_l)
    x_te = np.vstack(x_te_l)
    y_te = np.concatenate(y_te_l)

    clf = RandomForestClassifier(n_estimators=120, max_depth=10, random_state=seed)
    clf.fit(x_tr, y_tr)
    y_pred = clf.predict(x_te)

    feat_names = ["temp_res_c", "d_temp_res_dt", "volt_innov_mv", "soc_div_pct", "r0_ratio", "v_spread_mv"]
    return FaultClassifierBenchmark(
        model=clf,
        accuracy=round(float(accuracy_score(y_te, y_pred)) * 100.0, 2),
        macro_f1=round(float(f1_score(y_te, y_pred, average="macro")) * 100.0, 2),
        confusion_matrix=confusion_matrix(y_te, y_pred).tolist(),
        classes=FAULT_CLASSES,
        feature_importances={
            feat_names[i]: round(float(clf.feature_importances_[i]) * 100.0, 1)
            for i in range(len(feat_names))
        },
    )


def classify_residuals_with_model(
    temp_res_c: float,
    d_temp_res_dt: float,
    volt_innov_mv: float,
    soc_div_pct: float,
    r0_ratio: float,
    v_spread_mv: float,
) -> dict:
    """Classify one live residual vector into fault type, confidence, and severity."""
    bench = train_fault_classifier()
    vec = np.array([[temp_res_c, d_temp_res_dt, volt_innov_mv, soc_div_pct, r0_ratio, v_spread_mv]], dtype=float)
    probs = bench.model.predict_proba(vec)[0]
    best_idx = int(np.argmax(probs))
    label = FAULT_CLASSES[best_idx]
    conf = float(probs[best_idx]) * 100.0

    severity = "Normal"
    if label != "Nominal":
        if temp_res_c > 2.5 or volt_innov_mv > 30.0 or v_spread_mv > 75.0:
            severity = "Critical (Derate 50%)"
        else:
            severity = "Warning (Monitor)"

    return {
        "predicted_class": label,
        "confidence_pct": round(conf, 1),
        "severity": severity,
        "probabilities": {FAULT_CLASSES[i]: round(float(probs[i]) * 100.0, 1) for i in range(len(FAULT_CLASSES))},
    }
