"""FastAPI server for Implementation 3: Production Real-Data EV BMS Digital Twin."""

from __future__ import annotations

import csv
import io
import pathlib
import sys
from functools import lru_cache
from typing import Literal

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from engine.cell_2rc import dry_test_on_real_waveform
from engine.pack_supervisor import (
    BalanceMode,
    PackFaultType,
    load_ev_catalog,
    simulate_ev_pack_drive,
)
from engine.real_ml_trainer import (
    classify_residuals_with_model,
    load_nasa_data,
    train_and_dry_test_real_nasa,
    train_fault_classifier,
)

STATIC_DIR = pathlib.Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Production EV BMS Digital Twin · Real NASA & EPA Studio",
    version="3.0.0",
    description="2-RC Arrhenius + Hysteresis Pack Twin with Real NASA PCoE Dry-Testing & Fault Classification.",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class PackDriveRequest(BaseModel):
    vehicle_key: str = "Tesla_2022_Model3_LongRangeAWD"
    cycle_key: str = "US06"
    ambient_temp_c: float = Field(default=25.0, ge=-15.0, le=48.0)
    road_grade_pct: float = Field(default=0.0, ge=-8.0, le=10.0)
    initial_soc_pct: float = Field(default=82.0, ge=25.0, le=98.0)
    estimator_start_soc_pct: float = Field(default=68.0, ge=20.0, le=98.0)
    balance_mode: BalanceMode = "active"
    fault_type: PackFaultType = "none"
    fault_onset_s: int = Field(default=250, ge=60, le=1200)
    seed: int = Field(default=42, ge=1, le=9999)


class NasaDryTestRequest(BaseModel):
    cell_id: Literal["B0005", "B0006", "B0007"] = "B0005"
    cycle: str = "1"
    mode: Literal["discharge", "charge"] = "discharge"
    wrong_initial_soc_pct: float = Field(default=72.0, ge=20.0, le=98.0)


class RealMLTrainRequest(BaseModel):
    train_cells: list[Literal["B0005", "B0006", "B0007"]] = ["B0005", "B0007"]
    test_cell: Literal["B0005", "B0006", "B0007"] = "B0006"
    cutoff_cycle: int = Field(default=80, ge=30, le=140)
    eol_soh_pct: float = Field(default=75.0, ge=65.0, le=88.0)
    selected_model: str | None = None


class ClassifySignatureRequest(BaseModel):
    temp_res_c: float = 0.2
    d_temp_res_dt: float = 0.0
    volt_innov_mv: float = 2.0
    soc_div_pct: float = 0.2
    r0_ratio: float = 1.0
    v_spread_mv: float = 12.0


@lru_cache(maxsize=4)
def _cached_nasa_ml(
    train_cells: tuple[str, ...],
    test_cell: str,
    cutoff_cycle: int,
    eol_soh_pct: float,
    selected_model: str | None,
):
    return train_and_dry_test_real_nasa(
        train_cells=train_cells,
        test_cell=test_cell,
        cutoff_cycle=cutoff_cycle,
        eol_soh_pct=eol_soh_pct,
        selected_model=selected_model,
    )


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/catalog")
def get_catalog() -> dict:
    ev = load_ev_catalog()
    nasa = load_nasa_data()
    replay_cycles = sorted(
        [int(k) for k in nasa["cells"]["B0005"]["waveforms"].keys()]
    )
    return {
        "vehicles": ev["vehicles"],
        "drive_cycles": {
            k: {"name": v["name"], "source": v["source"], "duration_s": len(v["samples"]) - 1}
            for k, v in ev["drive_cycles"].items()
        },
        "nasa_cells": {
            cid: {"n_cycles": cdata["n_cycles"], "rated_capacity_ah": cdata["rated_capacity_ah"]}
            for cid, cdata in nasa["cells"].items()
        },
        "replay_cycles": [str(c) for c in replay_cycles],
    }


@app.post("/api/pack-drive")
def run_pack_drive(req: PackDriveRequest) -> dict:
    res = simulate_ev_pack_drive(
        vehicle_key=req.vehicle_key,
        cycle_key=req.cycle_key,
        ambient_temp_c=req.ambient_temp_c,
        road_grade_pct=req.road_grade_pct,
        initial_soc_pct=req.initial_soc_pct,
        estimator_start_soc_pct=req.estimator_start_soc_pct,
        balance_mode=req.balance_mode,
        fault_type=req.fault_type,
        fault_onset_s=req.fault_onset_s,
        seed=req.seed,
    )
    # Classify the final post-fault / steady-state signature with the multi-class fault classifier
    pts = res.series
    tail = pts[-1]
    prev = pts[max(0, len(pts) - 8)]
    dt_min = max(0.05, (tail["t_s"] - prev["t_s"]) / 60.0)
    d_temp_res = (tail["temp_res_c"] - prev["temp_res_c"]) / dt_min
    r0_ratio = tail["r0_ref_mohm"] / max(1.0, res.summary["true_r0_ref_mohm"])
    clf_out = classify_residuals_with_model(
        temp_res_c=tail["temp_res_c"],
        d_temp_res_dt=d_temp_res,
        volt_innov_mv=tail["volt_innov_mv"],
        soc_div_pct=tail["soc_div_pct"],
        r0_ratio=r0_ratio,
        v_spread_mv=tail["v_spread_mv"],
    )
    return {
        "summary": res.summary,
        "classifier_diagnosis": clf_out,
        "series": res.series,
    }


@app.post("/api/nasa-dry-test")
def run_nasa_dry_test(req: NasaDryTestRequest) -> dict:
    nasa = load_nasa_data()
    cell_data = nasa["cells"].get(req.cell_id)
    if not cell_data or req.cycle not in cell_data["waveforms"]:
        raise HTTPException(status_code=404, detail="Requested NASA cell or cycle waveform not found")
    wf = cell_data["waveforms"][req.cycle]
    result = dry_test_on_real_waveform(
        waveform=wf[req.mode],
        capacity_ah=wf["capacity_ah"],
        mode=req.mode,
        wrong_initial_soc=req.wrong_initial_soc_pct / 100.0,
        ambient_temp_c=24.0,
    )
    return {
        "cell_id": req.cell_id,
        "cycle": req.cycle,
        "mode": req.mode,
        "cycle_soh_pct": wf["soh_pct"],
        "cycle_capacity_ah": wf["capacity_ah"],
        **result,
    }


@app.post("/api/upload-dry-test")
async def upload_csv_dry_test(
    file: UploadFile = File(...),
    capacity_ah: float = Form(2.0),
    mode: Literal["discharge", "charge"] = Form("discharge"),
    wrong_initial_soc_pct: float = Form(72.0),
) -> dict:
    """Dry-test the 2-RC Adaptive EKF directly on a user-uploaded real CSV telemetry file."""
    raw = (await file.read()).decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(raw))
    if not reader.fieldnames:
        raise HTTPException(status_code=400, detail="CSV file is empty or missing headers")

    cols = {c.strip().lower(): c for c in reader.fieldnames}
    required = ["time", "voltage", "current", "temperature"]
    resolved = {}
    for req_col in required:
        match = next((orig for low, orig in cols.items() if req_col in low), None)
        if not match:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required column matching '{req_col}'. Found: {reader.fieldnames}",
            )
        resolved[req_col] = match

    t_l, v_l, i_l, temp_l = [], [], [], []
    for row in reader:
        try:
            v_val = float(row[resolved["voltage"]])
            if not (2.0 <= v_val <= 4.35):
                continue
            t_l.append(float(row[resolved["time"]]))
            v_l.append(v_val)
            i_l.append(float(row[resolved["current"]]))
            temp_l.append(float(row[resolved["temperature"]]))
        except (ValueError, TypeError):
            continue

    if len(t_l) < 15:
        raise HTTPException(status_code=400, detail="Need at least 15 valid telemetry rows (2.0–4.35 V)")

    t_arr = np.asarray(t_l, dtype=float)
    i_arr = np.asarray(i_l, dtype=float)
    if len(t_arr) > 220:
        idx = np.linspace(0, len(t_arr) - 1, 220, dtype=int)
        t_ds = t_arr[idx]
        v_ds = np.asarray(v_l, dtype=float)[idx]
        i_ds = i_arr[idx]
        temp_ds = np.asarray(temp_l, dtype=float)[idx]
    else:
        t_ds, v_ds, i_ds, temp_ds = t_arr, np.asarray(v_l), i_arr, np.asarray(temp_l)

    # Integrate cumulative Ah for reference SOC
    cum_ah = np.zeros_like(t_ds)
    if len(t_ds) > 1:
        dt = np.diff(t_ds)
        cum_ah[1:] = np.cumsum(-0.5 * (i_ds[:-1] + i_ds[1:]) * dt) / 3600.0

    wf = {
        "time_s": t_ds.tolist(),
        "voltage_v": v_ds.tolist(),
        "current_a": i_ds.tolist(),
        "temp_c": temp_ds.tolist(),
        "cum_ah": cum_ah.tolist(),
    }
    res = dry_test_on_real_waveform(
        waveform=wf,
        capacity_ah=capacity_ah,
        mode=mode,
        wrong_initial_soc=wrong_initial_soc_pct / 100.0,
        ambient_temp_c=float(temp_ds[0]),
    )
    return {
        "filename": file.filename,
        "rows_parsed": len(t_l),
        "mode": mode,
        **res,
    }


@app.post("/api/real-ml")
def run_real_ml(req: RealMLTrainRequest) -> dict:
    if not req.train_cells:
        raise HTTPException(status_code=400, detail="Select at least one training cell")
    res = _cached_nasa_ml(
        tuple(sorted(req.train_cells)),
        req.test_cell,
        req.cutoff_cycle,
        req.eol_soh_pct,
        req.selected_model,
    )
    return {
        "train_cells": res.train_cells,
        "test_cell": res.test_cell,
        "best_model": res.best_model,
        "metrics": res.metrics,
        "predictions_series": res.predictions_series,
        "rul_forecast": res.rul_forecast,
        "all_cell_curves": res.all_cell_curves,
    }


@app.get("/api/fault-classifier")
def get_fault_classifier_benchmark() -> dict:
    bench = train_fault_classifier()
    return {
        "accuracy": bench.accuracy,
        "macro_f1": bench.macro_f1,
        "classes": bench.classes,
        "confusion_matrix": bench.confusion_matrix,
        "feature_importances": bench.feature_importances,
    }


@app.post("/api/fault-classifier/predict")
def predict_fault_signature(req: ClassifySignatureRequest) -> dict:
    return classify_residuals_with_model(
        temp_res_c=req.temp_res_c,
        d_temp_res_dt=req.d_temp_res_dt,
        volt_innov_mv=req.volt_innov_mv,
        soc_div_pct=req.soc_div_pct,
        r0_ratio=req.r0_ratio,
        v_spread_mv=req.v_spread_mv,
    )
