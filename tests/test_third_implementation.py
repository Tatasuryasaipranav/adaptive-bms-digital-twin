"""Tests for Implementation 3: Production Real-Data EV BMS Digital Twin."""

from __future__ import annotations

from fastapi.testclient import TestClient

from third_implementation.engine.cell_2rc import arrhenius_scale
from third_implementation.engine.pack_supervisor import simulate_ev_pack_drive
from third_implementation.server import app


def test_arrhenius_cold_resistance_increases() -> None:
    assert arrhenius_scale(-10.0, 28000.0) > 3.0
    assert abs(arrhenius_scale(25.0, 28000.0) - 1.0) < 1e-6
    assert arrhenius_scale(45.0, 28000.0) < 0.6


def test_real_ev_pack_active_balancing_reduces_spread() -> None:
    res_off = simulate_ev_pack_drive(
        vehicle_key="Tesla_2022_Model3_LongRangeAWD",
        cycle_key="US06",
        balance_mode="off",
        seed=42,
    )
    res_act = simulate_ev_pack_drive(
        vehicle_key="Tesla_2022_Model3_LongRangeAWD",
        cycle_key="US06",
        balance_mode="active",
        seed=42,
    )
    assert res_act.summary["final_soc_spread_pct"] < res_off.summary["final_soc_spread_pct"]
    assert res_act.summary["rmse_ekf_pct"] < 3.0


def test_third_implementation_api_endpoints() -> None:
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Production EV BMS Digital Twin Studio" in r_home.text

    r_cat = client.get("/api/catalog")
    assert r_cat.status_code == 200
    cat = r_cat.json()
    assert "Tesla_2022_Model3_LongRangeAWD" in cat["vehicles"]
    assert "US06" in cat["drive_cycles"]
    assert "B0005" in cat["nasa_cells"]

    r_nom = client.post(
        "/api/pack-drive",
        json={"vehicle_key": "Tesla_2022_Model3_LongRangeAWD", "cycle_key": "US06", "fault_type": "none"},
    )
    assert r_nom.status_code == 200
    assert r_nom.json()["classifier_diagnosis"]["predicted_class"] == "Nominal"

    r_pack = client.post(
        "/api/pack-drive",
        json={"vehicle_key": "Porsche_2020_Taycan4SPlus", "cycle_key": "UDDS", "fault_type": "internal_short"},
    )
    assert r_pack.status_code == 200
    pk = r_pack.json()
    assert pk["classifier_diagnosis"]["predicted_class"] != "Nominal"

    r_dry = client.post(
        "/api/nasa-dry-test",
        json={"cell_id": "B0005", "cycle": "1", "mode": "discharge", "wrong_initial_soc_pct": 72.0},
    )
    assert r_dry.status_code == 200
    dry = r_dry.json()
    assert dry["identified_params"]["ekf_soc_rmse_pct"] < 5.0

    # Test CSV upload dry-test endpoint
    csv_body = "time,voltage,current,temperature\n" + "\n".join(
        f"{k * 10},{4.15 - k * 0.03:.3f},2.0,{24.0 + k * 0.2:.1f}" for k in range(25)
    )
    r_up = client.post(
        "/api/upload-dry-test",
        files={"file": ("sample.csv", csv_body, "text/csv")},
        data={"capacity_ah": "2.0", "mode": "discharge", "wrong_initial_soc_pct": "75"},
    )
    assert r_up.status_code == 200
    assert r_up.json()["rows_parsed"] == 25

    r_ml = client.post(
        "/api/real-ml",
        json={"train_cells": ["B0005", "B0007"], "test_cell": "B0006", "cutoff_cycle": 80, "eol_soh_pct": 75.0},
    )
    assert r_ml.status_code == 200
    ml = r_ml.json()
    best_m = next(m for m in ml["metrics"] if m["model"] == ml["best_model"])
    assert best_m["r2"] > 0.80

    r_clf = client.get("/api/fault-classifier")
    assert r_clf.status_code == 200
    assert r_clf.json()["accuracy"] > 95.0
