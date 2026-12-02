"""Prepare real NASA PCoE battery data (B0005/B0006/B0007) and EPA EV drive schedules."""

from __future__ import annotations

import csv
import io
import json
import pathlib
import urllib.request

import numpy as np
import pandas as pd

RAW_NASA_DIR = pathlib.Path(
    r"C:\Users\Suryasaipranav\.gemini\antigravity\brain\1af24576-b6a0-44a2-af02-ed1baafd9561\scratch\nasa_raw"
)
OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RATED_CAP_AH = 2.0  # Nominal rated capacity of NASA PCoE 18650 LiCoO2 cells


def _extract_charge_features(chg_df: pd.DataFrame) -> dict[str, float]:
    # Filter relay-bounce voltage spikes (<2.5V or >4.35V)
    clean = chg_df[(chg_df["voltage_measured"] >= 2.5) & (chg_df["voltage_measured"] <= 4.35)].copy()
    clean = clean.sort_values("time").reset_index(drop=True)
    if len(clean) < 10:
        return {}

    t = clean["time"].to_numpy(dtype=float)
    v = clean["voltage_measured"].to_numpy(dtype=float)
    i = clean["current_measured"].to_numpy(dtype=float)
    temp = clean["temperature_measured"].to_numpy(dtype=float)

    # CC phase (charging current > 1.2 A) and CV phase (voltage >= 4.17 V, 0.04 < I < 1.35 A)
    cc_mask = i > 1.20
    cv_mask = (v >= 4.17) & (i > 0.04) & (i <= 1.35)

    cc_dur = float(t[cc_mask][-1] - t[cc_mask][0]) if np.any(cc_mask) else 0.0
    cv_dur = float(t[cv_mask][-1] - t[cv_mask][0]) if np.any(cv_mask) else 0.0

    # Time to cross voltage windows during CC phase
    t_cc = t[cc_mask] if np.any(cc_mask) else t
    v_cc = v[cc_mask] if np.any(cc_mask) else v

    def _first_cross(v_target: float) -> float | None:
        idx = np.flatnonzero(v_cc >= v_target)
        return float(t_cc[idx[0]]) if len(idx) > 0 else None

    t385 = _first_cross(3.85) or float(t_cc[0])
    t400 = _first_cross(4.00) or float(t_cc[0])
    t415 = _first_cross(4.15) or float(t_cc[-1])

    # Integrated charge capacity (Ah)
    pos_i = np.maximum(i, 0.0)
    chg_ah = float(np.trapezoid(pos_i, t) / 3600.0)

    # Charge energy (Wh)
    chg_wh = float(np.trapezoid(pos_i * v, t) / 3600.0)

    # Temperature rise during charge (peak minus start of CC, fallback to span)
    temp_cc = temp[cc_mask] if np.any(cc_mask) else temp
    temp_rise = float(max(0.0, np.max(temp_cc) - temp_cc[0]))
    temp_peak = float(np.max(temp))

    # Mean CC slope dV/dt (V/min)
    dv_dt = float((v_cc[-1] - v_cc[0]) / max(1.0, (t_cc[-1] - t_cc[0]) / 60.0)) if len(v_cc) > 2 else 0.0

    return {
        "t_385_400_s": max(0.0, t400 - t385),
        "t_400_415_s": max(0.0, t415 - t400),
        "cc_duration_s": max(0.0, cc_dur),
        "cv_duration_s": max(0.0, cv_dur),
        "charge_ah": max(0.0, chg_ah),
        "charge_wh": max(0.0, chg_wh),
        "temp_rise_c": temp_rise,
        "temp_peak_c": temp_peak,
        "cc_dv_dt_v_per_min": dv_dt,
        "v_start_v": float(v[0]),
    }


def _extract_discharge_resistance(dis_df: pd.DataFrame) -> float:
    """Estimate initial ohmic R0 (mOhm) from the initial 0 A -> -2 A load step."""
    clean = dis_df[(dis_df["voltage_measured"] >= 2.0) & (dis_df["voltage_measured"] <= 4.35)].sort_values("time")
    v = clean["voltage_measured"].to_numpy(dtype=float)
    i = clean["current_measured"].to_numpy(dtype=float)
    rest_idx = np.flatnonzero(np.abs(i) < 0.05)
    load_idx = np.flatnonzero(i < -1.5)
    if len(rest_idx) > 0 and len(load_idx) > 0:
        v0 = float(v[rest_idx[-1]]) if rest_idx[-1] < load_idx[0] else float(v[0])
        v1 = float(v[load_idx[0]])
        di = abs(float(i[load_idx[0]]) - float(i[rest_idx[0]]))
        if di > 1.0:
            return float(np.clip((v0 - v1) / di * 1000.0, 20.0, 400.0))
    return 100.0


def _resample_waveform(df: pd.DataFrame, max_points: int = 160, is_discharge: bool = True) -> dict[str, list[float]]:
    clean = df[(df["voltage_measured"] >= 2.0) & (df["voltage_measured"] <= 4.35)].sort_values("time")
    t = clean["time"].to_numpy(dtype=float)
    v = clean["voltage_measured"].to_numpy(dtype=float)
    i = clean["current_measured"].to_numpy(dtype=float)
    temp = clean["temperature_measured"].to_numpy(dtype=float)

    if len(t) > max_points:
        idx = np.linspace(0, len(t) - 1, max_points, dtype=int)
        t, v, i, temp = t[idx], v[idx], i[idx], temp[idx]

    # Compute true Ah integrated along full clean series before downsampling
    t_full = clean["time"].to_numpy(dtype=float)
    i_full = clean["current_measured"].to_numpy(dtype=float)
    cum_ah_full = np.zeros_like(t_full)
    if len(t_full) > 1:
        dt = np.diff(t_full)
        avg_i = 0.5 * (i_full[:-1] + i_full[1:])
        cum_ah_full[1:] = np.cumsum(avg_i * dt) / 3600.0

    if len(t_full) > max_points:
        idx = np.linspace(0, len(t_full) - 1, max_points, dtype=int)
        cum_ah = cum_ah_full[idx]
    else:
        cum_ah = cum_ah_full

    return {
        "time_s": [round(float(x), 2) for x in t],
        "voltage_v": [round(float(x), 4) for x in v],
        # Convert to BMS convention: discharge > 0, charge < 0 (NASA has discharge < 0, charge > 0)
        "current_a": [round(float(-x), 4) for x in i],
        "temp_c": [round(float(x), 2) for x in temp],
        "cum_ah": [round(float(x), 4) for x in cum_ah],
    }


def prepare_nasa_data() -> dict:
    cells_out: dict[str, dict] = {}
    replay_cycles = [1, 15, 30, 50, 75, 100, 125, 150, 168]

    for cell_name in ["B0005", "B0006", "B0007"]:
        csv_path = RAW_NASA_DIR / f"{cell_name}.csv"
        df = pd.read_csv(csv_path, low_memory=False)

        # Build chronological sequence of (type, cycle, datetime)
        meta = (
            df.groupby(["type", "cycle"], as_index=False)["datetime"]
            .first()
            .sort_values("datetime")
            .reset_index(drop=True)
        )

        # Map each discharge cycle to its immediately preceding charge cycle
        last_charge_cycle = None
        discharge_to_charge: dict[int, int] = {}
        for _, row in meta.iterrows():
            if row["type"] == "charge":
                last_charge_cycle = int(row["cycle"])
            elif row["type"] == "discharge" and last_charge_cycle is not None:
                discharge_to_charge[int(row["cycle"])] = last_charge_cycle

        dis_groups = {int(k): g for k, g in df[df["type"] == "discharge"].groupby("cycle")}
        chg_groups = {int(k): g for k, g in df[df["type"] == "charge"].groupby("cycle")}

        cycle_records = []
        waveforms = {}

        for dis_cyc in sorted(dis_groups.keys()):
            dis_df = dis_groups[dis_cyc]
            cap_vals = dis_df["capacity"].dropna()
            if cap_vals.empty:
                continue
            cap_ah = float(cap_vals.iloc[0])
            soh_pct = float(cap_ah / RATED_CAP_AH * 100.0)
            r0_mohm = _extract_discharge_resistance(dis_df)

            chg_cyc = discharge_to_charge.get(dis_cyc)
            if chg_cyc is None or chg_cyc not in chg_groups:
                continue
            chg_feats = _extract_charge_features(chg_groups[chg_cyc])
            if not chg_feats:
                continue

            rec = {
                "cell_id": cell_name,
                "cycle": dis_cyc,
                "paired_charge_cycle": chg_cyc,
                "capacity_ah": round(cap_ah, 4),
                "soh_pct": round(soh_pct, 2),
                "r0_mohm": round(r0_mohm, 2),
                "ambient_temp_c": float(dis_df["ambient_temperature"].iloc[0]),
                "dis_peak_temp_c": round(float(dis_df["temperature_measured"].max()), 2),
                **{k: round(v, 4) for k, v in chg_feats.items()},
            }
            cycle_records.append(rec)

            if dis_cyc in replay_cycles:
                waveforms[str(dis_cyc)] = {
                    "capacity_ah": round(cap_ah, 4),
                    "soh_pct": round(soh_pct, 2),
                    "r0_mohm": round(r0_mohm, 2),
                    "discharge": _resample_waveform(dis_df, max_points=180, is_discharge=True),
                    "charge": _resample_waveform(chg_groups[chg_cyc], max_points=180, is_discharge=False),
                }

        cells_out[cell_name] = {
            "rated_capacity_ah": RATED_CAP_AH,
            "n_cycles": len(cycle_records),
            "cycles": cycle_records,
            "waveforms": waveforms,
        }
        print(f"Prepared {cell_name}: {len(cycle_records)} paired cycles, {len(waveforms)} replay waveforms")

    return {
        "source": "NASA Ames Prognostics Center of Excellence (PCoE) Li-ion Battery Aging Dataset",
        "rated_capacity_ah": RATED_CAP_AH,
        "cells": cells_out,
    }


def _fetch_drive_cycle(url: str, has_header: bool = False) -> list[dict[str, float]]:
    txt = urllib.request.urlopen(url, timeout=15).read().decode("utf-8-sig", errors="replace")
    rows = []
    for idx, line in enumerate(txt.strip().splitlines()):
        if has_header and idx == 0:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            t_s = float(parts[0])
            mph = float(parts[1])
            rows.append({"t_s": t_s, "speed_mph": mph, "speed_mps": round(mph * 0.44704, 4)})
        except ValueError:
            continue
    return rows


def prepare_ev_data() -> dict:
    cycles = {
        "UDDS": {
            "name": "EPA UDDS (Urban City Stop-and-Go)",
            "source": "EPA Urban Dynamometer Driving Schedule (BattModels/Automation-EV-Range)",
            "samples": _fetch_drive_cycle(
                "https://raw.githubusercontent.com/BattModels/Automation-EV-Range/master/udds.csv",
                has_header=False,
            ),
        },
        "US06": {
            "name": "EPA US06 (Aggressive High-Speed / Acceleration)",
            "source": "EPA Supplemental FTP US06 (m0in92/EV_sim)",
            "samples": _fetch_drive_cycle(
                "https://raw.githubusercontent.com/m0in92/EV_sim/master/EV_sim/data/drive_cycles/us06.csv",
                has_header=True,
            ),
        },
        "HWFET": {
            "name": "EPA HWFET (Highway Cruising)",
            "source": "EPA Highway Fuel Economy Test (m0in92/EV_sim)",
            "samples": _fetch_drive_cycle(
                "https://raw.githubusercontent.com/m0in92/EV_sim/master/EV_sim/data/drive_cycles/hwfet.csv",
                has_header=True,
            ),
        },
        "LA92": {
            "name": "EPA LA92 (Unified Urban/Suburban)",
            "source": "California ARB LA92 Schedule (BattModels/Automation-EV-Range)",
            "samples": _fetch_drive_cycle(
                "https://raw.githubusercontent.com/BattModels/Automation-EV-Range/master/EPA_LA92cycle.csv",
                has_header=False,
            ),
        },
    }

    # Parse real EV specs from EV_dataset.csv
    ev_txt = urllib.request.urlopen(
        "https://raw.githubusercontent.com/m0in92/EV_sim/master/EV_sim/data/EV/EV_dataset.csv", timeout=15
    ).read().decode("utf-8", errors="replace")
    reader = list(csv.reader(io.StringIO(ev_txt)))
    headers = reader[0]
    param_map: dict[str, dict[str, str]] = {h: {} for h in headers[2:]}
    for row in reader[1:]:
        if len(row) < 3:
            continue
        pname = row[1]
        for idx, h in enumerate(headers[2:], start=2):
            param_map[h][pname] = row[idx]

    selected_keys = [
        "Tesla_2022_Model3_LongRangeAWD",
        "Tesla_2022_Model3_RWD",
        "Tesla_2022_ModelY_LongRangeAWD",
        "Porsche_2020_Taycan4SPlus",
        "Audi_2021_e-tron 55 quattro",
    ]
    # Production EV pack topology corrections grounded in OEM specs (400V / 800V architectures)
    pack_overrides = {
        "Tesla_2022_Model3_LongRangeAWD": {"n_series": 96, "n_parallel": 46, "cell_cap": 4.80},
        "Tesla_2022_Model3_RWD": {"n_series": 106, "n_parallel": 24, "cell_cap": 7.20},
        "Tesla_2022_ModelY_LongRangeAWD": {"n_series": 96, "n_parallel": 46, "cell_cap": 4.95},
        "Porsche_2020_Taycan4SPlus": {"n_series": 198, "n_parallel": 2, "cell_cap": 64.6},
        "Audi_2021_e-tron 55 quattro": {"n_series": 108, "n_parallel": 4, "cell_cap": 60.0},
    }

    vehicles = {}
    for key in selected_keys:
        p = param_map[key]
        ov = pack_overrides[key]
        ns_total = ov["n_series"]
        np_par = ov["n_parallel"]
        v_nom = float(p["V_nom [V]"])
        q_cell = ov["cell_cap"]
        vehicles[key] = {
            "label": f"{p['year']} {p['manufacturer']} {p['model_name']} {p['trim']}".strip(),
            "chemistry": p["positive electrode chem."],
            "cell_format": p["format"],
            "cell_capacity_ah": round(q_cell, 2),
            "v_nom_cell": v_nom,
            "v_max_cell": float(p["V_max [V]"]),
            "v_min_cell": float(p["V_min [V]"]),
            "n_series": ns_total,
            "n_parallel": np_par,
            "pack_kwh": round((ns_total * v_nom * np_par * q_cell) / 1000.0, 1),
            "mass_kg": round(float(p["mass [kg]"]) + 75.0, 1),  # curb + driver
            "c_d": float(p["C_d"]),
            "frontal_area_m2": float(p["frontal_area [m2]"]),
            "roll_coeff": float(p["roll_coeff"]),
            "drivetrain_eff": float(p["eff"]) if "eff" in p else 0.93,
            "inverter_eff": float(p["inverter_eff"]),
            "motor_eff": 0.95,
            "regen_frac": float(p["frac_regen_torque"]),
            "aux_power_w": float(p["overhead_power [W]"]),
        }

    return {"drive_cycles": cycles, "vehicles": vehicles}


if __name__ == "__main__":
    nasa = prepare_nasa_data()
    (OUT_DIR / "nasa_pcoe_data.json").write_text(json.dumps(nasa), encoding="utf-8")
    ev = prepare_ev_data()
    (OUT_DIR / "ev_cycles_and_vehicles.json").write_text(json.dumps(ev), encoding="utf-8")
    print("Saved real datasets to", OUT_DIR)
