# AI-Based Adaptive Battery Management System using Digital Twin Technology

Software prototype with **two complete web implementations** built on top of the shared `bms_twin/` electrical–thermal Digital Twin and AI engine for a 2.5 Ah lithium-ion cell.

## Two Implementations

1. **First Implementation — Engineering Dashboard (`first_implementation/`)**
   - Classic multipage Streamlit web application covering system overview, 5-agent closed-loop pipeline, SOC estimation, ML SOH & RUL forecasting, residual fault diagnosis, and adaptive charging.
   - Run:
     ```bash
     streamlit run first_implementation/streamlit_app.py
     ```

2. **Second Implementation — EV Car Digital Twin Cockpit (`second_implementation/`)**
   - Automotive-grade EV cockpit web app powered by FastAPI + interactive SVG EV cutaway & Retina HTML5 Canvas telemetry.
   - Features animated vehicle driving/regen power flow, thermal battery pack glow, subsystem fault beacons, real-time playback/scrubbing, DC fast-charging bay comparison, and full validation benchmarks.
   - Run:
     ```bash
     uvicorn second_implementation.server:app --host 127.0.0.1 --port 8000
     ```
     Then open `http://127.0.0.1:8000`.

## Project Structure

```text
.
├── bms_twin/                      # Shared physics, EKF, ML SOH/RUL, fault & charging engine
├── first_implementation/          # Implementation 1: Preserved Streamlit dashboard
│   ├── .streamlit/config.toml
│   ├── app_pages/
│   └── streamlit_app.py
├── second_implementation/         # Implementation 2: EV Car Digital Twin Cockpit (FastAPI + Web UI)
│   ├── server.py
│   └── static/
│       ├── index.html
│       ├── styles.css
│       ├── car_scene.js
│       ├── charts.js
│       └── app.js
├── tests/
│   └── test_bms_twin.py           # Unit, AppTest (v1), and FastAPI TestClient (v2) tests
└── requirements.txt
```

## Running Tests

```bash
python -m pytest -v tests/test_bms_twin.py
```

## Authors

- Tata Surya Sai Pranav (24951A66N6)
- Merugumala Sri Krishna (24951A66N1)
- Vellanki Shashank (24951A66K8)
- Dept. of CSE (Artificial Intelligence & Machine Learning), Institute of Aeronautical Engineering (IARE), Hyderabad
