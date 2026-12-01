import { renderChargingBayScene, renderDriveCarScene } from "/static/car_scene.js";
import { drawLineChart, drawRulChart, drawScatterParityChart } from "/static/charts.js";

const state = {
  mode: "drive",
  driveData: null,
  cursorIdx: 0,
  playing: true,
  animPhase: 0,
  lastTickMs: 0,
  healthData: null,
  chargingData: null,
  chgPlaying: false,
  chgProgress: 100,
};

function fmtTime(sec) {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function getSeed() {
  return Number(document.getElementById("globalSeed").value) || 42;
}

// Navigation switching
document.getElementById("modeNav").addEventListener("click", (e) => {
  const btn = e.target.closest(".mode-btn");
  if (!btn) return;
  state.mode = btn.dataset.mode;
  document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b === btn));
  document.querySelectorAll(".mode-panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${state.mode}`));

  if (state.mode === "health" && !state.healthData) loadHealthAndRul();
  if (state.mode === "charging" && !state.chargingData) loadCharging();
  if (state.mode === "drive") renderDriveFrame();
});

// Range label bindings
[
  ["trueSocInput", "trueSocVal", "%"],
  ["estSocInput", "estSocVal", "%"],
  ["ambientInput", "ambientVal", " °C"],
  ["chgSohInput", "chgSohVal", "%"],
  ["chgResInput", "chgResVal", "×"],
  ["chgLimitInput", "chgLimitVal", " °C"],
].forEach(([inId, outId, unit]) => {
  const el = document.getElementById(inId);
  const out = document.getElementById(outId);
  el.addEventListener("input", () => {
    const v = inId === "chgResInput" || inId === "chgLimitInput" ? Number(el.value).toFixed(inId === "chgResInput" ? 2 : 1) : el.value;
    out.textContent = `${v}${unit}`;
  });
});

async function runDriveSimulation() {
  const btn = document.getElementById("runDriveBtn");
  btn.textContent = "Running Twin...";
  btn.disabled = true;
  try {
    const payload = {
      seed: getSeed(),
      true_initial_soc_pct: Number(document.getElementById("trueSocInput").value),
      estimator_initial_soc_pct: Number(document.getElementById("estSocInput").value),
      ambient_temp_c: Number(document.getElementById("ambientInput").value),
      fault_type: document.getElementById("faultSelect").value,
      fault_onset_s: 1200,
    };
    const res = await fetch("/api/simulate-drive", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.driveData = await res.json();
    const n = state.driveData.series.length;
    const scrubber = document.getElementById("timeScrubber");
    scrubber.max = String(Math.max(0, n - 1));
    state.cursorIdx = 0;
    scrubber.value = "0";

    updateDriveSummary();
    populateAgentLogTable();
    renderDriveFrame();
  } finally {
    btn.textContent = "Run Twin Sim";
    btn.disabled = false;
  }
}

function updateDriveSummary() {
  if (!state.driveData) return;
  const s = state.driveData.summary;
  document.getElementById("kpiCcRmse").textContent = `${s.rmse_cc_post10.toFixed(2)}%`;
  document.getElementById("kpiEkfRmse").textContent = `${s.rmse_ekf_post10.toFixed(2)}%`;
  document.getElementById("kpiAekfRmse").textContent = `${s.rmse_aekf_post10.toFixed(2)}%`;
  document.getElementById("hudR0True").textContent = `True cell: ${s.true_r0_mohm.toFixed(1)} mΩ`;

  document.getElementById("kpiTwinAlarm").textContent =
    s.first_twin_alarm_s !== null ? `@ ${s.first_twin_alarm_s} s` : "Nominal";
  document.getElementById("kpiFixedAlarm").textContent =
    s.first_fixed_alarm_s !== null ? `@ ${s.first_fixed_alarm_s} s` : "None";
  document.getElementById("kpiDelay").textContent =
    s.detection_delay_s !== null ? `${s.detection_delay_s} s` : "—";
}

function renderDriveFrame() {
  if (!state.driveData || !state.driveData.series.length) return;
  const { series, summary } = state.driveData;
  const idx = Math.max(0, Math.min(series.length - 1, state.cursorIdx));
  const pt = series[idx];

  // Top status pill
  const pill = document.getElementById("globalStatusPill");
  const statusText = document.getElementById("globalStatusText");
  if (pt.hard_alarm || pt.twin_alarm) {
    pill.className = "status-pill alarm";
    statusText.textContent = pt.hard_alarm ? "PROTECTION TRIP" : `TWIN WARNING: ${pt.diag_status.toUpperCase()}`;
  } else {
    pill.className = "status-pill nominal";
    statusText.textContent = "TWIN SYNCED";
  }

  // Scrubber & time label
  document.getElementById("timeNowLabel").textContent = `${fmtTime(pt.t_s)} (${pt.t_s} s)`;
  document.getElementById("timeScrubber").value = String(idx);

  // HUD gauges
  document.getElementById("hudSpeed").innerHTML = `${pt.speed_kmh.toFixed(1)} <small>km/h</small>`;
  document.getElementById("hudPower").textContent = `${pt.pack_power_kw.toFixed(1)} kW pack load`;
  document.getElementById("hudSocAekf").innerHTML = `${pt.soc_aekf.toFixed(1)}<small>%</small>`;
  document.getElementById("hudSocTrue").textContent = `True: ${pt.soc_true.toFixed(1)}% · CC: ${pt.soc_cc.toFixed(1)}%`;
  document.getElementById("hudTemp").innerHTML = `${pt.t_meas.toFixed(1)} <small>°C</small>`;
  document.getElementById("hudTempTwin").textContent = `Twin expected: ${pt.t_twin.toFixed(1)} °C`;
  document.getElementById("hudR0").innerHTML = `${pt.r0_est_mohm.toFixed(1)} <small>mΩ</small>`;

  // EV Car SVG
  renderDriveCarScene(document.getElementById("evCarStage"), {
    socPct: pt.soc_aekf,
    tempC: pt.t_meas,
    tempTwinC: pt.t_twin,
    currentA: pt.i_meas,
    voltageV: pt.v_meas,
    r0Mohm: pt.r0_est_mohm,
    speedKmh: pt.speed_kmh,
    faultType: summary.fault_type,
    twinAlarm: pt.twin_alarm,
    hardAlarm: pt.hard_alarm,
    phase: state.animPhase,
  });

  // Update 5-agent panel dynamically too
  updateAgentPanel(pt, summary);

  // Render charts only when on Drive tab (saves CPU)
  if (state.mode === "drive") {
    const cursorMin = pt.t_s / 60;
    const faultMin = summary.fault_type !== "none" ? summary.fault_onset_s / 60 : null;

    drawLineChart(document.getElementById("chartSoc"), {
      cursorX: cursorMin,
      legendEl: document.getElementById("legendSoc"),
      seriesList: [
        { label: "True SOC", color: "#f8fafc", points: series.map((d) => ({ x: d.t_s / 60, y: d.soc_true })) },
        { label: "Coulomb Counting", color: "#fbbf24", dash: [5, 4], points: series.map((d) => ({ x: d.t_s / 60, y: d.soc_cc })) },
        { label: "Std EKF", color: "#a78bfa", points: series.map((d) => ({ x: d.t_s / 60, y: d.soc_ekf })) },
        { label: "Adaptive EKF", color: "#34d399", points: series.map((d) => ({ x: d.t_s / 60, y: d.soc_aekf })) },
      ],
    });

    drawLineChart(document.getElementById("chartR0Temp"), {
      cursorX: cursorMin,
      vLineX: faultMin,
      legendEl: document.getElementById("legendTempR0"),
      seriesList: [
        { label: "Adapted R₀ (mΩ)", color: "#a78bfa", points: series.map((d) => ({ x: d.t_s / 60, y: d.r0_est_mohm })) },
        { label: "True R₀ (mΩ)", color: "#64748b", dash: [4, 4], points: series.map((d) => ({ x: d.t_s / 60, y: summary.true_r0_mohm })) },
        { label: "Cell Temp (°C)", color: "#fbbf24", points: series.map((d) => ({ x: d.t_s / 60, y: d.t_meas })) },
        { label: "Twin Temp (°C)", color: "#38bdf8", dash: [4, 3], points: series.map((d) => ({ x: d.t_s / 60, y: d.t_twin })) },
      ],
    });

    drawLineChart(document.getElementById("chartResiduals"), {
      cursorX: cursorMin,
      vLineX: faultMin,
      thresholdY: summary.thresholds.temp_res_c,
      legendEl: document.getElementById("legendResiduals"),
      seriesList: [
        { label: "Temp Residual (°C)", color: "#38bdf8", points: series.map((d) => ({ x: d.t_s / 60, y: d.temp_res_c })) },
        { label: "Volt Residual (mV)", color: "#f87171", points: series.map((d) => ({ x: d.t_s / 60, y: d.volt_res_mv })) },
        { label: "SOC Divergence (%)", color: "#34d399", points: series.map((d) => ({ x: d.t_s / 60, y: d.soc_div_pct })) },
      ],
    });

    drawLineChart(document.getElementById("chartVI"), {
      cursorX: cursorMin,
      vLineX: faultMin,
      legendEl: document.getElementById("legendVI"),
      seriesList: [
        { label: "Voltage (V)", color: "#38bdf8", points: series.map((d) => ({ x: d.t_s / 60, y: d.v_meas })) },
        { label: "Current (A)", color: "#34d399", points: series.map((d) => ({ x: d.t_s / 60, y: d.i_meas })) },
      ],
    });
  }
}

function updateAgentPanel(pt, summary) {
  document.getElementById("agentTimeLabel").textContent = `t = ${pt.t_s} s`;
  document.getElementById("ag1Val").textContent = `V = ${pt.v_meas.toFixed(3)} V · T = ${pt.t_meas.toFixed(1)} °C`;
  const ag1St = document.getElementById("ag1Status");
  ag1St.textContent = pt.hard_reason;
  ag1St.className = `agent-badge ${pt.hard_alarm ? "err" : "ok"}`;
  document.getElementById("agentCard1").classList.toggle("alert", pt.hard_alarm);

  document.getElementById("ag2Val").textContent = `SOC = ${pt.soc_aekf.toFixed(1)}% · R₀ = ${pt.r0_est_mohm.toFixed(1)} mΩ`;
  document.getElementById("ag2Status").textContent = `T_twin = ${pt.t_twin.toFixed(1)} °C`;

  document.getElementById("ag3Val").textContent = `ΔT = ${pt.temp_res_c.toFixed(2)} °C · ΔV = ${pt.volt_res_mv.toFixed(1)} mV`;
  const ag3St = document.getElementById("ag3Status");
  ag3St.textContent = pt.diag_status;
  ag3St.className = `agent-badge ${pt.twin_alarm ? "err" : pt.t_s < 600 ? "warn" : "ok"}`;
  document.getElementById("agentCard3").classList.toggle("alert", pt.twin_alarm);

  document.getElementById("ag4Val").textContent = `SOH = ${summary.soh_pct.toFixed(0)}% · EOL ~cyc 480`;

  document.getElementById("ag5Val").textContent = `Max Charge = ${pt.safe_charge_a.toFixed(2)} A`;
  const ag5St = document.getElementById("ag5Status");
  ag5St.textContent = pt.charge_action;
  ag5St.className = `agent-badge ${pt.twin_alarm || pt.hard_alarm ? "warn" : "ok"}`;

  // Condition filtering matrix (Table 3.3)
  const th = summary.thresholds;
  const rows = [
    ["Voltage limit", "V > 4.25 V or V < 2.80 V", `${pt.v_meas.toFixed(3)} V`, pt.v_meas > 4.25 || pt.v_meas < 2.80],
    ["Temperature limit", "T > 60.0 °C", `${pt.t_meas.toFixed(2)} °C`, pt.t_meas > 60.0],
    ["Temperature residual", `60 s avg > ${th.temp_res_c.toFixed(2)} °C`, `${pt.temp_res_c.toFixed(3)} °C`, pt.t_s >= 600 && pt.temp_res_c > th.temp_res_c],
    ["Voltage residual", `30 s EKF innov > ${th.volt_res_mv.toFixed(1)} mV`, `${pt.volt_res_mv.toFixed(2)} mV`, pt.t_s >= 600 && pt.volt_res_mv > th.volt_res_mv],
    ["SOC divergence", `5-min Δ|EKF−CC| > ${th.soc_div_pct.toFixed(2)}%`, `${pt.soc_div_pct.toFixed(3)}%`, pt.t_s >= 900 && pt.soc_div_pct > th.soc_div_pct],
  ];
  document.querySelector("#conditionTable tbody").innerHTML = rows
    .map(
      ([chk, cond, val, trip]) => `
      <tr>
        <td>${chk}</td>
        <td class="muted">${cond}</td>
        <td class="mono">${val}</td>
        <td><span class="agent-badge ${trip ? "err" : "ok"}">${trip ? "TRIGGERED" : "OK"}</span></td>
      </tr>`
    )
    .join("");
}

function populateAgentLogTable() {
  if (!state.driveData) return;
  const sample = state.driveData.series.filter((_, i) => i % 10 === 0);
  document.querySelector("#agentLogTable tbody").innerHTML = sample
    .map(
      (d) => `
      <tr>
        <td class="mono">${d.t_s}</td>
        <td class="mono">${d.v_meas.toFixed(3)}</td>
        <td class="mono">${d.t_meas.toFixed(1)}</td>
        <td class="mono">${d.soc_aekf.toFixed(1)}%</td>
        <td class="mono">${d.r0_est_mohm.toFixed(1)}</td>
        <td class="mono">${d.temp_res_c.toFixed(2)}</td>
        <td>${d.diag_status}</td>
        <td class="mono">${d.safe_charge_a.toFixed(2)}</td>
      </tr>`
    )
    .join("");
}

// Playback controls
document.getElementById("playPauseBtn").addEventListener("click", () => {
  state.playing = !state.playing;
  document.getElementById("playPauseBtn").textContent = state.playing ? "⏸ Pause" : "▶ Play";
});

document.getElementById("timeScrubber").addEventListener("input", (e) => {
  state.cursorIdx = Number(e.target.value);
  renderDriveFrame();
});

document.getElementById("jumpFaultBtn").addEventListener("click", () => {
  if (!state.driveData) return;
  const idx = state.driveData.series.findIndex((d) => d.t_s >= 1190);
  if (idx >= 0) {
    state.cursorIdx = idx;
    renderDriveFrame();
  }
});

document.getElementById("runDriveBtn").addEventListener("click", runDriveSimulation);
document.getElementById("faultSelect").addEventListener("change", runDriveSimulation);

document.getElementById("downloadTraceBtn").addEventListener("click", () => {
  if (!state.driveData) return;
  const cols = ["t_s", "v_meas", "i_meas", "t_meas", "t_twin", "soc_true", "soc_aekf", "r0_est_mohm", "temp_res_c", "volt_res_mv", "diag_status", "safe_charge_a"];
  const lines = [cols.join(",")].concat(
    state.driveData.series.map((r) => cols.map((c) => JSON.stringify(r[c])).join(","))
  );
  const blob = new Blob([lines.join("\n")], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `ev_twin_trace_${state.driveData.summary.fault_type}.csv`;
  a.click();
});

// MODE 3: Health & RUL
async function loadHealthAndRul() {
  const model = document.getElementById("sohModelSelect").value;
  const cellSel = document.getElementById("rulCellSelect");
  const cellParam = cellSel.value ? `&cell_id=${cellSel.value}` : "";
  const cutoff = document.getElementById("rulCutoffSelect").value;
  const res = await fetch(`/api/health-rul?seed=${getSeed()}&cutoff_cycle=${cutoff}&model_name=${encodeURIComponent(model)}${cellParam}`);
  const data = await res.json();
  state.healthData = data;

  if (!cellSel.options.length) {
    cellSel.innerHTML = data.eligible_cells.map((c) => `<option value="${c}">Cell #${c}</option>`).join("");
  }
  cellSel.value = String(data.selected_cell);

  const activeMetric = data.soh_metrics.find((m) => m.model === data.selected_model) || data.soh_metrics[0];
  document.getElementById("hlthSamples").textContent = `${data.dataset_samples.toLocaleString()} samples`;
  document.getElementById("hlthRmse").textContent = `${activeMetric.rmse.toFixed(2)} pts`;
  document.getElementById("hlthR2").textContent = `R² = ${activeMetric.r2.toFixed(4)} · MAE ${activeMetric.mae.toFixed(2)}`;
  document.getElementById("hlthTrueEol").textContent = data.rul_forecast.true_eol ? `Cycle ${data.rul_forecast.true_eol}` : "N/A";
  document.getElementById("hlthPredEol").textContent = data.rul_forecast.forecast_eol ? `Cycle ${data.rul_forecast.forecast_eol}` : "N/A";
  document.getElementById("hlthEolErr").textContent =
    data.rul_forecast.abs_error !== null ? `Error: ${data.rul_forecast.abs_error} cycles` : "Error: —";

  document.querySelector("#sohTable tbody").innerHTML = data.soh_metrics
    .map((m) => `<tr><td>${m.model}</td><td class="mono">${m.mae.toFixed(2)}</td><td class="mono">${m.rmse.toFixed(2)}</td><td class="mono">${m.r2.toFixed(4)}</td></tr>`)
    .join("");

  document.querySelector("#rulTable tbody").innerHTML = data.rul_benchmark
    .map((r) => `<tr><td class="mono">${r.cutoff} cycles</td><td class="mono">${r.n_cells}</td><td class="mono">${r.mae.toFixed(1)} cyc</td><td class="mono">${r.medae.toFixed(1)} cyc</td></tr>`)
    .join("");

  drawScatterParityChart(document.getElementById("chartParity"), data.parity_points);
  drawRulChart(document.getElementById("chartRul"), data.rul_forecast);
}

document.getElementById("refreshHealthBtn").addEventListener("click", loadHealthAndRul);
document.getElementById("sohModelSelect").addEventListener("change", loadHealthAndRul);
document.getElementById("rulCellSelect").addEventListener("change", loadHealthAndRul);
document.getElementById("rulCutoffSelect").addEventListener("change", loadHealthAndRul);

// MODE 4: Charging Bay
async function loadCharging() {
  const payload = {
    ambient_temp_c: Number(document.getElementById("chgAmbientSelect").value),
    soh_pct: Number(document.getElementById("chgSohInput").value),
    resistance_factor: Number(document.getElementById("chgResInput").value),
    temp_limit_c: Number(document.getElementById("chgLimitInput").value),
  };
  const res = await fetch("/api/charging", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  state.chargingData = await res.json();
  renderChargingFrame();
}

function renderChargingFrame() {
  if (!state.chargingData) return;
  const data = state.chargingData;
  const pct = state.chgProgress / 100;
  const fIdx = Math.min(data.fixed.trace.length - 1, Math.floor(pct * (data.fixed.trace.length - 1)));
  const aIdx = Math.min(data.adaptive.trace.length - 1, Math.floor(pct * (data.adaptive.trace.length - 1)));

  renderChargingBayScene(
    document.getElementById("chargingBayVisual"),
    data.fixed.trace[fIdx],
    data.adaptive.trace[aIdx],
    Number(document.getElementById("chgLimitInput").value),
    data
  );

  drawLineChart(document.getElementById("chartChgCurrent"), {
    xLabel: "Time (min)",
    yMin: 0,
    yMax: 4.1,
    seriesList: [
      { label: "Fixed CC-CV", color: "#fbbf24", dash: [5, 4], points: data.fixed.trace.map((d) => ({ x: d.t_min, y: d.current_a })) },
      { label: "Adaptive (twin)", color: "#34d399", points: data.adaptive.trace.map((d) => ({ x: d.t_min, y: d.current_a })) },
    ],
  });

  drawLineChart(document.getElementById("chartChgTemp"), {
    xLabel: "Time (min)",
    thresholdY: Number(document.getElementById("chgLimitInput").value),
    seriesList: [
      { label: "Fixed CC-CV", color: "#f87171", dash: [5, 4], points: data.fixed.trace.map((d) => ({ x: d.t_min, y: d.temp_c })) },
      { label: "Adaptive (twin)", color: "#38bdf8", points: data.adaptive.trace.map((d) => ({ x: d.t_min, y: d.temp_c })) },
    ],
  });

  document.querySelector("#chargingTable tbody").innerHTML = data.table
    .map(
      (r) => `
      <tr>
        <td class="mono">${r.ambient_c} °C</td>
        <td>${r.strategy}</td>
        <td class="mono">${r.charging_time_min.toFixed(1)}</td>
        <td class="mono">${r.peak_temp_c.toFixed(1)} °C</td>
        <td class="mono">${r.avg_current_a.toFixed(2)} A</td>
      </tr>`
    )
    .join("");
}

document.getElementById("runChargingBtn").addEventListener("click", loadCharging);
document.getElementById("chgAmbientSelect").addEventListener("change", loadCharging);
document.getElementById("chgScrubber").addEventListener("input", (e) => {
  state.chgProgress = Number(e.target.value);
  renderChargingFrame();
});
document.getElementById("chgPlayBtn").addEventListener("click", () => {
  if (state.chgProgress >= 100) state.chgProgress = 0;
  state.chgPlaying = !state.chgPlaying;
  document.getElementById("chgPlayBtn").textContent = state.chgPlaying ? "⏸ Pause" : "▶ Animate Charge";
});

// MODE 5: Validation Benchmarks
document.getElementById("runSocBenchBtn").addEventListener("click", async () => {
  const btn = document.getElementById("runSocBenchBtn");
  btn.textContent = "Running 30 Cycles...";
  btn.disabled = true;
  try {
    const res = await fetch(`/api/benchmarks/soc?seed=${getSeed()}`, { method: "POST" });
    const data = await res.json();
    document.querySelector("#socBenchTable tbody").innerHTML = data.rows
      .map((r) => `<tr><td>${r.method}</td><td class="mono">${r.rmse_full_pct.toFixed(2)}%</td><td class="mono">${r.rmse_after_10min_pct.toFixed(2)}%</td></tr>`)
      .join("");
  } finally {
    btn.textContent = "Run 30 Cycles";
    btn.disabled = false;
  }
});

document.getElementById("runFaultBenchBtn").addEventListener("click", async () => {
  const btn = document.getElementById("runFaultBenchBtn");
  btn.textContent = "Running Suite...";
  btn.disabled = true;
  try {
    const res = await fetch(`/api/benchmarks/faults?seed=${getSeed()}&n_runs=20`, { method: "POST" });
    const data = await res.json();
    document.querySelector("#faultBenchTable tbody").innerHTML = data.rows
      .map(
        (r) =>
          `<tr><td>${r.test_case}</td><td class="mono">${r.twin_alarm_pct.toFixed(1)}%</td><td class="mono">${r.fixed_alarm_pct.toFixed(1)}%</td><td class="mono">${r.median_delay_s !== null ? r.median_delay_s + " s" : "—"}</td></tr>`
      )
      .join("");
  } finally {
    btn.textContent = "Run Fault Suite";
    btn.disabled = false;
  }
});

// Animation Loop
function animLoop(ts) {
  if (!state.lastTickMs) state.lastTickMs = ts;
  const dtMs = ts - state.lastTickMs;

  if (state.playing && state.driveData && state.driveData.series.length) {
    const speedMult = Number(document.getElementById("speedSelect").value) || 20;
    // Each index = 2 s of simulation time
    const stepMs = (2000 / speedMult);
    if (dtMs >= Math.min(80, stepMs)) {
      state.lastTickMs = ts;
      state.animPhase += 1;
      const advance = Math.max(1, Math.round(dtMs / stepMs));
      state.cursorIdx = (state.cursorIdx + advance) % state.driveData.series.length;
      renderDriveFrame();
    }
  } else if (state.chgPlaying && state.chargingData) {
    if (dtMs >= 60) {
      state.lastTickMs = ts;
      state.chgProgress = Math.min(100, state.chgProgress + 1.5);
      document.getElementById("chgScrubber").value = String(Math.round(state.chgProgress));
      renderChargingFrame();
      if (state.chgProgress >= 100) {
        state.chgPlaying = false;
        document.getElementById("chgPlayBtn").textContent = "▶ Animate Charge";
      }
    }
  }

  requestAnimationFrame(animLoop);
}

// Initialize
document.getElementById("playPauseBtn").textContent = "⏸ Pause";
runDriveSimulation();
requestAnimationFrame(animLoop);
