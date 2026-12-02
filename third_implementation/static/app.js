import { drawLineChart } from "/static/charts.js";
import { renderPackVisual } from "/static/pack_visual.js";

const state = {
  catalog: null,
  packData: null,
  packIdx: 0,
  playing: true,
  phase: 0,
  lastTs: 0,
  nasaData: null,
  mlData: null,
  clfBench: null,
};

// Tab navigation
document.getElementById("navTabs").addEventListener("click", (e) => {
  const btn = e.target.closest(".nav-btn");
  if (!btn) return;
  const tab = btn.dataset.tab;
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b === btn));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));

  if (tab === "drytest" && !state.nasaData) runNasaDryTest();
  if (tab === "realml" && !state.mlData) runRealMl();
  if (tab === "classifier" && !state.clfBench) loadClassifier();
});

// Range labels
[
  ["ambRange", "ambOut", " °C"],
  ["gradeRange", "gradeOut", "%"],
  ["estSocRange", "estSocOut", "%"],
  ["nasaWrongSoc", "nasaWrongSocOut", "%"],
].forEach(([inId, outId, unit]) => {
  const el = document.getElementById(inId);
  const out = document.getElementById(outId);
  el.addEventListener("input", () => {
    out.textContent = `${el.value}${unit}`;
  });
});

async function initCatalog() {
  const res = await fetch("/api/catalog");
  state.catalog = await res.json();

  const vehSel = document.getElementById("vehSelect");
  vehSel.innerHTML = Object.entries(state.catalog.vehicles)
    .map(([k, v]) => `<option value="${k}">${v.label} (${v.pack_kwh} kWh · ${v.chemistry})</option>`)
    .join("");

  const cycSel = document.getElementById("cycleSelect");
  cycSel.innerHTML = Object.entries(state.catalog.drive_cycles)
    .map(([k, v]) => `<option value="${k}" ${k === "US06" ? "selected" : ""}>${v.name}</option>`)
    .join("");

  const nasaCycSel = document.getElementById("nasaCycleSel");
  nasaCycSel.innerHTML = state.catalog.replay_cycles
    .map((c) => `<option value="${c}">Cycle ${c}</option>`)
    .join("");
}

async function runPackDrive() {
  const btn = document.getElementById("runPackBtn");
  btn.textContent = "Running Pack Twin...";
  btn.disabled = true;
  try {
    const payload = {
      vehicle_key: document.getElementById("vehSelect").value,
      cycle_key: document.getElementById("cycleSelect").value,
      balance_mode: document.getElementById("balSelect").value,
      fault_type: document.getElementById("packFaultSelect").value,
      ambient_temp_c: Number(document.getElementById("ambRange").value),
      road_grade_pct: Number(document.getElementById("gradeRange").value),
      estimator_start_soc_pct: Number(document.getElementById("estSocRange").value),
      initial_soc_pct: 82.0,
      fault_onset_s: 250,
    };
    const res = await fetch("/api/pack-drive", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.packData = await res.json();
    const s = state.packData.summary;
    const clf = state.packData.classifier_diagnosis;

    document.getElementById("vehTitle").textContent = `${s.vehicle_label} · ${s.pack_config}`;
    document.getElementById("vehSub").textContent = `${s.cycle_name} · ${s.chemistry} · Ambient ${payload.ambient_temp_c} °C · Grade ${payload.road_grade_pct}%`;
    document.getElementById("mDist").textContent = `${s.distance_km} km`;
    document.getElementById("mWhKm").textContent = `${s.wh_per_km} Wh/km`;
    document.getElementById("mEkfRmse").textContent = `${s.rmse_ekf_pct.toFixed(2)}%`;
    document.getElementById("mCcRmse").textContent = `${s.rmse_cc_pct.toFixed(2)}%`;
    document.getElementById("mClfClass").textContent = clf.predicted_class;
    document.getElementById("mClfConf").textContent = `${clf.confidence_pct}% (${clf.severity})`;

    const pill = document.getElementById("topClfPill");
    pill.className = `clf-pill ${clf.predicted_class === "Nominal" ? "ok" : "warn"}`;
    document.getElementById("topClfText").textContent = `${clf.predicted_class} (${clf.confidence_pct}%)`;

    const scrub = document.getElementById("packScrubber");
    scrub.max = String(Math.max(0, state.packData.series.length - 1));
    state.packIdx = 0;
    document.getElementById("packTimeMax").textContent = `${state.packData.series[state.packData.series.length - 1].t_s} s`;

    renderPackFrame();
  } finally {
    btn.textContent = "Run Vehicle Twin";
    btn.disabled = false;
  }
}

function renderPackFrame() {
  if (!state.packData) return;
  const { series, summary } = state.packData;
  const idx = Math.max(0, Math.min(series.length - 1, state.packIdx));
  const pt = series[idx];

  document.getElementById("packTimeNow").textContent = `${pt.t_s.toFixed(0)} s`;
  document.getElementById("packScrubber").value = String(idx);

  document.getElementById("pKpiSpeed").textContent = `${pt.speed_kmh.toFixed(1)} km/h`;
  document.getElementById("pKpiPower").textContent = `${pt.pack_kw.toFixed(1)} kW · ${pt.pack_v.toFixed(0)} V`;
  document.getElementById("pKpiSoc").textContent = `${pt.soc_ekf.toFixed(1)}%`;
  document.getElementById("pKpiSocSub").textContent = `True min: ${pt.soc_true_min.toFixed(1)}% · CC: ${pt.soc_cc.toFixed(1)}%`;
  document.getElementById("pKpiR0").textContent = `${pt.r0_ref_mohm.toFixed(1)} mΩ`;
  document.getElementById("pKpiR0Sub").textContent = `Eff(T): ${pt.r0_eff_mohm.toFixed(1)} mΩ · True: ${summary.true_r0_ref_mohm.toFixed(1)}`;
  document.getElementById("pKpiSpread").textContent = `${pt.v_spread_mv.toFixed(1)} mV`;
  document.getElementById("pKpiSpreadSub").textContent = `ΔSOC: ${pt.soc_spread_pct.toFixed(2)}% · Tmax: ${pt.t_max.toFixed(1)} °C`;

  renderPackVisual(document.getElementById("packVisualStage"), pt, summary, state.phase);

  const faultX = summary.fault_type !== "none" ? summary.fault_onset_s : null;
  drawLineChart(document.getElementById("cPackPower"), {
    cursorX: pt.t_s,
    vLineX: faultX,
    legendEl: document.getElementById("legPackPower"),
    seriesList: [
      { label: "Speed (km/h)", color: "#38bdf8", points: series.map((d) => ({ x: d.t_s, y: d.speed_kmh })) },
      { label: "Pack Power (kW)", color: "#34d399", points: series.map((d) => ({ x: d.t_s, y: d.pack_kw })) },
    ],
  });

  drawLineChart(document.getElementById("cPackSoc"), {
    cursorX: pt.t_s,
    vLineX: faultX,
    legendEl: document.getElementById("legPackSoc"),
    seriesList: [
      { label: "True Min-Cell SOC", color: "#f8fafc", points: series.map((d) => ({ x: d.t_s, y: d.soc_true_min })) },
      { label: "4-State 2-RC EKF", color: "#34d399", points: series.map((d) => ({ x: d.t_s, y: d.soc_ekf })) },
      { label: "Coulomb Counting", color: "#fbbf24", dash: [5, 4], points: series.map((d) => ({ x: d.t_s, y: d.soc_cc })) },
    ],
  });

  drawLineChart(document.getElementById("cPackThermal"), {
    cursorX: pt.t_s,
    vLineX: faultX,
    legendEl: document.getElementById("legPackThermal"),
    seriesList: [
      { label: "Adapted R₀_ref (mΩ)", color: "#a78bfa", points: series.map((d) => ({ x: d.t_s, y: d.r0_ref_mohm })) },
      { label: "Arrhenius R₀_eff(T) (mΩ)", color: "#64748b", dash: [4, 4], points: series.map((d) => ({ x: d.t_s, y: d.r0_eff_mohm })) },
      { label: "Cell Temp (°C)", color: "#fbbf24", points: series.map((d) => ({ x: d.t_s, y: d.t_cell })) },
      { label: "Twin Temp (°C)", color: "#38bdf8", dash: [4, 3], points: series.map((d) => ({ x: d.t_s, y: d.t_twin })) },
    ],
  });

  drawLineChart(document.getElementById("cPackRes"), {
    cursorX: pt.t_s,
    vLineX: faultX,
    legendEl: document.getElementById("legPackRes"),
    seriesList: [
      { label: "Cell Spread (mV)", color: "#f87171", points: series.map((d) => ({ x: d.t_s, y: d.v_spread_mv })) },
      { label: "Volt Innov (mV)", color: "#fbbf24", points: series.map((d) => ({ x: d.t_s, y: d.volt_innov_mv })) },
      { label: "Temp Res (°C)", color: "#38bdf8", points: series.map((d) => ({ x: d.t_s, y: d.temp_res_c })) },
    ],
  });
}

document.getElementById("runPackBtn").addEventListener("click", runPackDrive);
document.getElementById("packFaultSelect").addEventListener("change", runPackDrive);
document.getElementById("balSelect").addEventListener("change", runPackDrive);
document.getElementById("packScrubber").addEventListener("input", (e) => {
  state.packIdx = Number(e.target.value);
  renderPackFrame();
});
document.getElementById("packPlayBtn").addEventListener("click", () => {
  state.playing = !state.playing;
  document.getElementById("packPlayBtn").textContent = state.playing ? "⏸ Pause" : "▶ Play";
});

// TAB 2: NASA LAB DRY-TEST
async function runNasaDryTest() {
  const payload = {
    cell_id: document.getElementById("nasaCellSel").value,
    cycle: document.getElementById("nasaCycleSel").value || "1",
    mode: document.getElementById("nasaModeSel").value,
    wrong_initial_soc_pct: Number(document.getElementById("nasaWrongSoc").value),
  };
  const res = await fetch("/api/nasa-dry-test", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  state.nasaData = data;
  renderDryTestCharts(data, `${data.cell_id} Cycle ${data.cycle} (${data.cycle_capacity_ah} Ah · ${data.cycle_soh_pct}% SOH)`);
}

function renderDryTestCharts(data, titleSub) {
  const p = data.identified_params;
  document.getElementById("dryCap").textContent = `${p.q_ah.toFixed(3)} Ah`;
  document.getElementById("drySoh").textContent = titleSub;
  document.getElementById("dryR0").textContent = `R₀ = ${p.r0_mohm.toFixed(1)} mΩ`;
  document.getElementById("dryRcDetail").textContent = `R₁=${p.r1_mohm.toFixed(1)} mΩ (${p.c1_f}F) · R₂=${p.r2_mohm.toFixed(1)} mΩ`;
  document.getElementById("dryVoltRmse").textContent = `${p.model_fit_rmse_mv.toFixed(1)} mV`;
  document.getElementById("dryEkfVolt").textContent = `EKF Pred RMSE: ${p.ekf_volt_rmse_mv.toFixed(1)} mV`;
  document.getElementById("drySocRmse").textContent = `${p.ekf_soc_rmse_pct.toFixed(2)}%`;
  document.getElementById("dryCcRmse").textContent = `Coulomb Counting RMSE: ${p.cc_soc_rmse_pct.toFixed(2)}%`;

  const s = data.series;
  drawLineChart(document.getElementById("cDryVolt"), {
    legendEl: document.getElementById("legDryVolt"),
    seriesList: [
      { label: "NASA Lab Voltage (V)", color: "#f8fafc", points: s.map((d) => ({ x: d.t_s, y: d.v_real })) },
      { label: "2-RC Identified Fit (V)", color: "#a78bfa", dash: [5, 4], points: s.map((d) => ({ x: d.t_s, y: d.v_2rc_fit })) },
      { label: "4-State EKF Pred (V)", color: "#34d399", points: s.map((d) => ({ x: d.t_s, y: d.v_ekf_pred })) },
    ],
  });

  drawLineChart(document.getElementById("cDrySoc"), {
    legendEl: document.getElementById("legDrySoc"),
    seriesList: [
      { label: "NASA Ah Ref SOC (%)", color: "#f8fafc", points: s.map((d) => ({ x: d.t_s, y: d.soc_ref })) },
      { label: "4-State 2-RC EKF (%)", color: "#34d399", points: s.map((d) => ({ x: d.t_s, y: d.soc_ekf })) },
      { label: "Coulomb Counting (%)", color: "#fbbf24", dash: [5, 4], points: s.map((d) => ({ x: d.t_s, y: d.soc_cc })) },
    ],
  });
}

document.getElementById("runNasaDryBtn").addEventListener("click", runNasaDryTest);
document.getElementById("runCsvBtn").addEventListener("click", async () => {
  const fileEl = document.getElementById("csvFileInput");
  if (!fileEl.files.length) return alert("Choose a CSV file with time, voltage, current, temperature columns.");
  const fd = new FormData();
  fd.append("file", fileEl.files[0]);
  fd.append("capacity_ah", document.getElementById("csvCapInput").value);
  fd.append("mode", document.getElementById("nasaModeSel").value);
  fd.append("wrong_initial_soc_pct", document.getElementById("nasaWrongSoc").value);
  const res = await fetch("/api/upload-dry-test", { method: "POST", body: fd });
  if (!res.ok) return alert(await res.text());
  const data = await res.json();
  renderDryTestCharts(data, `Uploaded: ${data.filename} (${data.rows_parsed} rows)`);
});

// TAB 3: REAL NASA SOH & RUL
async function runRealMl() {
  const [trStr, teCell] = document.getElementById("mlSplitSel").value.split("|");
  const payload = {
    train_cells: trStr.split(","),
    test_cell: teCell,
    cutoff_cycle: Number(document.getElementById("mlCutoffSel").value),
    eol_soh_pct: Number(document.getElementById("mlEolSel").value),
    selected_model: document.getElementById("mlModelSel").value,
  };
  const res = await fetch("/api/real-ml", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  state.mlData = data;

  const selName = payload.selected_model;
  const activeM = data.metrics.find((m) => m.model === selName) || data.metrics[0];
  document.getElementById("mlTestCell").textContent = data.test_cell;
  document.getElementById("mlTrainCells").textContent = `Trained on ${data.train_cells.join(" + ")}`;
  document.getElementById("mlRmse").textContent = `${activeM.rmse.toFixed(2)} pts`;
  document.getElementById("mlR2").textContent = `R² = ${activeM.r2.toFixed(4)} · MAE = ${activeM.mae.toFixed(2)}`;

  const rul = data.rul_forecast;
  document.getElementById("mlTrueEol").textContent = rul.true_eol_cycle ? `Cycle ${rul.true_eol_cycle}` : "Not reached";
  document.getElementById("mlPredEol").textContent = rul.forecast_eol_cycle ? `Cycle ${rul.forecast_eol_cycle}` : "Not reached";
  document.getElementById("mlErrEol").textContent = rul.abs_error_cycles !== null ? `Error: ${rul.abs_error_cycles} cycles` : "Error: —";

  document.querySelector("#realMlTable tbody").innerHTML = data.metrics
    .map((m) => `<tr><td>${m.model}</td><td class="mono">${m.mae.toFixed(2)}</td><td class="mono">${m.rmse.toFixed(2)}</td><td class="mono">${m.r2.toFixed(4)}</td></tr>`)
    .join("");

  drawLineChart(document.getElementById("cRealSoh"), {
    xLabel: "Cycle",
    thresholdY: rul.eol_threshold_pct,
    vLineX: rul.cutoff_cycle,
    legendEl: document.getElementById("legRealSoh"),
    seriesList: [
      { label: `Real ${data.test_cell} SOH (%)`, color: "#f8fafc", points: data.predictions_series.map((d) => ({ x: d.cycle, y: d.true_soh })) },
      { label: `${selName} Dry-Test (%)`, color: "#38bdf8", points: data.predictions_series.map((d) => ({ x: d.cycle, y: d.pred_soh })) },
      { label: "RUL Trend Fit (%)", color: "#34d399", dash: [6, 4], points: rul.curve.map((d) => ({ x: d.cycle, y: d.fit_soh })) },
    ],
  });

  const cMap = data.all_cell_curves;
  drawLineChart(document.getElementById("cAllNasa"), {
    xLabel: "Cycle",
    legendEl: document.getElementById("legAllNasa"),
    seriesList: [
      { label: "NASA B0005", color: "#38bdf8", points: cMap.B0005.map((d) => ({ x: d.cycle, y: d.soh_pct })) },
      { label: "NASA B0006", color: "#f87171", points: cMap.B0006.map((d) => ({ x: d.cycle, y: d.soh_pct })) },
      { label: "NASA B0007", color: "#34d399", points: cMap.B0007.map((d) => ({ x: d.cycle, y: d.soh_pct })) },
    ],
  });
}

document.getElementById("runRealMlBtn").addEventListener("click", runRealMl);
document.getElementById("mlSplitSel").addEventListener("change", runRealMl);
document.getElementById("mlModelSel").addEventListener("change", runRealMl);

// TAB 4: MULTI-CLASS FAULT CLASSIFIER
async function loadClassifier() {
  const res = await fetch("/api/fault-classifier");
  const data = await res.json();
  state.clfBench = data;

  document.getElementById("clfAcc").textContent = `${data.accuracy.toFixed(2)}%`;
  document.getElementById("clfF1").textContent = `Macro F1: ${data.macro_f1.toFixed(2)}%`;

  const sortedFeats = Object.entries(data.feature_importances).sort((a, b) => b[1] - a[1]);
  document.getElementById("clfTopFeat").textContent = `${sortedFeats[0][0]} (${sortedFeats[0][1]}%)`;

  document.getElementById("featImpBars").innerHTML = sortedFeats
    .map(
      ([name, val]) => `
      <div class="prob-row">
        <span class="mono">${name}</span>
        <div class="prob-track"><div class="prob-fill" style="width:${Math.min(100, val * 2.5)}%"></div></div>
        <span class="mono">${val}%</span>
      </div>`
    )
    .join("");

  const hdr = `<thead><tr><th>True \\ Pred</th>${data.classes.map((c) => `<th>${c.split(" ")[0]}</th>`).join("")}</tr></thead>`;
  const body = `<tbody>${data.confusion_matrix
    .map(
      (row, rIdx) =>
        `<tr><th>${data.classes[rIdx]}</th>${row
          .map((v, cIdx) => `<td class="mono" style="color:${rIdx === cIdx ? '#34d399' : v > 0 ? '#f87171' : '#64748b'}">${v}</td>`)
          .join("")}</tr>`
    )
    .join("")}</tbody>`;
  document.getElementById("confMatrixTable").innerHTML = hdr + body;

  await predictLiveSignature();
}

async function predictLiveSignature() {
  const vals = ["sT", "sDt", "sV", "sS", "sR", "sSp"].map((id) => Number(document.getElementById(id).value));
  document.getElementById("sTOut").textContent = vals[0];
  document.getElementById("sDtOut").textContent = vals[1];
  document.getElementById("sVOut").textContent = vals[2];
  document.getElementById("sSOut").textContent = vals[3];
  document.getElementById("sROut").textContent = vals[4];
  document.getElementById("sSpOut").textContent = vals[5];

  const res = await fetch("/api/fault-classifier/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      temp_res_c: vals[0],
      d_temp_res_dt: vals[1],
      volt_innov_mv: vals[2],
      soc_div_pct: vals[3],
      r0_ratio: vals[4],
      v_spread_mv: vals[5],
    }),
  });
  const out = await res.json();
  document.getElementById("clfLiveVerdict").textContent = out.predicted_class;
  document.getElementById("clfLiveConf").textContent = `Confidence: ${out.confidence_pct}% · ${out.severity}`;
  document.getElementById("probBars").innerHTML = Object.entries(out.probabilities)
    .map(
      ([cls, p]) => `
      <div class="prob-row">
        <span>${cls}</span>
        <div class="prob-track"><div class="prob-fill" style="width:${p}%"></div></div>
        <span class="mono">${p.toFixed(1)}%</span>
      </div>`
    )
    .join("");
}

["sT", "sDt", "sV", "sS", "sR", "sSp"].forEach((id) => {
  document.getElementById(id).addEventListener("input", predictLiveSignature);
});
document.querySelectorAll(".preset-row button").forEach((b) => {
  b.addEventListener("click", () => {
    const nums = b.dataset.sig.split(",").map(Number);
    ["sT", "sDt", "sV", "sS", "sR", "sSp"].forEach((id, i) => {
      document.getElementById(id).value = String(nums[i]);
    });
    predictLiveSignature();
  });
});

function animLoop(ts) {
  if (!state.lastTs) state.lastTs = ts;
  const dt = ts - state.lastTs;
  if (state.playing && state.packData && state.packData.series.length) {
    const mult = Number(document.getElementById("packSpeedSel").value) || 4;
    const stepMs = 2000 / mult;
    if (dt >= Math.min(90, stepMs)) {
      state.lastTs = ts;
      state.phase += 1;
      state.packIdx = (state.packIdx + 1) % state.packData.series.length;
      if (document.getElementById("tab-pack").classList.contains("active")) {
        renderPackFrame();
      }
    }
  }
  requestAnimationFrame(animLoop);
}

(async () => {
  await initCatalog();
  await runPackDrive();
  requestAnimationFrame(animLoop);
})();
