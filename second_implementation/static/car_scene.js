/**
 * Interactive SVG EV Car Cutaway + Digital Twin Telemetry Visualizer.
 * Renders a sleek sports EV silhouette with underfloor battery pack, thermal glow,
 * live power flow arrows, spinning wheels, road motion, and subsystem fault beacons.
 */

function tempToColor(tempC) {
  if (tempC >= 46) return "#ef4444";
  if (tempC >= 41.5) return "#f59e0b";
  if (tempC >= 34) return "#eab308";
  return "#06b6d4";
}

export function renderDriveCarScene(container, state) {
  const {
    socPct = 90,
    tempC = 25,
    tempTwinC = 25,
    currentA = 0,
    voltageV = 4.0,
    r0Mohm = 45.0,
    speedKmh = 40,
    faultType = "none",
    twinAlarm = false,
    hardAlarm = false,
    phase = 0,
  } = state;

  const packColor = tempToColor(tempC);
  const socWidth = Math.max(4, Math.min(206, (socPct / 100) * 206));
  const isRegen = currentA < -0.05;
  const isIdle = Math.abs(currentA) <= 0.05;
  const flowColor = isRegen ? "#34d399" : isIdle ? "#64748b" : "#38bdf8";
  const flowLabel = isRegen
    ? `REGEN +${Math.abs(currentA).toFixed(2)} A`
    : isIdle
      ? "COASTING 0.0 A"
      : `DRIVE ${currentA.toFixed(2)} A`;

  const wheelAngle = (phase * (speedKmh / 18)) % 360;
  const roadDashOffset = -(phase * (speedKmh / 6)) % 60;
  const pulseOpacity = 0.45 + 0.45 * Math.sin(phase * 0.16);

  const showShortBeacon = faultType === "internal_short" && twinAlarm;
  const showCoolBeacon = faultType === "cooling_failure" && twinAlarm;
  const showVoltBeacon = faultType === "voltage_bias" && twinAlarm;

  container.innerHTML = `
  <svg viewBox="0 0 760 270" width="100%" height="270" role="img" aria-label="EV Car Digital Twin Telemetry Cutaway">
    <defs>
      <linearGradient id="bodyGrad" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="#1e293b" />
        <stop offset="55%" stop-color="#0f172a" />
        <stop offset="100%" stop-color="#1e293b" />
      </linearGradient>
      <linearGradient id="glassGrad" x1="0%" y1="0%" x2="100%" y2="0%">
        <stop offset="0%" stop-color="#0ea5e9" stop-opacity="0.22" />
        <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.08" />
      </linearGradient>
      <radialGradient id="thermalGlow" cx="50%" cy="50%" r="55%">
        <stop offset="0%" stop-color="${packColor}" stop-opacity="0.55" />
        <stop offset="100%" stop-color="${packColor}" stop-opacity="0" />
      </radialGradient>
    </defs>

    <!-- Moving Asphalt Grid & Road -->
    <rect x="0" y="218" width="760" height="52" fill="#050912" />
    <line x1="20" y1="226" x2="740" y2="226" stroke="#1e293b" stroke-width="2" />
    <line x1="20" y1="246" x2="740" y2="246" stroke="#38bdf8" stroke-opacity="0.25"
          stroke-width="2" stroke-dasharray="28 32" stroke-dashoffset="${roadDashOffset.toFixed(1)}" />

    <!-- Thermal Halo Under Battery Pack -->
    <ellipse cx="380" cy="182" rx="165" ry="38" fill="url(#thermalGlow)" />

    <!-- EV Aerodynamic Side-Cutaway Body -->
    <path d="M 105 180
             Q 102 145 142 132
             L 230 116
             Q 288 76 392 75
             Q 485 75 556 112
             L 634 128
             Q 664 138 662 178
             L 636 184
             L 124 184 Z"
          fill="url(#bodyGrad)" stroke="${twinAlarm || hardAlarm ? '#f87171' : '#38bdf8'}"
          stroke-width="2" stroke-opacity="0.75" />

    <!-- Cabin Glass Canopy -->
    <path d="M 248 117 Q 295 84 390 83 Q 468 83 530 114 Z"
          fill="url(#glassGrad)" stroke="#38bdf8" stroke-opacity="0.35" stroke-width="1.3" />

    <!-- Headlight & Taillight -->
    <path d="M 638 134 L 657 141 L 642 146 Z" fill="#e0f2fe" />
    <path d="M 110 144 L 126 140 L 124 148 Z" fill="#f87171" />

    <!-- Front Cooling Louvers / Thermal Radiator -->
    <g transform="translate(600, 146)">
      <rect x="0" y="0" width="26" height="24" rx="4" fill="#0b1324"
            stroke="${showCoolBeacon ? '#f87171' : '#38bdf8'}" stroke-width="1.5" />
      <line x1="5" y1="6" x2="21" y2="6" stroke="${showCoolBeacon ? '#fbbf24' : '#64748b'}" stroke-width="2" />
      <line x1="5" y1="12" x2="21" y2="12" stroke="${showCoolBeacon ? '#fbbf24' : '#64748b'}" stroke-width="2" />
      <line x1="5" y1="18" x2="21" y2="18" stroke="${showCoolBeacon ? '#fbbf24' : '#64748b'}" stroke-width="2" />
    </g>

    <!-- Underfloor Skateboard Battery Pack -->
    <rect x="255" y="152" width="234" height="30" rx="6" fill="#070d19" stroke="${packColor}" stroke-width="1.8" />
    <rect x="269" y="157" width="${socWidth.toFixed(1)}" height="20" rx="4" fill="${packColor}" fill-opacity="0.75" />
    <!-- Cell divider ribs -->
    ${[0,1,2,3,4,5,6,7].map(i => `<line x1="${285 + i * 24}" y1="156" x2="${285 + i * 24}" y2="178" stroke="#070d19" stroke-width="1.5" />`).join("")}

    <!-- Highlighted 2.5 Ah Reference Cell -->
    <rect x="357" y="154" width="24" height="26" rx="3" fill="none"
          stroke="${showShortBeacon ? '#ef4444' : '#ffffff'}" stroke-width="1.8" />

    <!-- Rear & Front Electric Motors -->
    <circle cx="195" cy="186" r="14" fill="#0b1324" stroke="${flowColor}" stroke-width="2" />
    <text x="195" y="190" text-anchor="middle" fill="#cbd5e1" font-size="9" font-family="monospace">M1</text>
    <circle cx="565" cy="186" r="14" fill="#0b1324" stroke="${flowColor}" stroke-width="2" />
    <text x="565" y="190" text-anchor="middle" fill="#cbd5e1" font-size="9" font-family="monospace">M2</text>

    <!-- HV Energy Flow Bus -->
    <line x1="209" y1="168" x2="254" y2="168" stroke="${flowColor}" stroke-width="3"
          stroke-dasharray="7 5" stroke-dashoffset="${isRegen ? (phase * 1.5).toFixed(1) : (-phase * 1.5).toFixed(1)}" />
    <line x1="489" y1="168" x2="551" y2="168" stroke="${flowColor}" stroke-width="3"
          stroke-dasharray="7 5" stroke-dashoffset="${isRegen ? (-phase * 1.5).toFixed(1) : (phase * 1.5).toFixed(1)}" />

    <!-- Wheels with Rotating Spokes -->
    ${[195, 565].map(cx => `
      <g transform="translate(${cx}, 190)">
        <circle cx="0" cy="0" r="32" fill="#090d16" stroke="#334155" stroke-width="3" />
        <circle cx="0" cy="0" r="20" fill="#111b2e" stroke="#475569" stroke-width="1.5" />
        <g transform="rotate(${wheelAngle.toFixed(1)})">
          <line x1="-17" y1="0" x2="17" y2="0" stroke="#94a3b8" stroke-width="2.5" />
          <line x1="0" y1="-17" x2="0" y2="17" stroke="#94a3b8" stroke-width="2.5" />
          <line x1="-12" y1="-12" x2="12" y2="12" stroke="#64748b" stroke-width="1.6" />
          <line x1="-12" y1="12" x2="12" y2="-12" stroke="#64748b" stroke-width="1.6" />
        </g>
        <circle cx="0" cy="0" r="5" fill="#38bdf8" />
      </g>
    `).join("")}

    <!-- Floating Digital Twin Telemetry Callouts -->
    <g font-family="monospace" font-size="11">
      <rect x="24" y="16" width="212" height="62" rx="8" fill="#0b1324" fill-opacity="0.92" stroke="#1e293b" />
      <text x="36" y="34" fill="#38bdf8" font-weight="700">DIGITAL TWIN OBSERVER</text>
      <text x="36" y="51" fill="#e2e8f0">SOC: ${socPct.toFixed(1)}% · R₀: ${r0Mohm.toFixed(1)} mΩ</text>
      <text x="36" y="67" fill="#94a3b8">V: ${voltageV.toFixed(3)} V · ${flowLabel}</text>

      <rect x="524" y="16" width="212" height="62" rx="8" fill="#0b1324" fill-opacity="0.92"
            stroke="${twinAlarm ? '#ef4444' : '#1e293b'}" />
      <text x="536" y="34" fill="${twinAlarm ? '#f87171' : '#34d399'}" font-weight="700">
        ${twinAlarm ? 'TWIN FAULT DETECTED' : 'THERMAL &amp; FAULT GUARD'}
      </text>
      <text x="536" y="51" fill="#e2e8f0">Cell: ${tempC.toFixed(1)} °C · Twin: ${tempTwinC.toFixed(1)} °C</text>
      <text x="536" y="67" fill="#94a3b8">Fixed BMS: ${hardAlarm ? 'TRIPPED' : 'Still Silent'}</text>
    </g>

    <!-- Fault Beacons on Specific Vehicle Subsystems -->
    ${showShortBeacon ? `
      <g>
        <circle cx="369" cy="167" r="22" fill="none" stroke="#ef4444" stroke-width="2.5" opacity="${pulseOpacity.toFixed(2)}" />
        <text x="369" y="132" text-anchor="middle" fill="#f87171" font-family="monospace" font-size="11" font-weight="700">
          ▲ CELL INTERNAL SHORT (20 Ω)
        </text>
      </g>` : ""}
    ${showCoolBeacon ? `
      <g>
        <circle cx="613" cy="158" r="22" fill="none" stroke="#f59e0b" stroke-width="2.5" opacity="${pulseOpacity.toFixed(2)}" />
        <text x="595" y="108" text-anchor="middle" fill="#fbbf24" font-family="monospace" font-size="11" font-weight="700">
          ▲ COOLING LOSS (-80% hA)
        </text>
      </g>` : ""}
    ${showVoltBeacon ? `
      <g>
        <circle cx="268" cy="167" r="20" fill="none" stroke="#a78bfa" stroke-width="2.5" opacity="${pulseOpacity.toFixed(2)}" />
        <text x="275" y="132" text-anchor="middle" fill="#c4b5fd" font-family="monospace" font-size="11" font-weight="700">
          ▲ VOLTAGE SENSOR BIAS (+60 mV)
        </text>
      </g>` : ""}
  </svg>`;
}

export function renderChargingBayScene(container, fixedSample, adaptiveSample, tempLimitC, summary) {
  function carBaySvg(title, badgeText, badgeClass, sample, peakT, totalMin, avgI, isHot) {
    const soc = sample.soc_pct;
    const temp = sample.temp_c;
    const cur = sample.current_a;
    const volt = sample.voltage_v;
    const packColor = tempToColor(temp);
    const socW = Math.max(4, Math.min(130, (soc / 100) * 130));

    return `
      <div class="bay-unit ${isHot ? 'hot' : 'cool'}">
        <div class="card-head">
          <h3>${title}</h3>
          <span class="agent-badge ${badgeClass}">${badgeText}</span>
        </div>
        <svg viewBox="0 0 420 145" width="100%" height="145" role="img" aria-label="${title} EV charging bay">
          <rect x="10" y="18" width="46" height="96" rx="6" fill="#070d19" stroke="${isHot ? '#f87171' : '#34d399'}" stroke-width="1.6" />
          <text x="33" y="42" text-anchor="middle" fill="#94a3b8" font-family="monospace" font-size="10">EVSE</text>
          <text x="33" y="64" text-anchor="middle" fill="${isHot ? '#f87171' : '#34d399'}" font-family="monospace" font-size="11" font-weight="700">${cur.toFixed(2)}A</text>
          <path d="M 56 82 Q 86 82 104 92" fill="none" stroke="${isHot ? '#f59e0b' : '#34d399'}" stroke-width="3" stroke-dasharray="6 4" />

          <!-- EV Chassis -->
          <path d="M 96 108 Q 98 84 126 74 L 185 62 Q 222 40 282 40 Q 332 40 368 64 L 395 76 Q 408 84 406 108 Z"
                fill="#0f172a" stroke="${packColor}" stroke-width="1.6" />
          <rect x="172" y="84" width="138" height="22" rx="4" fill="#060a13" stroke="${packColor}" stroke-width="1.4" />
          <rect x="176" y="87" width="${socW.toFixed(1)}" height="16" rx="3" fill="${packColor}" fill-opacity="0.82" />
          <circle cx="144" cy="112" r="18" fill="#060a13" stroke="#475569" stroke-width="2" />
          <circle cx="352" cy="112" r="18" fill="#060a13" stroke="#475569" stroke-width="2" />

          <text x="241" y="24" text-anchor="middle" fill="${packColor}" font-family="monospace" font-size="12" font-weight="700">
            SOC ${soc.toFixed(1)}% · T = ${temp.toFixed(1)} °C · V = ${volt.toFixed(2)} V
          </text>
        </svg>
        <div class="bay-metrics">
          <span>Peak Temp: <strong class="${temp > tempLimitC ? 'red' : 'emerald'}">${peakT.toFixed(1)} °C</strong></span>
          <span>Time: <strong>${totalMin.toFixed(1)} min</strong></span>
          <span>Avg Current: <strong>${avgI.toFixed(2)} A</strong></span>
        </div>
      </div>
    `;
  }

  container.innerHTML =
    carBaySvg(
      "Conventional Fixed CC-CV (3.75 A)",
      summary.fixed.peak_temp_c > tempLimitC ? "OVERHEATS LIMIT" : "Fixed Profile",
      summary.fixed.peak_temp_c > tempLimitC ? "err" : "warn",
      fixedSample,
      summary.fixed.peak_temp_c,
      summary.fixed.charging_time_min,
      summary.fixed.avg_current_a,
      fixedSample.temp_c > tempLimitC
    ) +
    carBaySvg(
      "Digital Twin Adaptive Controller",
      `HELD ≤ ${tempLimitC.toFixed(1)} °C`,
      "ok",
      adaptiveSample,
      summary.adaptive.peak_temp_c,
      summary.adaptive.charging_time_min,
      summary.adaptive.avg_current_a,
      false
    );
}
