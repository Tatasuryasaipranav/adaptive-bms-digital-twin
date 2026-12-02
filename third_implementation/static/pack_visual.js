/**
 * Interactive EV Vehicle + 12-Cell Monitoring String Cutaway & Balancing Heatmap SVG.
 */

function tempColor(t) {
  if (t >= 44) return "#ef4444";
  if (t >= 36) return "#f59e0b";
  if (t <= 4) return "#60a5fa";
  return "#34d399";
}

export function renderPackVisual(container, frame, summary, phase = 0) {
  const cells = frame.cells || [];
  const speed = frame.speed_kmh || 0;
  const kw = frame.pack_kw || 0;
  const isRegen = kw < -0.5;
  const flowColor = isRegen ? "#34d399" : kw > 1.0 ? "#38bdf8" : "#64748b";
  const wheelDeg = (phase * (speed / 16)) % 360;
  const roadOff = -(phase * (speed / 6)) % 60;
  const faultActive = summary.fault_type !== "none" && frame.t_s >= summary.fault_onset_s;

  const cellBoxes = cells
    .map((c, idx) => {
      const x = 44 + idx * 56;
      const fillH = Math.max(4, Math.min(48, (c.soc / 100) * 48));
      const col = tempColor(c.t);
      const isRef = c.cell === 7;
      const balArrow =
        Math.abs(c.bal_a) > 0.05
          ? `<text x="${x + 23}" y="228" text-anchor="middle" fill="${c.bal_a > 0 ? '#fbbf24' : '#38bdf8'}" font-size="9" font-family="monospace">${c.bal_a > 0 ? '▼' : '▲'}${Math.abs(c.bal_a).toFixed(1)}A</text>`
          : "";

      return `
        <g>
          <rect x="${x}" y="156" width="46" height="54" rx="4" fill="#060b15"
                stroke="${isRef && faultActive ? '#ef4444' : isRef ? '#ffffff' : col}" stroke-width="${isRef ? 2 : 1.3}" />
          <rect x="${x + 3}" y="${207 - fillH}" width="40" height="${fillH.toFixed(1)}" rx="2" fill="${col}" fill-opacity="0.72" />
          <text x="${x + 23}" y="170" text-anchor="middle" fill="#f1f5f9" font-size="9" font-family="monospace" font-weight="700">C${c.cell}</text>
          <text x="${x + 23}" y="184" text-anchor="middle" fill="#e2e8f0" font-size="9" font-family="monospace">${c.v.toFixed(2)}V</text>
          <text x="${x + 23}" y="198" text-anchor="middle" fill="#cbd5e1" font-size="8.5" font-family="monospace">${c.soc.toFixed(0)}%</text>
          ${balArrow}
        </g>
      `;
    })
    .join("");

  container.innerHTML = `
  <svg viewBox="0 0 760 250" width="100%" height="245" role="img" aria-label="EV Vehicle and 12-Cell Monitoring String">
    <rect x="0" y="122" width="760" height="16" fill="#050912" />
    <line x1="20" y1="130" x2="740" y2="130" stroke="#38bdf8" stroke-opacity="0.25" stroke-width="2" stroke-dasharray="26 30" stroke-dashoffset="${roadOff.toFixed(1)}" />

    <!-- EV Chassis Silhouette -->
    <path d="M 185 104 Q 186 78 218 68 L 290 54 Q 338 24 422 24 Q 492 24 544 54 L 606 68 Q 626 78 624 104 Z"
          fill="#111d34" stroke="${faultActive ? '#f87171' : '#38bdf8'}" stroke-width="1.8" />
    <path d="M 304 54 Q 345 30 420 30 Q 480 30 526 52 Z" fill="#0ea5e9" fill-opacity="0.16" />

    <!-- Pack Energy Flow -->
    <rect x="295" y="86" width="190" height="18" rx="4" fill="#060b15" stroke="${flowColor}" stroke-width="1.5" />
    <line x1="245" y1="95" x2="294" y2="95" stroke="${flowColor}" stroke-width="2.5" stroke-dasharray="6 4" stroke-dashoffset="${isRegen ? (phase * 1.5).toFixed(1) : (-phase * 1.5).toFixed(1)}" />
    <line x1="486" y1="95" x2="546" y2="95" stroke="${flowColor}" stroke-width="2.5" stroke-dasharray="6 4" stroke-dashoffset="${isRegen ? (-phase * 1.5).toFixed(1) : (phase * 1.5).toFixed(1)}" />

    <!-- Wheels -->
    ${[250, 558].map((cx) => `
      <g transform="translate(${cx}, 108)">
        <circle cx="0" cy="0" r="20" fill="#070c16" stroke="#475569" stroke-width="2.5" />
        <g transform="rotate(${wheelDeg.toFixed(1)})">
          <line x1="-13" y1="0" x2="13" y2="0" stroke="#94a3b8" stroke-width="2" />
          <line x1="0" y1="-13" x2="0" y2="13" stroke="#94a3b8" stroke-width="2" />
        </g>
        <circle cx="0" cy="0" r="4" fill="#38bdf8" />
      </g>
    `).join("")}

    <!-- Live Readouts -->
    <g font-family="monospace" font-size="11">
      <text x="24" y="34" fill="#38bdf8" font-weight="700">${isRegen ? 'REGEN BRAKING' : kw > 1 ? 'PROPULSION' : 'IDLE / COAST'}</text>
      <text x="24" y="52" fill="#e2e8f0">${frame.pack_v.toFixed(0)} V Bus · ${kw.toFixed(1)} kW</text>
      <text x="24" y="70" fill="#94a3b8">Balancing: ${summary.balance_mode.toUpperCase()}</text>

      <text x="736" y="34" text-anchor="end" fill="#e2e8f0" font-weight="700">Cell #7 Monitored (Weak/Ref)</text>
      <text x="736" y="52" text-anchor="end" fill="#34d399">ΔV Spread: ${frame.v_spread_mv.toFixed(1)} mV</text>
      <text x="736" y="70" text-anchor="end" fill="#fbbf24">T_max: ${frame.t_max.toFixed(1)} °C</text>
    </g>

    <!-- 12-Cell Series String Heatmap -->
    <text x="44" y="148" fill="#94a3b8" font-size="10.5" font-family="monospace">12-CELL SERIES MONITORING STRING (V · SOC% · BALANCING CURRENT)</text>
    ${cellBoxes}
  </svg>`;
}
