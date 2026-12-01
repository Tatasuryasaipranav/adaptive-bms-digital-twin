/**
 * Lightweight HiDPI HTML5 Canvas charting utilities for the EV Digital Twin Cockpit.
 */

function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  if (!canvas.dataset.baseHeight) {
    canvas.dataset.baseHeight = canvas.getAttribute("height") || "240";
  }
  const cssW = canvas.clientWidth || Number(canvas.getAttribute("width")) || 640;
  const cssH = Number(canvas.dataset.baseHeight) || 240;
  canvas.style.height = `${cssH}px`;
  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);
  return { ctx, w: cssW, h: cssH };
}

export function drawLineChart(canvas, opts) {
  const {
    seriesList, // [{ label, color, dash, points: [{x, y}] }]
    xLabel = "Time (min)",
    yMin = null,
    yMax = null,
    cursorX = null,
    thresholdY = null,
    thresholdColor = "#f87171",
    vLineX = null,
    legendEl = null,
  } = opts;

  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { top: 14, right: 16, bottom: 28, left: 48 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  let xMin = Infinity;
  let xMax = -Infinity;
  let dataYMin = Infinity;
  let dataYMax = -Infinity;

  for (const s of seriesList) {
    for (const p of s.points) {
      if (p.x < xMin) xMin = p.x;
      if (p.x > xMax) xMax = p.x;
      if (p.y < dataYMin) dataYMin = p.y;
      if (p.y > dataYMax) dataYMax = p.y;
    }
  }
  if (!Number.isFinite(xMin)) return;
  if (xMax <= xMin) xMax = xMin + 1;

  let loY = yMin !== null ? yMin : dataYMin;
  let hiY = yMax !== null ? yMax : dataYMax;
  if (thresholdY !== null) {
    loY = Math.min(loY, thresholdY);
    hiY = Math.max(hiY, thresholdY);
  }
  if (hiY - loY < 1e-6) {
    loY -= 1;
    hiY += 1;
  } else if (yMin === null || yMax === null) {
    const margin = (hiY - loY) * 0.08;
    if (yMin === null) loY -= margin;
    if (yMax === null) hiY += margin;
  }

  const mapX = (x) => pad.left + ((x - xMin) / (xMax - xMin)) * plotW;
  const mapY = (y) => pad.top + (1 - (y - loY) / (hiY - loY)) * plotH;

  // Grid & axes
  ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
  ctx.lineWidth = 1;
  ctx.font = "11px monospace";
  ctx.fillStyle = "#94a3b8";

  const yTicks = 4;
  for (let i = 0; i <= yTicks; i++) {
    const val = loY + ((hiY - loY) * i) / yTicks;
    const py = mapY(val);
    ctx.beginPath();
    ctx.moveTo(pad.left, py);
    ctx.lineTo(pad.left + plotW, py);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(Math.abs(val) >= 100 ? val.toFixed(0) : val.toFixed(1), pad.left - 6, py);
  }

  const xTicks = 5;
  for (let i = 0; i <= xTicks; i++) {
    const val = xMin + ((xMax - xMin) * i) / xTicks;
    const px = mapX(val);
    ctx.beginPath();
    ctx.moveTo(px, pad.top);
    ctx.lineTo(px, pad.top + plotH);
    ctx.stroke();
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(val.toFixed(0), px, pad.top + plotH + 6);
  }

  ctx.textAlign = "right";
  ctx.fillStyle = "#64748b";
  ctx.fillText(xLabel, pad.left + plotW, h - 10);

  // Optional horizontal threshold
  if (thresholdY !== null) {
    const ty = mapY(thresholdY);
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = thresholdColor;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(pad.left, ty);
    ctx.lineTo(pad.left + plotW, ty);
    ctx.stroke();
    ctx.restore();
  }

  // Optional vertical fault onset line
  if (vLineX !== null && vLineX >= xMin && vLineX <= xMax) {
    const vx = mapX(vLineX);
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(vx, pad.top);
    ctx.lineTo(vx, pad.top + plotH);
    ctx.stroke();
    ctx.restore();
  }

  // Series lines
  for (const s of seriesList) {
    if (!s.points.length) continue;
    ctx.save();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 2;
    if (s.dash) ctx.setLineDash(s.dash);
    ctx.beginPath();
    s.points.forEach((p, idx) => {
      const px = mapX(p.x);
      const py = mapY(p.y);
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.restore();
  }

  // Active playback cursor
  if (cursorX !== null && cursorX >= xMin && cursorX <= xMax) {
    const cx = mapX(cursorX);
    ctx.save();
    ctx.strokeStyle = "rgba(248, 250, 252, 0.55)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(cx, pad.top);
    ctx.lineTo(cx, pad.top + plotH);
    ctx.stroke();
    ctx.restore();
  }

  if (legendEl) {
    legendEl.innerHTML = seriesList
      .map(
        (s) =>
          `<span class="legend-item"><span class="legend-swatch" style="background:${s.color}"></span>${s.label}</span>`
      )
      .join("");
  }
}

export function drawScatterParityChart(canvas, points) {
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { top: 16, right: 16, bottom: 30, left: 46 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const lo = 64;
  const hi = 102;
  const mapX = (v) => pad.left + ((v - lo) / (hi - lo)) * plotW;
  const mapY = (v) => pad.top + (1 - (v - lo) / (hi - lo)) * plotH;

  ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
  ctx.font = "11px monospace";
  ctx.fillStyle = "#94a3b8";

  for (let v = 65; v <= 100; v += 5) {
    const py = mapY(v);
    const px = mapX(v);
    ctx.beginPath();
    ctx.moveTo(pad.left, py);
    ctx.lineTo(pad.left + plotW, py);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(px, pad.top);
    ctx.lineTo(px, pad.top + plotH);
    ctx.stroke();
    if (v % 10 === 0 || v === 65) {
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(String(v), pad.left - 6, py);
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(String(v), px, pad.top + plotH + 6);
    }
  }

  // Ideal y = x line
  ctx.save();
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = "#f87171";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(mapX(lo), mapY(lo));
  ctx.lineTo(mapX(hi), mapY(hi));
  ctx.stroke();
  ctx.restore();

  ctx.fillStyle = "rgba(56, 189, 248, 0.55)";
  for (const pt of points) {
    ctx.beginPath();
    ctx.arc(mapX(pt.true_soh), mapY(pt.pred_soh), 2.7, 0, Math.PI * 2);
    ctx.fill();
  }
}

export function drawRulChart(canvas, rulData) {
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { top: 16, right: 16, bottom: 30, left: 46 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const xMin = 0;
  const xMax = 800;
  const yMin = 70;
  const yMax = 102;
  const mapX = (x) => pad.left + ((x - xMin) / (xMax - xMin)) * plotW;
  const mapY = (y) => pad.top + (1 - (y - yMin) / (yMax - yMin)) * plotH;

  ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
  ctx.font = "11px monospace";
  ctx.fillStyle = "#94a3b8";

  for (let y = 70; y <= 100; y += 5) {
    const py = mapY(y);
    ctx.beginPath();
    ctx.moveTo(pad.left, py);
    ctx.lineTo(pad.left + plotW, py);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(String(y), pad.left - 6, py);
  }
  for (let x = 0; x <= 800; x += 100) {
    const px = mapX(x);
    ctx.beginPath();
    ctx.moveTo(px, pad.top);
    ctx.lineTo(px, pad.top + plotH);
    ctx.stroke();
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(String(x), px, pad.top + plotH + 6);
  }

  // 85% EOL dashed limit
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "#fbbf24";
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(mapX(0), mapY(85));
  ctx.lineTo(mapX(800), mapY(85));
  ctx.stroke();
  ctx.restore();

  // True SOH curve
  ctx.strokeStyle = "#f1f5f9";
  ctx.lineWidth = 2;
  ctx.beginPath();
  rulData.curves.forEach((p, idx) => {
    if (idx === 0) ctx.moveTo(mapX(p.cycle), mapY(p.true_soh));
    else ctx.lineTo(mapX(p.cycle), mapY(p.true_soh));
  });
  ctx.stroke();

  // Fitted forecast curve
  ctx.save();
  ctx.setLineDash([6, 4]);
  ctx.strokeStyle = "#34d399";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  rulData.curves.forEach((p, idx) => {
    if (idx === 0) ctx.moveTo(mapX(p.cycle), mapY(p.fit_soh));
    else ctx.lineTo(mapX(p.cycle), mapY(p.fit_soh));
  });
  ctx.stroke();
  ctx.restore();

  // Observed ML SOH dots
  ctx.fillStyle = "#38bdf8";
  for (const o of rulData.observed) {
    ctx.beginPath();
    ctx.arc(mapX(o.cycle), mapY(o.soh), 3.3, 0, Math.PI * 2);
    ctx.fill();
  }
}
