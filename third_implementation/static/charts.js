/**
 * HiDPI Canvas chart renderer (fixed dataset.baseHeight to prevent resize feedback loops).
 */

function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  if (!canvas.dataset.baseHeight) {
    canvas.dataset.baseHeight = canvas.getAttribute("height") || "220";
  }
  const cssW = canvas.clientWidth || Number(canvas.getAttribute("width")) || 640;
  const cssH = Number(canvas.dataset.baseHeight) || 220;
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
    seriesList,
    xLabel = "Time (s)",
    yMin = null,
    yMax = null,
    cursorX = null,
    vLineX = null,
    thresholdY = null,
    legendEl = null,
  } = opts;

  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { top: 14, right: 16, bottom: 26, left: 48 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  let xMin = Infinity;
  let xMax = -Infinity;
  let dMin = Infinity;
  let dMax = -Infinity;
  for (const s of seriesList) {
    for (const p of s.points) {
      if (p.x < xMin) xMin = p.x;
      if (p.x > xMax) xMax = p.x;
      if (p.y < dMin) dMin = p.y;
      if (p.y > dMax) dMax = p.y;
    }
  }
  if (!Number.isFinite(xMin)) return;
  if (xMax <= xMin) xMax = xMin + 1;

  let loY = yMin !== null ? yMin : dMin;
  let hiY = yMax !== null ? yMax : dMax;
  if (thresholdY !== null) {
    loY = Math.min(loY, thresholdY);
    hiY = Math.max(hiY, thresholdY);
  }
  if (hiY - loY < 1e-6) {
    loY -= 1;
    hiY += 1;
  } else if (yMin === null || yMax === null) {
    const m = (hiY - loY) * 0.08;
    if (yMin === null) loY -= m;
    if (yMax === null) hiY += m;
  }

  const mapX = (x) => pad.left + ((x - xMin) / (xMax - xMin)) * plotW;
  const mapY = (y) => pad.top + (1 - (y - loY) / (hiY - loY)) * plotH;

  ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
  ctx.lineWidth = 1;
  ctx.font = "11px monospace";
  ctx.fillStyle = "#94a3b8";

  for (let i = 0; i <= 4; i++) {
    const val = loY + ((hiY - loY) * i) / 4;
    const py = mapY(val);
    ctx.beginPath();
    ctx.moveTo(pad.left, py);
    ctx.lineTo(pad.left + plotW, py);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(Math.abs(val) >= 100 ? val.toFixed(0) : val.toFixed(1), pad.left - 6, py);
  }

  for (let i = 0; i <= 5; i++) {
    const val = xMin + ((xMax - xMin) * i) / 5;
    const px = mapX(val);
    ctx.beginPath();
    ctx.moveTo(px, pad.top);
    ctx.lineTo(px, pad.top + plotH);
    ctx.stroke();
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(val.toFixed(0), px, pad.top + plotH + 5);
  }

  ctx.textAlign = "right";
  ctx.fillStyle = "#64748b";
  ctx.fillText(xLabel, pad.left + plotW, h - 10);

  if (thresholdY !== null) {
    const ty = mapY(thresholdY);
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = "#f87171";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(pad.left, ty);
    ctx.lineTo(pad.left + plotW, ty);
    ctx.stroke();
    ctx.restore();
  }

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

  if (cursorX !== null && cursorX >= xMin && cursorX <= xMax) {
    const cx = mapX(cursorX);
    ctx.save();
    ctx.strokeStyle = "rgba(248, 250, 252, 0.6)";
    ctx.lineWidth = 1.3;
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
