/**
 * Real-Time Logit Lens Observatory Renderer (HiDPI Canvas2D).
 *
 * Projects every transformer layer's residual stream through final norm + lm_head
 * so you can watch the predicted next token crystallize across network depth.
 *
 * Modes:
 * - "cascade": Current-token layer-by-layer crystallization cascade (L0 -> L_{N-1})
 *   with Top-1..Top-4 candidate pills, target rank badges, crystallization lock marker,
 *   synchronized depth curves (p(target), Entropy H, KL -> Final), and wheel zoom/pan.
 * - "grid": Classic nostalgebraist Token x Layer Logit Lens matrix across the session
 *   timeline, shaded by Match/Prob, Entropy, or KL divergence, with click-to-scrub & solo.
 *
 * Also exports `drawLensSparkline()` for the compact ambient sparkline in NEXT-TOKEN PROBS.
 */

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

export function formatLensToken(raw) {
  if (raw === null || raw === undefined) return "∅";
  if (raw === "\n") return "↵";
  if (raw === "\n\n") return "↵↵";
  if (raw === " ") return "␣";
  return String(raw).replace(/\n/g, "↵").replace(/^ /, "·");
}

function sampleHeatColor(t, scheme) {
  const u = clamp(t, 0, 1);
  if (scheme === "match") {
    // Target match: deep forest -> vivid emerald -> luminous gold
    if (u < 0.55) {
      const k = u / 0.55;
      return [lerp(12, 34, k), lerp(48, 210, k), lerp(44, 152, k)];
    }
    const k = (u - 0.55) / 0.45;
    return [lerp(34, 255, k), lerp(210, 212, k), lerp(152, 92, k)];
  }
  if (scheme === "competing") {
    // Non-target contender: deep slate-navy -> electric cyan-blue
    if (u < 0.6) {
      const k = u / 0.6;
      return [lerp(14, 28, k), lerp(20, 74, k), lerp(36, 128, k)];
    }
    const k = (u - 0.6) / 0.4;
    return [lerp(28, 64, k), lerp(74, 184, k), lerp(128, 238, k)];
  }
  if (scheme === "entropy") {
    // Low entropy (sharp/confident) = bright emerald-cyan, high entropy = deep indigo-violet
    if (u < 0.5) {
      const k = u / 0.5;
      return [lerp(36, 98, k), lerp(224, 118, k), lerp(196, 232, k)];
    }
    const k = (u - 0.5) / 0.5;
    return [lerp(98, 42, k), lerp(118, 22, k), lerp(232, 84, k)];
  }
  // "kl": low KL (converged) = emerald-cyan, high KL = warm amber-crimson
  if (u < 0.45) {
    const k = u / 0.45;
    return [lerp(34, 62, k), lerp(218, 178, k), lerp(164, 238, k)];
  }
  const k = (u - 0.45) / 0.55;
  return [lerp(62, 248, k), lerp(178, 128, k), lerp(238, 64, k)];
}

function rgba(rgb, a = 1) {
  return `rgba(${Math.round(rgb[0])},${Math.round(rgb[1])},${Math.round(rgb[2])},${a.toFixed(3)})`;
}

function drawTruncatedText(ctx, text, x, y, maxW, align = "left") {
  if (maxW < 8) return;
  ctx.textAlign = align;
  let s = text;
  if (ctx.measureText(s).width <= maxW) {
    ctx.fillText(s, x, y);
    return;
  }
  while (s.length > 1 && ctx.measureText(s + "…").width > maxW) {
    s = s.slice(0, -1);
  }
  ctx.fillText(s + "…", x, y);
}

export class LogitLensRenderer {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onHover = opts.onHover || null;
    this.onLayerClick = opts.onLayerClick || null;
    this.onCellClick = opts.onCellClick || null;
    this.onViewportChange = opts.onViewportChange || null;

    this.displayMode = "cascade"; // "cascade" | "grid"
    this.colorMetric = "prob";    // "prob" | "entropy" | "kl"
    this.selectedLayer = -1;
    this.loopInfo = null;

    this.frames = [];
    this.viewIndex = -1;
    this.currentFrame = null;

    // Interactive zoom/pan state
    // Cascade: vertical zoomY & panY; Grid: horizontal zoomX & panX
    this.zoomY = 1.0;
    this.panY = 0.0;
    this.gridZoomX = 1.0;
    this.gridPanX = 1.0; // 1.0 = anchored to rightmost (latest) tokens

    this.hoverInfo = null;
    this._dragging = false;
    this._dragMoved = false;
    this._lastX = 0;
    this._lastY = 0;

    this._bindEvents();
    this.resize();
  }

  _emitViewportChange() {
    if (this.onViewportChange) {
      this.onViewportChange({
        displayMode: this.displayMode,
        zoomY: this.zoomY,
        panY: this.panY,
      });
    }
  }

  setState(frames, viewIndex) {
    this.frames = frames || [];
    this.viewIndex = viewIndex;
    this.currentFrame =
      viewIndex >= 0 && viewIndex < this.frames.length ? this.frames[viewIndex] : null;
    this.render();
  }

  resetView() {
    this.zoomY = 1.0;
    this.panY = 0.0;
    this.gridZoomX = 1.0;
    this.gridPanX = 1.0;
    this._emitViewportChange();
    this.render();
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(2, Math.floor(rect.width * dpr));
    const h = Math.max(2, Math.floor(rect.height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    this.render();
  }

  _getLayout(w, h) {
    const padTop = 24;
    const padBottom = 58;
    const padLeft = 8;
    const padRight = 10;
    const plotW = Math.max(20, w - padLeft - padRight);
    const plotH = Math.max(20, h - padTop - padBottom);
    return { padTop, padBottom, padLeft, padRight, plotW, plotH };
  }

  _getVisibleLayerRange(nLayers) {
    const visFrac = 1.0 / this.zoomY;
    const maxPan = Math.max(0, 1.0 - visFrac);
    this.panY = clamp(this.panY, 0, maxPan);
    const startFrac = this.panY;
    const endFrac = startFrac + visFrac;
    return { startFrac, endFrac, visFrac };
  }

  _getGridTokenRange(nFrames, plotW) {
    if (nFrames <= 0) return { startIdx: 0, count: 0, cellW: plotW };
    const minCell = 28;
    const maxVisible = Math.max(1, Math.floor((plotW / minCell) / this.gridZoomX));
    const count = Math.min(nFrames, Math.max(1, maxVisible));
    const maxStart = Math.max(0, nFrames - count);
    this.gridPanX = clamp(this.gridPanX, 0, 1);
    const startIdx = Math.round(this.gridPanX * maxStart);
    const cellW = plotW / count;
    return { startIdx, count, cellW, maxStart };
  }

  render() {
    if (!this.ctx || this.canvas.width < 2 || this.canvas.height < 2) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = this.canvas.width / dpr;
    const h = this.canvas.height / dpr;
    const ctx = this.ctx;

    ctx.save();
    ctx.scale(dpr, dpr);

    // Obsidian background
    ctx.fillStyle = "#060910";
    ctx.fillRect(0, 0, w, h);

    const lens = this.currentFrame && this.currentFrame.meta && this.currentFrame.meta.logit_lens;
    if (!lens || !lens.topk_tokens || !lens.topk_tokens.length) {
      ctx.fillStyle = "rgba(138, 153, 181, 0.72)";
      ctx.font = '12px ui-monospace, "JetBrains Mono", Menlo, monospace';
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(
        "Press Generate to watch the predicted token crystallize layer-by-layer through norm + lm_head",
        w * 0.5,
        h * 0.5
      );
      ctx.restore();
      return;
    }

    if (this.displayMode === "grid") {
      this._renderGrid(ctx, w, h);
    } else {
      this._renderCascade(ctx, w, h, lens);
    }

    ctx.restore();
  }

  _renderCascade(ctx, w, h, lens) {
    const { padTop, padLeft, plotW, plotH } = this._getLayout(w, h);
    const L = lens.topk_tokens.length;
    const targetId = lens.target_id;
    const cLayer = lens.crystallize_layer ?? L - 1;
    const { startFrac, endFrac } = this._getVisibleLayerRange(L);

    const gap = 12;
    const leftW = Math.floor(plotW * 0.64);
    const rightX = padLeft + leftW + gap;
    const rightW = Math.max(80, plotW - leftW - gap);

    // Column headers (Left: Top-K Cascade)
    const rankColW = Math.min(54, Math.max(38, leftW * 0.1));
    const tokAreaW = leftW - rankColW - 4;
    const colFracs = [0.37, 0.24, 0.20, 0.19];
    const colXs = [];
    const colWs = [];
    let cx = padLeft;
    for (let k = 0; k < colFracs.length; k++) {
      colXs.push(cx);
      const cw = Math.floor(tokAreaW * colFracs[k]) - 2;
      colWs.push(Math.max(24, cw));
      cx += Math.floor(tokAreaW * colFracs[k]);
    }
    const rankX = padLeft + tokAreaW + 4;

    ctx.font = '600 9.5px ui-monospace, "JetBrains Mono", Menlo, monospace';
    ctx.textBaseline = "middle";
    ctx.fillStyle = "rgba(138, 153, 181, 0.85)";
    const headers = ["TOP-1 PRED", "#2", "#3", "#4"];
    for (let k = 0; k < headers.length; k++) {
      drawTruncatedText(ctx, headers[k], colXs[k] + 4, padTop * 0.5, colWs[k] - 4, "left");
    }
    drawTruncatedText(ctx, "RANK", rankX + rankColW - 2, padTop * 0.5, rankColW, "right");

    // Column headers (Right: Depth Curves Legend)
    ctx.fillStyle = "#2ee6a6";
    ctx.textAlign = "left";
    ctx.fillText("● p(target)", rightX + 2, padTop * 0.5);
    ctx.fillStyle = "#a884ff";
    ctx.fillText("● Entropy", rightX + 82, padTop * 0.5);
    if (rightW > 180) {
      ctx.fillStyle = "#ffbe3c";
      ctx.fillText("┄ KL", rightX + 154, padTop * 0.5);
    }

    // Clip both plots to [padTop, padTop + plotH]
    ctx.save();
    ctx.beginPath();
    ctx.rect(padLeft - 2, padTop, plotW + 4, plotH + 1);
    ctx.clip();

    const rowHeight = plotH / (L * (endFrac - startFrac));
    const showRowText = rowHeight >= 10.5;
    const textStride = rowHeight >= 10.5 ? 1 : rowHeight >= 6.5 ? 2 : 3;
    const fontSize = clamp(Math.floor(rowHeight * 0.72), 8, 11.5);

    // Draw Left Cascade Rows
    for (let l = 0; l < L; l++) {
      const f0 = l / L;
      const f1 = (l + 1) / L;
      if (f1 < startFrac || f0 > endFrac) continue;
      const y0 = padTop + ((f0 - startFrac) / (endFrac - startFrac)) * plotH;
      const rh = Math.max(1.5, ((f1 - f0) / (endFrac - startFrac)) * plotH);
      const cellH = Math.max(1, rh - (rh > 5 ? 1.5 : 0.5));
      const isSelected = l === this.selectedLayer;
      const isHovered = this.hoverInfo && this.hoverInfo.layer === l;
      const isCrystal = l === cLayer;

      const ids = lens.topk_ids[l] || [];
      const toks = lens.topk_tokens[l] || [];
      const probs = lens.topk_probs[l] || [];
      const tRank = lens.target_ranks[l] || 1;

      if (isSelected || isHovered) {
        ctx.fillStyle = isSelected ? "rgba(56, 232, 255, 0.14)" : "rgba(255, 255, 255, 0.06)";
        ctx.fillRect(padLeft - 1, y0, leftW + 2, rh);
      }

      for (let k = 0; k < Math.min(4, toks.length); k++) {
        const p = probs[k] || 0;
        const isTarget = ids[k] === targetId;
        const intensity = Math.pow(clamp(p, 0, 1), 0.55);
        const rgb = sampleHeatColor(intensity, isTarget ? "match" : "competing");

        const bx = colXs[k];
        const bw = colWs[k];
        ctx.fillStyle = rgba(rgb, isTarget ? 0.25 + 0.58 * intensity : 0.14 + 0.45 * intensity);
        ctx.fillRect(bx, y0 + 0.5, bw, cellH);

        // Probability fill strip along bottom of cell
        const barW = Math.max(1, bw * clamp(p, 0, 1));
        ctx.fillStyle = rgba(rgb, isTarget ? 0.92 : 0.72);
        ctx.fillRect(bx, y0 + 0.5 + cellH - Math.min(2, cellH * 0.25), barW, Math.min(2, cellH * 0.25));

        if (isTarget && k === 0 && rh >= 4) {
          ctx.strokeStyle = "rgba(46, 230, 166, 0.55)";
          ctx.lineWidth = 0.8;
          ctx.strokeRect(bx + 0.4, y0 + 0.9, bw - 0.8, cellH - 0.8);
        }

        const shouldDrawTxt = showRowText || isSelected || isHovered || isCrystal || l === L - 1 || (l % textStride === 0 && rh >= 6.5);
        if (shouldDrawTxt) {
          ctx.font = `${isTarget ? "600" : "400"} ${fontSize}px ui-monospace, "JetBrains Mono", Menlo, monospace`;
          ctx.textBaseline = "middle";
          ctx.fillStyle = isTarget
            ? "#f2fff8"
            : k === 0
              ? "rgba(226, 237, 252, 0.92)"
              : "rgba(176, 194, 222, 0.78)";
          const label = formatLensToken(toks[k]);
          const pctStr = k === 0 && bw > 66 ? ` ${Math.round(p * 100)}%` : "";
          drawTruncatedText(ctx, label + pctStr, bx + 4, y0 + rh * 0.5, bw - 6, "left");
        }
      }

      // Target Rank column
      if (showRowText || isSelected || isHovered || isCrystal || l === L - 1 || l % textStride === 0) {
        ctx.font = `${tRank === 1 ? "700" : "500"} ${Math.max(8, fontSize - 0.5)}px ui-monospace, "JetBrains Mono", Menlo, monospace`;
        ctx.textBaseline = "middle";
        ctx.fillStyle =
          tRank === 1
            ? "#2ee6a6"
            : tRank <= 5
              ? "#ffbe3c"
              : tRank <= 25
                ? "#38e8ff"
                : "rgba(138, 153, 181, 0.62)";
        const rankLabel = tRank > 999 ? ">999" : `#${tRank}`;
        drawTruncatedText(ctx, rankLabel, rankX + rankColW - 2, y0 + rh * 0.5, rankColW, "right");
      }
    }

    // Draw Right Depth Curves Panel
    ctx.fillStyle = "rgba(10, 14, 22, 0.88)";
    ctx.fillRect(rightX, padTop, rightW, plotH);
    ctx.strokeStyle = "rgba(38, 52, 78, 0.8)";
    ctx.lineWidth = 1;
    ctx.strokeRect(rightX + 0.5, padTop + 0.5, rightW - 1, plotH - 1);

    // Vertical gridlines (0.25, 0.5, 0.75)
    ctx.strokeStyle = "rgba(46, 62, 92, 0.35)";
    ctx.lineWidth = 1;
    for (const frac of [0.25, 0.5, 0.75]) {
      const gx = rightX + frac * rightW;
      ctx.beginPath();
      ctx.moveTo(gx, padTop);
      ctx.lineTo(gx, padTop + plotH);
      ctx.stroke();
    }

    const layerY = (l) => padTop + (((l + 0.5) / L - startFrac) / (endFrac - startFrac)) * plotH;

    // Normalize KL for display
    const klArr = lens.kl_to_final || [];
    let maxKl = 1.0;
    for (let i = 0; i < klArr.length; i++) {
      if (klArr[i] > maxKl) maxKl = klArr[i];
    }

    const tProbs = lens.target_probs || [];
    const ents = lens.entropy || [];

    // 1. Target Prob filled area
    ctx.beginPath();
    ctx.moveTo(rightX, layerY(0));
    for (let l = 0; l < L; l++) {
      const x = rightX + clamp(tProbs[l] || 0, 0, 1) * (rightW - 6) + 2;
      ctx.lineTo(x, layerY(l));
    }
    ctx.lineTo(rightX, layerY(L - 1));
    ctx.closePath();
    const grad = ctx.createLinearGradient(rightX, padTop, rightX + rightW, padTop);
    grad.addColorStop(0, "rgba(46, 230, 166, 0.08)");
    grad.addColorStop(1, "rgba(46, 230, 166, 0.34)");
    ctx.fillStyle = grad;
    ctx.fill();

    // 2. KL Divergence dashed amber curve
    if (klArr.length === L) {
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = "rgba(255, 190, 60, 0.78)";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      for (let l = 0; l < L; l++) {
        const x = rightX + clamp((klArr[l] || 0) / maxKl, 0, 1) * (rightW - 6) + 2;
        const y = layerY(l);
        if (l === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    }

    // 3. Entropy violet curve
    if (ents.length === L) {
      ctx.strokeStyle = "rgba(168, 132, 255, 0.85)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      for (let l = 0; l < L; l++) {
        const x = rightX + clamp(ents[l] || 0, 0, 1) * (rightW - 6) + 2;
        const y = layerY(l);
        if (l === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    // 4. Target Probability crisp emerald-cyan curve
    ctx.strokeStyle = "#2ee6a6";
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    for (let l = 0; l < L; l++) {
      const x = rightX + clamp(tProbs[l] || 0, 0, 1) * (rightW - 6) + 2;
      const y = layerY(l);
      if (l === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Crystallization horizontal lock line across both panels
    const cY = padTop + ((cLayer / L - startFrac) / (endFrac - startFrac)) * plotH;
    if (cY >= padTop - 2 && cY <= padTop + plotH + 2) {
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "rgba(46, 230, 166, 0.85)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(padLeft, cY);
      ctx.lineTo(rightX + rightW, cY);
      ctx.stroke();
      ctx.restore();

      // Glowing lock dot on p(target) curve
      const dotX = rightX + clamp(tProbs[cLayer] || 0, 0, 1) * (rightW - 6) + 2;
      const dotY = layerY(cLayer);
      ctx.fillStyle = "#2ee6a6";
      ctx.beginPath();
      ctx.arc(dotX, dotY, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#061411";
      ctx.lineWidth = 1.2;
      ctx.stroke();

      // Badge label
      const lockLbl =
        this.loopInfo && this.loopInfo.visit_map && this.loopInfo.visit_map[cLayer]
          ? this.loopInfo.visit_map[cLayer].label
          : `L${String(cLayer).padStart(2, "0")}`;
      const badgeTxt = `★ ${lockLbl} LOCK`;
      ctx.font = '700 9.5px ui-monospace, "JetBrains Mono", Menlo, monospace';
      const bw = ctx.measureText(badgeTxt).width + 10;
      const bx = rightX + rightW - bw - 4;
      const by = clamp(cY - 15, padTop + 2, padTop + plotH - 15);
      ctx.fillStyle = "rgba(10, 32, 26, 0.92)";
      ctx.fillRect(bx, by, bw, 14);
      ctx.strokeStyle = "rgba(46, 230, 166, 0.7)";
      ctx.lineWidth = 1;
      ctx.strokeRect(bx + 0.5, by + 0.5, bw - 1, 13);
      ctx.fillStyle = "#2ee6a6";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(badgeTxt, bx + 5, by + 7.5);
    }

    // Loop pass boundary dividers across cascade + depth curves
    const loopBounds =
      this.loopInfo && Array.isArray(this.loopInfo.pass_boundaries)
        ? this.loopInfo.pass_boundaries
        : [];
    if (loopBounds.length > 0) {
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = "rgba(148, 186, 240, 0.52)";
      ctx.lineWidth = 1.0;
      for (const b of loopBounds) {
        if (b <= 0 || b >= L) continue;
        const frac = b / L;
        if (frac < startFrac || frac > endFrac) continue;
        const by = padTop + ((frac - startFrac) / (endFrac - startFrac)) * plotH;
        ctx.beginPath();
        ctx.moveTo(padLeft, by);
        ctx.lineTo(rightX + rightW, by);
        ctx.stroke();
      }
      ctx.restore();
    }

    // Selected or hovered layer crosshair on curves
    const focusL = this.hoverInfo ? this.hoverInfo.layer : this.selectedLayer;
    if (focusL >= 0 && focusL < L) {
      const fy = layerY(focusL);
      ctx.strokeStyle = "rgba(56, 232, 255, 0.72)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(rightX, fy);
      ctx.lineTo(rightX + rightW, fy);
      ctx.stroke();

      const px = rightX + clamp(tProbs[focusL] || 0, 0, 1) * (rightW - 6) + 2;
      ctx.fillStyle = "#38e8ff";
      ctx.beginPath();
      ctx.arc(px, fy, 3.2, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.restore();

    // Compact hovered-layer loupe banner when rows are dense (< 11px) so 48L models are effortless to read
    if (this.hoverInfo && !showRowText) {
      const hl = this.hoverInfo.layer;
      if (hl >= 0 && hl < L) {
        const toks = lens.topk_tokens[hl] || [];
        const probs = lens.topk_probs[hl] || [];
        const parts = toks.slice(0, 4).map((t, idx) => `#${idx + 1} ${formatLensToken(t)} ${(probs[idx] * 100).toFixed(0)}%`);
        const hlLabel =
          this.loopInfo && this.loopInfo.visit_map && this.loopInfo.visit_map[hl]
            ? this.loopInfo.visit_map[hl].label
            : `L${String(hl).padStart(2, "0")}`;
        const loupeTxt = `${hlLabel}  ${parts.join("  ·  ")}`;
        ctx.font = '600 10px ui-monospace, "JetBrains Mono", Menlo, monospace';
        const lw = Math.min(plotW - 12, ctx.measureText(loupeTxt).width + 16);
        const ly = clamp(layerY(hl) - 24, padTop + 4, padTop + plotH - 22);
        const lx = padLeft + 6;
        ctx.fillStyle = "rgba(8, 13, 22, 0.94)";
        ctx.fillRect(lx, ly, lw, 19);
        ctx.strokeStyle = "rgba(56, 232, 255, 0.65)";
        ctx.lineWidth = 1;
        ctx.strokeRect(lx + 0.5, ly + 0.5, lw - 1, 18);
        ctx.fillStyle = "#e6edf8";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        drawTruncatedText(ctx, loupeTxt, lx + 8, ly + 9.5, lw - 16, "left");
      }
    }

    // Bottom axis ticks on right chart
    ctx.font = '9px ui-monospace, "JetBrains Mono", Menlo, monospace';
    ctx.fillStyle = "rgba(138, 153, 181, 0.7)";
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillText("0%", rightX + 2, padTop + plotH + 4);
    ctx.textAlign = "center";
    ctx.fillText("50%", rightX + rightW * 0.5, padTop + plotH + 4);
    ctx.textAlign = "right";
    ctx.fillText("100%", rightX + rightW - 2, padTop + plotH + 4);
  }

  _renderGrid(ctx, w, h) {
    const { padTop, padLeft, plotW, plotH } = this._getLayout(w, h);
    const lensFrames = this.frames;
    const nFrames = lensFrames.length;
    if (nFrames === 0) return;

    const curLens = this.currentFrame.meta.logit_lens;
    const L = curLens.topk_tokens.length;
    const { startIdx, count, cellW } = this._getGridTokenRange(nFrames, plotW);
    const cellH = plotH / L;
    const showText = cellW >= 28 && cellH >= 10;

    // Header summary
    ctx.font = '600 9.5px ui-monospace, "JetBrains Mono", Menlo, monospace';
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    ctx.fillStyle = "rgba(138, 153, 181, 0.85)";
    const metricTitle =
      this.colorMetric === "entropy"
        ? "SHADING: ENTROPY (SHARP → DIFFUSE)"
        : this.colorMetric === "kl"
          ? "SHADING: KL DIVERGENCE → FINAL LAYER"
          : "SHADING: EMERALD = FINAL TOKEN LOCK · BLUE = COMPETING HYPOTHESIS";
    drawTruncatedText(ctx, metricTitle, padLeft + 2, padTop * 0.5, plotW - 10, "left");

    // Draw cells
    const fontSize = clamp(Math.floor(Math.min(cellH * 0.72, cellW * 0.28)), 8, 11);
    for (let col = 0; col < count; col++) {
      const fIdx = startIdx + col;
      const frame = lensFrames[fIdx];
      const fLens = frame && frame.meta && frame.meta.logit_lens;
      if (!fLens) continue;

      const x0 = padLeft + col * cellW;
      const isCurFrame = fIdx === this.viewIndex;
      const targetId = fLens.target_id;
      const cLayer = fLens.crystallize_layer ?? L - 1;
      const klArr = fLens.kl_to_final || [];
      let maxKl = 1.0;
      for (let i = 0; i < klArr.length; i++) {
        if (klArr[i] > maxKl) maxKl = klArr[i];
      }

      for (let l = 0; l < Math.min(L, fLens.topk_tokens.length); l++) {
        const y0 = padTop + l * cellH;
        const top1Id = fLens.topk_ids[l][0];
        const top1Tok = fLens.topk_tokens[l][0];
        const top1Prob = fLens.topk_probs[l][0] || 0;
        const isMatch = top1Id === targetId;

        let rgb;
        let alpha = 0.82;
        if (this.colorMetric === "entropy") {
          const ent = fLens.entropy[l] ?? 0.5;
          rgb = sampleHeatColor(ent, "entropy");
          alpha = 0.35 + 0.58 * (1.0 - ent * 0.6);
        } else if (this.colorMetric === "kl") {
          const klNorm = clamp((klArr[l] || 0) / maxKl, 0, 1);
          rgb = sampleHeatColor(klNorm, "kl");
          alpha = 0.35 + 0.55 * (1.0 - klNorm * 0.35);
        } else {
          const intensity = Math.pow(clamp(top1Prob, 0, 1), 0.55);
          rgb = sampleHeatColor(intensity, isMatch ? "match" : "competing");
          alpha = isMatch ? 0.34 + 0.62 * intensity : 0.16 + 0.48 * intensity;
        }

        ctx.fillStyle = rgba(rgb, alpha);
        ctx.fillRect(x0 + 0.5, y0 + 0.4, Math.max(1, cellW - 1), Math.max(1, cellH - 0.8));

        if (showText) {
          ctx.font = `${isMatch ? "600" : "400"} ${fontSize}px ui-monospace, "JetBrains Mono", Menlo, monospace`;
          ctx.textBaseline = "middle";
          ctx.fillStyle = isMatch ? "#f5fff9" : "rgba(216, 228, 248, 0.85)";
          drawTruncatedText(ctx, formatLensToken(top1Tok), x0 + 3, y0 + cellH * 0.5, cellW - 5, "left");
        }
      }

      // Crystallization frontier tick inside column
      const cy = padTop + cLayer * cellH;
      ctx.fillStyle = "#2ee6a6";
      ctx.fillRect(x0 + 1, cy - 1, Math.max(2, cellW - 2), 2);

      // Highlight active timeline frame column
      if (isCurFrame) {
        ctx.strokeStyle = "rgba(56, 232, 255, 0.9)";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x0 + 0.75, padTop + 0.5, Math.max(2, cellW - 1.5), plotH - 1);
      }

      // Bottom token labels: Line 1 = causal input token, Line 2 = predicted/sampled next token
      const sampled = frame.meta.sampled_token || null;
      const nextText = sampled ? sampled.text : fLens.target_text;
      const sampledDiffers = sampled !== null && sampled.id !== fLens.target_id;
      if (sampledDiffers) {
        ctx.fillStyle = "#ffbe3c";
        ctx.fillRect(x0 + 1, padTop + plotH - 2, Math.max(2, cellW - 2), 2);
      }
      if (cellW >= 18 || isCurFrame) {
        ctx.font = `${isCurFrame ? "700" : "400"} 9px ui-monospace, "JetBrains Mono", Menlo, monospace`;
        ctx.textBaseline = "top";
        ctx.fillStyle = isCurFrame ? "#e6edf8" : "rgba(156, 174, 204, 0.72)";
        drawTruncatedText(
          ctx,
          formatLensToken(frame.meta.token_text),
          x0 + cellW * 0.5,
          padTop + plotH + 3,
          Math.max(16, cellW - 2),
          "center"
        );
        ctx.font = `${isCurFrame || sampledDiffers ? "700" : "500"} 9px ui-monospace, "JetBrains Mono", Menlo, monospace`;
        ctx.fillStyle = sampledDiffers
          ? "#ffbe3c"
          : isCurFrame
            ? "#38e8ff"
            : "rgba(46, 230, 166, 0.85)";
        const nextPrefix = cellW >= 30 ? "→" : "";
        drawTruncatedText(
          ctx,
          nextPrefix + formatLensToken(nextText),
          x0 + cellW * 0.5,
          padTop + plotH + 14,
          Math.max(16, cellW - 2),
          "center"
        );
      }
    }

    // Loop pass boundary dividers across grid
    const gridLoopBounds =
      this.loopInfo && Array.isArray(this.loopInfo.pass_boundaries)
        ? this.loopInfo.pass_boundaries
        : [];
    if (gridLoopBounds.length > 0) {
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = "rgba(148, 186, 240, 0.56)";
      ctx.lineWidth = 1.0;
      for (const b of gridLoopBounds) {
        if (b <= 0 || b >= L) continue;
        const by = padTop + b * cellH;
        ctx.beginPath();
        ctx.moveTo(padLeft, by);
        ctx.lineTo(padLeft + plotW, by);
        ctx.stroke();
      }
      ctx.restore();
    }

    // Highlight selected layer band across grid
    if (this.selectedLayer >= 0 && this.selectedLayer < L) {
      const sy = padTop + this.selectedLayer * cellH;
      ctx.strokeStyle = "rgba(56, 232, 255, 0.8)";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(padLeft + 0.5, sy + 0.5, plotW - 1, Math.max(2, cellH - 1));
    }

    // Hover outline
    if (this.hoverInfo && this.hoverInfo.frameIdx !== undefined) {
      const col = this.hoverInfo.frameIdx - startIdx;
      if (col >= 0 && col < count) {
        const hx = padLeft + col * cellW;
        const hy = padTop + this.hoverInfo.layer * cellH;
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.2;
        ctx.strokeRect(hx + 0.6, hy + 0.6, Math.max(2, cellW - 1.2), Math.max(2, cellH - 1.2));
      }
    }
  }

  _hitTest(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const { padTop, padLeft, plotW, plotH } = this._getLayout(rect.width, rect.height);
    if (x < padLeft || x > padLeft + plotW || y < padTop || y > padTop + plotH) {
      return null;
    }

    const lens = this.currentFrame && this.currentFrame.meta && this.currentFrame.meta.logit_lens;
    if (!lens || !lens.topk_tokens || !lens.topk_tokens.length) return null;
    const L = lens.topk_tokens.length;

    if (this.displayMode === "grid") {
      const nFrames = this.frames.length;
      if (nFrames === 0) return null;
      const { startIdx, count, cellW } = this._getGridTokenRange(nFrames, plotW);
      const col = clamp(Math.floor((x - padLeft) / Math.max(1, cellW)), 0, count - 1);
      const frameIdx = startIdx + col;
      const layer = clamp(Math.floor(((y - padTop) / plotH) * L), 0, L - 1);
      const frame = this.frames[frameIdx];
      const fLens = frame && frame.meta && frame.meta.logit_lens;
      if (!fLens) return null;
      const sampled = frame.meta.sampled_token || null;
      return {
        mode: "grid",
        frameIdx,
        step: frame.meta.step,
        layer,
        tokenText: frame.meta.token_text,
        top1Text: fLens.topk_tokens[layer][0],
        top1Prob: fLens.topk_probs[layer][0],
        targetId: fLens.target_id,
        targetText: fLens.target_text,
        sampledId: sampled ? sampled.id : null,
        sampledText: sampled ? sampled.text : null,
        targetProb: fLens.target_probs[layer],
        targetRank: fLens.target_ranks[layer],
        entropy: fLens.entropy[layer],
        kl: fLens.kl_to_final[layer],
        crystallizeLayer: fLens.crystallize_layer,
      };
    }

    // Cascade mode
    const { startFrac, endFrac } = this._getVisibleLayerRange(L);
    const normY = startFrac + ((y - padTop) / plotH) * (endFrac - startFrac);
    const layer = clamp(Math.floor(normY * L), 0, L - 1);
    const sampled = this.currentFrame.meta.sampled_token || null;
    return {
      mode: "cascade",
      step: this.currentFrame.meta.step,
      layer,
      tokenText: this.currentFrame.meta.token_text,
      top1Text: lens.topk_tokens[layer][0],
      top1Prob: lens.topk_probs[layer][0],
      targetId: lens.target_id,
      targetText: lens.target_text,
      sampledId: sampled ? sampled.id : null,
      sampledText: sampled ? sampled.text : null,
      targetProb: lens.target_probs[layer],
      targetRank: lens.target_ranks[layer],
      entropy: lens.entropy[layer],
      kl: lens.kl_to_final[layer],
      crystallizeLayer: lens.crystallize_layer,
    };
  }

  _hasLoadedLensFrame() {
    const lens = this.currentFrame && this.currentFrame.meta && this.currentFrame.meta.logit_lens;
    return Boolean(lens && lens.topk_tokens && lens.topk_tokens.length);
  }

  _bindEvents() {
    this.canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        if (!this._hasLoadedLensFrame()) return;
        const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
        if (this.displayMode === "grid") {
          this.gridZoomX = clamp(this.gridZoomX * factor, 0.5, 4.0);
        } else {
          const rect = this.canvas.getBoundingClientRect();
          const { padTop, plotH } = this._getLayout(rect.width, rect.height);
          const relY = clamp((e.clientY - rect.top - padTop) / Math.max(1, plotH), 0, 1);
          const oldVis = 1.0 / this.zoomY;
          const anchor = this.panY + relY * oldVis;
          this.zoomY = clamp(this.zoomY * factor, 1.0, 6.0);
          const newVis = 1.0 / this.zoomY;
          this.panY = clamp(anchor - relY * newVis, 0, Math.max(0, 1 - newVis));
          this._emitViewportChange();
        }
        this.render();
      },
      { passive: false }
    );

    this.canvas.addEventListener("mousedown", (e) => {
      if (!this._hasLoadedLensFrame()) return;
      this._dragging = true;
      this._dragMoved = false;
      this._lastX = e.clientX;
      this._lastY = e.clientY;
    });

    window.addEventListener("mouseup", () => {
      this._dragging = false;
    });

    window.addEventListener("mousemove", (e) => {
      if (!this._dragging) return;
      if (!this._hasLoadedLensFrame()) {
        this._dragging = false;
        return;
      }
      const dx = e.clientX - this._lastX;
      const dy = e.clientY - this._lastY;
      if (Math.abs(dx) + Math.abs(dy) > 3) this._dragMoved = true;
      this._lastX = e.clientX;
      this._lastY = e.clientY;

      const rect = this.canvas.getBoundingClientRect();
      if (this.displayMode === "grid") {
        this.gridPanX = clamp(this.gridPanX - dx / Math.max(100, rect.width), 0, 1);
      } else if (this.zoomY > 1.01) {
        const vis = 1.0 / this.zoomY;
        const { plotH } = this._getLayout(rect.width, rect.height);
        this.panY = clamp(this.panY - (dy / Math.max(20, plotH)) * vis, 0, Math.max(0, 1 - vis));
        this._emitViewportChange();
      }
      this.render();
    });

    this.canvas.addEventListener("mousemove", (e) => {
      if (this._dragging) return;
      const hit = this._hitTest(e.clientX, e.clientY);
      this.hoverInfo = hit;
      if (this.onHover) this.onHover(hit);
      this.render();
    });

    this.canvas.addEventListener("mouseleave", () => {
      this.hoverInfo = null;
      if (this.onHover) this.onHover(null);
      this.render();
    });

    this.canvas.addEventListener("click", (e) => {
      if (this._dragMoved) return;
      const hit = this._hitTest(e.clientX, e.clientY);
      if (!hit) return;
      if (hit.mode === "grid" && this.onCellClick) {
        this.onCellClick(hit.layer, hit.frameIdx);
      } else if (this.onLayerClick) {
        this.onLayerClick(hit.layer);
      }
    });

    this.canvas.addEventListener("dblclick", () => {
      this.resetView();
    });
  }
}

/**
 * Draw compact ambient Target Probability trajectory sparkline inside NEXT-TOKEN PROBS.
 */
export function drawLensSparkline(canvas, lens, selectedLayer = -1, loopInfo = null) {
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 10 || rect.height < 10) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.floor(rect.width * dpr);
  const h = Math.floor(rect.height * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  const ctx = canvas.getContext("2d");
  const cw = w / dpr;
  const ch = h / dpr;
  ctx.save();
  ctx.scale(dpr, dpr);

  ctx.fillStyle = "#080c14";
  ctx.fillRect(0, 0, cw, ch);

  if (!lens || !lens.target_probs || !lens.target_probs.length) {
    ctx.restore();
    return;
  }

  const probs = lens.target_probs;
  const L = probs.length;
  const padX = 4;
  const padY = 4;
  const pw = cw - padX * 2;
  const ph = ch - padY * 2;
  const cLayer = lens.crystallize_layer ?? L - 1;

  // Baseline grid
  ctx.strokeStyle = "rgba(43, 57, 84, 0.45)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padX, padY + ph * 0.5);
  ctx.lineTo(padX + pw, padY + ph * 0.5);
  ctx.stroke();

  const xOf = (l) => padX + (L <= 1 ? pw : (l / (L - 1)) * pw);
  const yOf = (p) => padY + (1.0 - clamp(p, 0, 1)) * ph;

  // Optional loop pass boundary ticks
  const bounds = loopInfo && Array.isArray(loopInfo.pass_boundaries) ? loopInfo.pass_boundaries : [];
  if (bounds.length > 0) {
    ctx.save();
    ctx.strokeStyle = "rgba(148, 186, 240, 0.45)";
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 2]);
    for (const b of bounds) {
      if (b <= 0 || b >= L) continue;
      const bx = xOf(b);
      ctx.beginPath();
      ctx.moveTo(bx, padY);
      ctx.lineTo(bx, padY + ph);
      ctx.stroke();
    }
    ctx.restore();
  }

  // Area fill
  ctx.beginPath();
  ctx.moveTo(xOf(0), padY + ph);
  for (let l = 0; l < L; l++) {
    ctx.lineTo(xOf(l), yOf(probs[l]));
  }
  ctx.lineTo(xOf(L - 1), padY + ph);
  ctx.closePath();
  const grad = ctx.createLinearGradient(0, padY, 0, padY + ph);
  grad.addColorStop(0, "rgba(46, 230, 166, 0.36)");
  grad.addColorStop(1, "rgba(46, 230, 166, 0.03)");
  ctx.fillStyle = grad;
  ctx.fill();

  // Curve
  ctx.strokeStyle = "#2ee6a6";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  for (let l = 0; l < L; l++) {
    const x = xOf(l);
    const y = yOf(probs[l]);
    if (l === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Crystallization lock marker
  const cx = xOf(cLayer);
  const cy = yOf(probs[cLayer]);
  ctx.strokeStyle = "rgba(46, 230, 166, 0.55)";
  ctx.setLineDash([2, 2]);
  ctx.beginPath();
  ctx.moveTo(cx, padY);
  ctx.lineTo(cx, padY + ph);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#2ee6a6";
  ctx.beginPath();
  ctx.arc(cx, cy, 2.8, 0, Math.PI * 2);
  ctx.fill();

  // Selected layer cursor
  if (selectedLayer >= 0 && selectedLayer < L) {
    const sx = xOf(selectedLayer);
    const sy = yOf(probs[selectedLayer]);
    ctx.strokeStyle = "rgba(56, 232, 255, 0.9)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(sx, padY);
    ctx.lineTo(sx, padY + ph);
    ctx.stroke();
    ctx.fillStyle = "#38e8ff";
    ctx.beginPath();
    ctx.arc(sx, sy, 3.0, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.restore();
}
