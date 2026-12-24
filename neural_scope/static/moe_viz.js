/**
 * Real-Time Mixture-of-Experts (MoE) Routing Matrix & 3D Expert Stack Renderer.
 *
 * Features:
 * - 2D Expert Routing Matrix (e.g. 48L x 128E for Qwen3-30B-A3B, 24L x 32E for Granite):
 *   - Current Token Routing mode: dormant experts stay dark obsidian with faint router-prob
 *     haze while Top-K active experts glow proportional to routing weight + optional phosphor trail.
 *   - Cumulative Session Heatmap mode: visualizes expert specialization frequency across all
 *     tokens up to the active timeline frame, with current Top-K outlined on top.
 *   - Interactive wheel zoom, click-drag pan, hover telemetry, and click-to-pin expert (L, E).
 * - 3D MoE Expert Stack:
 *   - Drag-to-orbit perspective stack of translucent layer slabs with 2D expert grids
 *     (e.g. 16x8 for 128E, 8x4 for 32E) showing active Top-K or session-heatmap expert nodes
 *     along a subtle central residual-stream spine.
 */

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function samplePalette(t, cmap) {
  // t in [0, 1] -> [r, g, b] in 0..255
  const u = clamp(t, 0, 1);
  if (cmap === "inferno") {
    if (u < 0.33) {
      const k = u / 0.33;
      return [lerp(12, 118, k), lerp(10, 24, k), lerp(28, 128, k)];
    }
    if (u < 0.68) {
      const k = (u - 0.33) / 0.35;
      return [lerp(118, 244, k), lerp(24, 122, k), lerp(128, 36, k)];
    }
    const k = (u - 0.68) / 0.32;
    return [lerp(244, 255, k), lerp(122, 248, k), lerp(36, 214, k)];
  }
  if (cmap === "biolum") {
    if (u < 0.5) {
      const k = u / 0.5;
      return [lerp(10, 28, k), lerp(24, 196, k), lerp(34, 178, k)];
    }
    const k = (u - 0.5) / 0.5;
    return [lerp(28, 210, k), lerp(196, 255, k), lerp(178, 232, k)];
  }
  if (cmap === "thermal") {
    if (u < 0.45) {
      const k = u / 0.45;
      return [lerp(14, 180, k), lerp(18, 42, k), lerp(48, 84, k)];
    }
    const k = (u - 0.45) / 0.55;
    return [lerp(180, 255, k), lerp(42, 236, k), lerp(84, 206, k)];
  }
  // Default "cyber": Deep teal-cyan -> vibrant amber-gold -> molten white
  if (u < 0.42) {
    const k = u / 0.42;
    return [lerp(14, 56, k), lerp(36, 216, k), lerp(58, 255, k)];
  }
  if (u < 0.78) {
    const k = (u - 0.42) / 0.36;
    return [lerp(56, 255, k), lerp(216, 192, k), lerp(255, 62, k)];
  }
  const k = (u - 0.78) / 0.22;
  return [255, lerp(192, 250, k), lerp(62, 224, k)];
}

function rgbStr(rgb, alpha = 1.0) {
  return `rgba(${Math.round(rgb[0])},${Math.round(rgb[1])},${Math.round(rgb[2])},${alpha.toFixed(3)})`;
}

export class MoERoutingRenderer {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onHover = opts.onHover || null;
    this.onExpertClick = opts.onExpertClick || null;
    this.onLayerClick = opts.onLayerClick || null;

    this.nLayers = 48;
    this.nExperts = 128;
    this.topK = 8;
    this.moeLayers = [];

    this.mode = "2d"; // "2d" | "3d"
    this.displayMode = "current"; // "current" | "heatmap"
    this.colormap = "cyber";
    this.gain = 1.35;
    this.trail = 0.55;

    this.selectedLayer = -1;
    this.pinnedExpert = null; // { layer, expert, visits? } | null
    this.hoverCell = null; // { layer, expert, isDense? } | null
    this.loopInfo = null;

    // 2D camera state
    this.zoom = 1.0;
    this.panX = 0.0;

    // 3D orbit camera state
    this.yaw = -0.56;
    this.pitch = 0.42;
    this.camDist = 3.25;

    // Frame state
    this.currentFrame = null;
    this.prevActiveMap = null; // Float32Array [L * E] decayed phosphor trail
    this.curActiveMap = null;  // Float32Array [L * E] current frame exact top-k weights
    this.cumulativeCounts = null; // Int32Array [L * E]
    this.cumulativeMax = 1;
    this.cumulativeTokens = 0;
    this._skipNextTrail = false;

    this._dragging = false;
    this._dragMoved = false;
    this._lastX = 0;
    this._lastY = 0;

    this._bindEvents();
    this.resize();
  }

  _isMoELayer(layer, moeObj = null) {
    const moe = moeObj || (this.currentFrame && this.currentFrame.meta ? this.currentFrame.meta.moe : null);
    const list =
      moe && Array.isArray(moe.moe_layers) && moe.moe_layers.length
        ? moe.moe_layers
        : this.moeLayers;
    if (!list || list.length === 0) return true;
    return list.includes(layer);
  }

  _ensureBuffers(L, E) {
    const size = L * E;
    if (!this.curActiveMap || this.curActiveMap.length !== size) {
      this.curActiveMap = new Float32Array(size);
      this.prevActiveMap = new Float32Array(size);
      this.cumulativeCounts = new Int32Array(size);
    }
  }

  setFrame(frame, cumulativeCounts = null, cumulativeTokens = 1, { clearTrail = false } = {}) {
    if (!frame || !frame.meta || !frame.meta.moe) return;
    const moe = frame.meta.moe;
    const L = frame.meta.n_layers || moe.topk_indices.length;
    const E = moe.n_experts || frame.meta.n_experts || 1;
    const firstNonEmpty = (moe.topk_indices || []).find((r) => r && r.length);
    const K = moe.top_k || (firstNonEmpty ? firstNonEmpty.length : 1);

    this.nLayers = L;
    this.nExperts = E;
    this.topK = K;
    if (Array.isArray(moe.moe_layers)) {
      this.moeLayers = moe.moe_layers;
    }
    this.currentFrame = frame;
    this._ensureBuffers(L, E);

    const moeLayerSet =
      moe.moe_layers && moe.moe_layers.length ? new Set(moe.moe_layers) : null;

    if (clearTrail || this._skipNextTrail) {
      this.prevActiveMap.fill(0);
      this.curActiveMap.fill(0);
      this._skipNextTrail = false;
    } else {
      // Decay previous active weights into phosphor buffer
      const trail = this.trail;
      for (let i = 0; i < this.prevActiveMap.length; i++) {
        const carry = Math.max(this.curActiveMap[i], this.prevActiveMap[i] * trail);
        this.prevActiveMap[i] = carry * trail;
        this.curActiveMap[i] = 0;
      }
    }

    const topkIdx = moe.topk_indices || [];
    const topkW = moe.topk_weights || [];
    for (let l = 0; l < L; l++) {
      if (moeLayerSet && !moeLayerSet.has(l)) continue;
      const idRow = topkIdx[l];
      const wRow = topkW[l];
      if (!idRow || !wRow || !idRow.length) continue;
      const base = l * E;
      for (let k = 0; k < idRow.length; k++) {
        const e = idRow[k];
        if (e >= 0 && e < E) {
          this.curActiveMap[base + e] = wRow[k];
        }
      }
    }

    if (cumulativeCounts && cumulativeCounts.length === L * E) {
      this.cumulativeCounts = cumulativeCounts;
      let mx = 1;
      for (let l = 0; l < L; l++) {
        if (moeLayerSet && !moeLayerSet.has(l)) continue;
        const base = l * E;
        for (let e = 0; e < E; e++) {
          const v = cumulativeCounts[base + e];
          if (v > mx) mx = v;
        }
      }
      this.cumulativeMax = mx;
      this.cumulativeTokens = Math.max(1, cumulativeTokens);
    }

    this.render();
  }

  clearTrail() {
    if (this.prevActiveMap) {
      this.prevActiveMap.fill(0);
    }
    this._skipNextTrail = true;
    this.render();
  }

  reset() {
    this.currentFrame = null;
    this.hoverCell = null;
    this._skipNextTrail = false;
    if (this.curActiveMap) this.curActiveMap.fill(0);
    if (this.prevActiveMap) this.prevActiveMap.fill(0);
    if (this.cumulativeCounts) this.cumulativeCounts.fill(0);
    this.cumulativeMax = 1;
    this.cumulativeTokens = 0;
    this.render();
  }

  resetView() {
    this.zoom = 1.0;
    this.panX = 0.0;
    this.yaw = -0.56;
    this.pitch = 0.42;
    this.camDist = 3.25;
    this.render();
  }

  focusExpert(layer, expert) {
    this.pinnedExpert = { layer, expert };
    this.selectedLayer = layer;
    if (this.mode === "2d" && this.nExperts >= 32) {
      this.zoom = Math.max(this.zoom, 2.5);
      const visW = 1.0 / this.zoom;
      const targetU = (expert + 0.5) / Math.max(1, this.nExperts);
      this.panX = clamp(targetU - visW * 0.5, 0, Math.max(0, 1 - visW));
    }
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

  render() {
    if (!this.ctx || this.canvas.width < 2 || this.canvas.height < 2) return;
    if (this.mode === "3d") {
      this._render3D();
    } else {
      this._render2D();
    }
  }

  _get2DLayout(w, h) {
    const padTop = 18;
    const padBottom = 28;
    const padLeft = 8;
    const padRight = 8;
    const plotW = Math.max(10, w - padLeft - padRight);
    const plotH = Math.max(10, h - padTop - padBottom);
    return { padTop, padBottom, padLeft, padRight, plotW, plotH };
  }

  _render2D() {
    const ctx = this.ctx;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = this.canvas.width / dpr;
    const h = this.canvas.height / dpr;

    ctx.save();
    ctx.scale(dpr, dpr);

    // Deep obsidian background
    ctx.fillStyle = "#060910";
    ctx.fillRect(0, 0, w, h);

    const { padTop, padLeft, plotW, plotH } = this._get2DLayout(w, h);
    const L = this.nLayers;
    const E = this.nExperts;
    const visW = 1.0 / this.zoom;
    const startE = Math.max(0, Math.floor(this.panX * E));
    const endE = Math.min(E, Math.ceil((this.panX + visW) * E));
    const cellW = (plotW * this.zoom) / Math.max(1, E);
    const cellH = plotH / Math.max(1, L);

    // Top expert ruler ticks
    ctx.font = "500 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = "rgba(138, 153, 181, 0.72)";
    ctx.textBaseline = "middle";
    const tickStep = cellW >= 26 ? 1 : cellW >= 12 ? 4 : cellW >= 6 ? 8 : 16;
    for (let e = Math.ceil(startE / tickStep) * tickStep; e < endE; e += tickStep) {
      const x = padLeft + (e / E - this.panX) * plotW * this.zoom;
      if (x >= padLeft - 4 && x <= padLeft + plotW - 14) {
        ctx.fillText(`E${e}`, x + 1, 9);
      }
    }

    if (!this.currentFrame || !this.currentFrame.meta.moe) {
      // Draw subtle placeholder matrix grid before first generation
      ctx.strokeStyle = "rgba(38, 52, 78, 0.35)";
      ctx.lineWidth = 0.5;
      for (let l = 0; l <= L; l += Math.max(1, Math.floor(L / 12))) {
        const y = padTop + l * cellH;
        ctx.beginPath();
        ctx.moveTo(padLeft, y);
        ctx.lineTo(padLeft + plotW, y);
        ctx.stroke();
      }
      ctx.fillStyle = "rgba(138, 153, 181, 0.65)";
      ctx.font = "500 12px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      const depthTxt =
        this.loopInfo && this.loopInfo.is_looped
          ? `${this.loopInfo.n_physical_layers}L×${this.loopInfo.loop_num_passes}P (${L}V)`
          : `${L}L`;
      ctx.fillText(
        `MoE Routing Matrix Ready (${depthTxt} × ${E}E · Top-${this.topK}) — Press Generate`,
        w * 0.5,
        h * 0.5
      );
      ctx.restore();
      return;
    }

    const routerU8 = this.currentFrame.router;
    const moe = this.currentFrame.meta.moe;
    const moeLayerSet = new Set(moe.moe_layers || []);
    const isHeatmap = this.displayMode === "heatmap";
    const gapX = cellW > 4.5 ? 1.0 : 0.35;
    const gapY = cellH > 4.5 ? 1.0 : 0.35;
    const drawW = Math.max(1.2, cellW - gapX);
    const drawH = Math.max(1.2, cellH - gapY);

    // Clip to plot box
    ctx.save();
    ctx.beginPath();
    ctx.rect(padLeft, padTop, plotW, plotH);
    ctx.clip();

    // Subtle dark matrix plate
    ctx.fillStyle = "#080c15";
    ctx.fillRect(padLeft, padTop, plotW, plotH);

    // Compute per-layer max weight to normalize brightness cleanly across Top-K
    const topkW = moe.topk_weights || [];
    const layerMaxW = new Float32Array(L);
    for (let l = 0; l < L; l++) {
      const row = topkW[l];
      let mx = 0.001;
      if (row) {
        for (let k = 0; k < row.length; k++) {
          if (row[k] > mx) mx = row[k];
        }
      }
      layerMaxW[l] = mx;
    }

    // Draw cells
    for (let l = 0; l < L; l++) {
      const y = padTop + l * cellH;
      const isSelLayer = this.selectedLayer === l;
      const layerDim = this.selectedLayer >= 0 && !isSelLayer ? 0.42 : 1.0;
      const base = l * E;

      if (isSelLayer) {
        ctx.fillStyle = "rgba(56, 232, 255, 0.08)";
        ctx.fillRect(padLeft, y, plotW, cellH);
      }

      const isMoELayer = moeLayerSet.size === 0 || moeLayerSet.has(l);
      if (!isMoELayer) {
        ctx.fillStyle = "rgba(26, 34, 52, 0.35)";
        ctx.fillRect(padLeft, y + 0.5, plotW, Math.max(1, cellH - 1));
        continue;
      }

      const trailCutoff = Math.max(1e-4, layerMaxW[l] * 0.05);

      for (let e = startE; e < endE; e++) {
        const x = padLeft + (e / E - this.panX) * plotW * this.zoom;
        const idx = base + e;

        if (isHeatmap) {
          const cnt = this.cumulativeCounts ? this.cumulativeCounts[idx] : 0;
          if (cnt > 0) {
            const frac = clamp((cnt / Math.max(1, this.cumulativeMax)) * (this.gain * 0.85), 0, 1);
            const intensity = Math.pow(frac, 0.65);
            const rgb = samplePalette(intensity, this.colormap);
            ctx.fillStyle = rgbStr(rgb, (0.2 + 0.8 * intensity) * layerDim);
            ctx.fillRect(x, y, drawW, drawH);
          } else {
            ctx.fillStyle = "rgba(18, 25, 39, 0.36)";
            ctx.fillRect(x, y, drawW, drawH);
          }
          // Overlay current-token active outline
          if (this.curActiveMap[idx] > 0) {
            ctx.strokeStyle = `rgba(56, 232, 255, ${(0.85 * layerDim).toFixed(2)})`;
            ctx.lineWidth = Math.max(1, Math.min(2, cellW * 0.16));
            ctx.strokeRect(x + 0.5, y + 0.5, Math.max(1, drawW - 1), Math.max(1, drawH - 1));
          }
        } else {
          const activeW = this.curActiveMap[idx];
          const trailW = this.prevActiveMap ? this.prevActiveMap[idx] : 0;
          const rawP = routerU8 ? routerU8[idx] / 255.0 : 0;

          if (activeW > 0) {
            // Top-K active expert! Scale relative to layer peak + absolute weight
            const rel = activeW / layerMaxW[l];
            const strength = clamp(
              (0.28 + 0.72 * Math.pow(rel, 0.72)) * (0.75 + 0.3 * this.gain),
              0.18,
              1.0
            );
            const rgb = samplePalette(strength, this.colormap);
            ctx.fillStyle = rgbStr(rgb, (0.52 + 0.48 * strength) * layerDim);
            ctx.fillRect(x, y, drawW, drawH);

            // Subtle bloom for top dominant experts
            if (rel > 0.72 && cellW >= 3 && layerDim > 0.5) {
              ctx.fillStyle = rgbStr(rgb, 0.22);
              ctx.fillRect(x - 1, y - 1, drawW + 2, drawH + 2);
            }
          } else if (this.trail > 0 && trailW > trailCutoff) {
            // Phosphor decay trail from previous token
            const tr = clamp((trailW / layerMaxW[l]) * 0.65, 0.05, 0.55);
            const rgb = samplePalette(tr * 0.6, this.colormap);
            ctx.fillStyle = rgbStr(rgb, tr * 0.52 * layerDim);
            ctx.fillRect(x, y, drawW, drawH);
          } else if (rawP > 0.012) {
            // Subtle dormant sub-threshold router probability haze
            const haze = clamp(rawP * 1.4, 0, 0.25);
            ctx.fillStyle = `rgba(56, 120, 175, ${(haze * layerDim).toFixed(3)})`;
            ctx.fillRect(x, y, drawW, drawH);
          } else {
            // Dormant expert slot
            ctx.fillStyle = "rgba(16, 22, 35, 0.52)";
            ctx.fillRect(x, y, drawW, drawH);
          }
        }
      }
    }

    // Loop pass dividers & phase watermarks when viewing a looped model
    const loopBounds =
      this.loopInfo && Array.isArray(this.loopInfo.pass_boundaries)
        ? this.loopInfo.pass_boundaries
        : [];
    if (loopBounds.length > 0) {
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "rgba(148, 186, 240, 0.55)";
      ctx.lineWidth = 1.0;
      for (const b of loopBounds) {
        if (b <= 0 || b >= L) continue;
        const by = padTop + b * cellH;
        ctx.beginPath();
        ctx.moveTo(padLeft, by);
        ctx.lineTo(padLeft + plotW, by);
        ctx.stroke();
      }
      ctx.setLineDash([]);

      // Faint phase labels along the right edge of each segment
      const vmap = Array.isArray(this.loopInfo.visit_map) ? this.loopInfo.visit_map : [];
      const segStarts = [0, ...loopBounds.filter((b) => b > 0 && b < L)];
      ctx.font = '700 8.5px ui-monospace, "JetBrains Mono", Menlo, monospace';
      ctx.textAlign = "right";
      ctx.textBaseline = "top";
      for (const s of segStarts) {
        const entry = vmap[s];
        if (!entry) continue;
        const tag =
          entry.phase === "pre"
            ? "PRE"
            : entry.phase === "post"
              ? "CODA"
              : `PASS ${(entry.pass_idx ?? 0) + 1}`;
        ctx.fillStyle = "rgba(180, 206, 244, 0.42)";
        ctx.fillText(tag, padLeft + plotW - 6, padTop + s * cellH + 3);
      }
      ctx.restore();
    }

    // Selected layer crisp border lines (plus faint sibling pass tint for looped models)
    if (this.selectedLayer >= 0 && this.selectedLayer < L) {
      const sy = padTop + this.selectedLayer * cellH;
      ctx.strokeStyle = "rgba(56, 232, 255, 0.78)";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(padLeft + 0.5, sy + 0.5, plotW - 1, Math.max(2, cellH - 1));

      if (this.loopInfo && Array.isArray(this.loopInfo.visit_map)) {
        const selEntry = this.loopInfo.visit_map[this.selectedLayer];
        if (selEntry && selEntry.phase === "loop") {
          ctx.strokeStyle = "rgba(255, 190, 60, 0.42)";
          ctx.lineWidth = 1.0;
          for (let v = 0; v < this.loopInfo.visit_map.length; v++) {
            if (v === this.selectedLayer) continue;
            if (this.loopInfo.visit_map[v].physical_layer === selEntry.physical_layer) {
              const vy = padTop + v * cellH;
              ctx.strokeRect(padLeft + 0.5, vy + 0.5, plotW - 1, Math.max(2, cellH - 1));
            }
          }
        }
      }
    }

    // Pinned expert beacon box around (pl, pe) — supports single visit or all-pass sibling visits
    if (this.pinnedExpert) {
      const pe = this.pinnedExpert.expert;
      const pinVisits =
        Array.isArray(this.pinnedExpert.visits) && this.pinnedExpert.visits.length
          ? this.pinnedExpert.visits
          : [this.pinnedExpert.layer];
      if (pe >= 0 && pe < E) {
        const px = padLeft + (pe / E - this.panX) * plotW * this.zoom;
        for (const pl of pinVisits) {
          if (pl >= 0 && pl < L && (moeLayerSet.size === 0 || moeLayerSet.has(pl))) {
            const py = padTop + pl * cellH;
            ctx.strokeStyle = pl === this.pinnedExpert.layer ? "#ffe66d" : "rgba(255, 230, 109, 0.72)";
            ctx.lineWidth = pl === this.pinnedExpert.layer ? 2.0 : 1.4;
            ctx.strokeRect(px - 1.5, py - 1.5, Math.max(4, drawW + 3), Math.max(4, drawH + 3));
          }
        }
      }
    }

    // Hover crosshair (only on MoE layers with individual experts)
    if (
      this.hoverCell &&
      !this.hoverCell.isDense &&
      (moeLayerSet.size === 0 || moeLayerSet.has(this.hoverCell.layer))
    ) {
      const { layer: hl, expert: he } = this.hoverCell;
      const hx = padLeft + (he / E - this.panX) * plotW * this.zoom;
      const hy = padTop + hl * cellH;
      ctx.strokeStyle = "rgba(230, 237, 248, 0.55)";
      ctx.lineWidth = 1;
      ctx.strokeRect(hx - 0.5, hy - 0.5, Math.max(2, drawW + 1), Math.max(2, drawH + 1));
    }

    ctx.restore(); // unclip
    ctx.restore();
  }

  _gridDimsForExperts(E) {
    // Choose a clean 2D grid (cols x rows) for each 3D layer slab
    if (E === 128) return [16, 8];
    if (E === 64) return [8, 8];
    if (E === 32) return [8, 4];
    if (E === 16) return [4, 4];
    if (E === 8) return [4, 2];
    const cols = Math.ceil(Math.sqrt(E * 1.6));
    const rows = Math.ceil(E / cols);
    return [cols, rows];
  }

  _project3D(x, y, z, w, h) {
    const cy = Math.cos(this.yaw);
    const sy = Math.sin(this.yaw);
    const x1 = x * cy + z * sy;
    const z1 = -x * sy + z * cy;
    const y1 = y;

    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const y2 = y1 * cp - z1 * sp;
    const z2 = y1 * sp + z1 * cp;
    const x2 = x1;

    const zCam = z2 + this.camDist;
    const scale = Math.min(w, h) * 0.72 / Math.max(0.4, zCam);
    return {
      sx: w * 0.5 + x2 * scale,
      sy: h * 0.5 - y2 * scale,
      z: zCam,
      scale,
    };
  }

  _render3D() {
    const ctx = this.ctx;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = this.canvas.width / dpr;
    const h = this.canvas.height / dpr;

    ctx.save();
    ctx.scale(dpr, dpr);

    // Subtle radial deep-space backdrop
    const bg = ctx.createRadialGradient(w * 0.5, h * 0.45, 20, w * 0.5, h * 0.5, Math.max(w, h) * 0.65);
    bg.addColorStop(0, "#0b1120");
    bg.addColorStop(1, "#05070c");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const L = this.nLayers;
    const E = this.nExperts;
    const [cols, rows] = this._gridDimsForExperts(E);
    const slabW = 1.18;
    const slabD = 0.68;
    const stackH = 1.12;

    const layerY = (l) => (1.0 - (2.0 * l) / Math.max(1, L - 1)) * stackH;
    const expertPos3D = (l, e) => {
      const col = e % cols;
      const row = Math.floor(e / cols);
      const u = cols > 1 ? (col / (cols - 1)) * 2 - 1 : 0;
      const v = rows > 1 ? (row / (rows - 1)) * 2 - 1 : 0;
      const pop = this.selectedLayer === l ? 0.14 : 0;
      return [u * slabW * 0.9, layerY(l), v * slabD * 0.88 + pop];
    };

    const moe = this.currentFrame && this.currentFrame.meta ? this.currentFrame.meta.moe : null;
    const topkIdx = moe ? moe.topk_indices || [] : [];
    const topkW = moe ? moe.topk_weights || [] : [];
    const isHeatmap = this.displayMode === "heatmap";
    const rawMoeList =
      moe && Array.isArray(moe.moe_layers) && moe.moe_layers.length
        ? moe.moe_layers
        : this.moeLayers;
    const moeLayerSet = rawMoeList && rawMoeList.length ? new Set(rawMoeList) : null;
    const moeLayerList = moeLayerSet
      ? Array.from(moeLayerSet).sort((a, b) => a - b)
      : Array.from({ length: L }, (_, i) => i);
    const moeRankMap = new Map(moeLayerList.map((li, idx) => [li, idx]));
    const moeSlabStep = moeLayerList.length > 32 ? Math.ceil(moeLayerList.length / 24) : 1;
    const denseSlabStep = L > 32 ? 4 : 2;
    const loopBoundSet = new Set(
      this.loopInfo && Array.isArray(this.loopInfo.pass_boundaries)
        ? this.loopInfo.pass_boundaries
        : []
    );
    const loopVMap =
      this.loopInfo && Array.isArray(this.loopInfo.visit_map) ? this.loopInfo.visit_map : null;

    // Order layers back-to-front by projected slab center depth
    const layerOrder = [];
    for (let l = 0; l < L; l++) {
      const pop = this.selectedLayer === l ? 0.14 : 0;
      const center = this._project3D(0, layerY(l), pop, w, h);
      layerOrder.push({ l, z: center.z });
    }
    layerOrder.sort((a, b) => b.z - a.z);

    // Subtle central residual-stream spine connecting layer slabs (never expert-to-expert lines)
    if (L > 1) {
      const topSpine = this._project3D(0, layerY(0), 0, w, h);
      const botSpine = this._project3D(0, layerY(L - 1), 0, w, h);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = "rgba(110, 148, 206, 0.24)";
      ctx.lineWidth = 1.0;
      ctx.beginPath();
      ctx.moveTo(topSpine.sx, topSpine.sy);
      ctx.lineTo(botSpine.sx, botSpine.sy);
      ctx.stroke();
      ctx.restore();
    }

    // 1. Draw translucent layer slabs (distinguishing MoE slabs, dense slabs, and loop pass boundaries)
    const passBorderColors = [
      "rgba(56, 232, 255, 0.52)",
      "rgba(255, 190, 60, 0.56)",
      "rgba(46, 230, 166, 0.56)",
      "rgba(168, 132, 255, 0.56)",
    ];
    for (const { l } of layerOrder) {
      const isSel = this.selectedLayer === l;
      const isPinnedLayer =
        this.pinnedExpert &&
        (this.pinnedExpert.layer === l ||
          (Array.isArray(this.pinnedExpert.visits) && this.pinnedExpert.visits.includes(l)));
      const isLoopBoundary = loopBoundSet.has(l);
      const isMoE = !moeLayerSet || moeLayerSet.has(l);
      let shouldDraw = isSel || isPinnedLayer || isLoopBoundary || l === 0 || l === L - 1;
      if (!shouldDraw) {
        if (isMoE) {
          const rank = moeRankMap.get(l) ?? l;
          shouldDraw = rank % moeSlabStep === 0;
        } else {
          shouldDraw = l % denseSlabStep === 0;
        }
      }
      if (!shouldDraw) continue;

      const y = layerY(l);
      const pop = isSel ? 0.14 : 0;
      const p0 = this._project3D(-slabW, y, -slabD + pop, w, h);
      const p1 = this._project3D(slabW, y, -slabD + pop, w, h);
      const p2 = this._project3D(slabW, y, slabD + pop, w, h);
      const p3 = this._project3D(-slabW, y, slabD + pop, w, h);

      ctx.save();
      ctx.beginPath();
      ctx.moveTo(p0.sx, p0.sy);
      ctx.lineTo(p1.sx, p1.sy);
      ctx.lineTo(p2.sx, p2.sy);
      ctx.lineTo(p3.sx, p3.sy);
      ctx.closePath();

      if (isSel) {
        ctx.fillStyle = isMoE ? "rgba(56, 232, 255, 0.11)" : "rgba(148, 163, 184, 0.12)";
        ctx.strokeStyle = isMoE ? "rgba(56, 232, 255, 0.85)" : "rgba(148, 163, 184, 0.72)";
        ctx.lineWidth = 1.5;
        if (!isMoE) ctx.setLineDash([4, 3]);
      } else if (isLoopBoundary && loopVMap && loopVMap[l]) {
        const entry = loopVMap[l];
        const bCol =
          entry.phase === "post"
            ? "rgba(255, 128, 171, 0.56)"
            : passBorderColors[(entry.pass_idx ?? 0) % passBorderColors.length];
        ctx.fillStyle = "rgba(26, 38, 62, 0.14)";
        ctx.strokeStyle = bCol;
        ctx.lineWidth = 1.1;
      } else if (!isMoE) {
        const dim = this.selectedLayer >= 0 ? 0.4 : 1.0;
        ctx.fillStyle = `rgba(26, 34, 52, ${(0.06 * dim).toFixed(3)})`;
        ctx.strokeStyle = `rgba(92, 108, 138, ${(0.22 * dim).toFixed(3)})`;
        ctx.lineWidth = 0.6;
        ctx.setLineDash([3, 3]);
      } else {
        const dim = this.selectedLayer >= 0 ? 0.45 : 1.0;
        ctx.fillStyle = `rgba(18, 28, 46, ${(0.09 * dim).toFixed(3)})`;
        ctx.strokeStyle = `rgba(70, 96, 138, ${(0.26 * dim).toFixed(3)})`;
        ctx.lineWidth = 0.75;
      }
      ctx.fill();
      ctx.stroke();
      ctx.restore();

      // Layer label on left edge for first/last/selected/boundary/milestone layers
      if (isSel || isPinnedLayer || isLoopBoundary || l === 0 || l === L - 1 || l % 8 === 0) {
        ctx.font = "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillStyle = isSel
          ? "#38e8ff"
          : isLoopBoundary
            ? "rgba(180, 210, 248, 0.85)"
            : isMoE
              ? "rgba(138, 153, 181, 0.65)"
              : "rgba(110, 124, 150, 0.5)";
        ctx.textAlign = "right";
        const suffix = !isMoE && moeLayerSet ? "·D" : "";
        const baseLbl =
          loopVMap && loopVMap[l] && loopVMap[l].label
            ? loopVMap[l].label
            : `L${String(l).padStart(2, "0")}`;
        ctx.fillText(`${baseLbl}${suffix}`, p0.sx - 6, p0.sy + 3);
      }
    }

    if (!moe) {
      ctx.fillStyle = "rgba(138, 153, 181, 0.65)";
      ctx.font = "500 12px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.fillText("3D MoE Expert Stack — Press Generate to stream routing", w * 0.5, h * 0.5);
      ctx.restore();
      return;
    }

    // 2. Draw active or cumulative-heatmap expert nodes on each MoE layer (back-to-front)
    ctx.save();
    for (const { l } of layerOrder) {
      if (moeLayerSet && !moeLayerSet.has(l)) continue;
      const isSel = this.selectedLayer === l;
      const selDim = this.selectedLayer >= 0 && !isSel ? 0.35 : 1.0;

      if (isHeatmap && this.cumulativeCounts) {
        const base = l * E;
        for (let e = 0; e < E; e++) {
          const cnt = this.cumulativeCounts[base + e];
          if (cnt <= 0) continue;
          const frac = clamp(cnt / Math.max(1, this.cumulativeMax), 0, 1);
          if (frac < 0.14 && !isSel) continue;
          const [ex, ey, ez] = expertPos3D(l, e);
          const p = this._project3D(ex, ey, ez, w, h);
          const rgb = samplePalette(Math.pow(frac, 0.7), this.colormap);
          const rad = (1.6 + frac * 3.2) * (isSel ? 1.35 : 1.0);
          ctx.fillStyle = rgbStr(rgb, (0.35 + 0.65 * frac) * selDim);
          ctx.beginPath();
          ctx.arc(p.sx, p.sy, rad, 0, Math.PI * 2);
          ctx.fill();
        }
      } else {
        const idRow = topkIdx[l];
        const wRow = topkW[l];
        if (!idRow || !wRow || !idRow.length) continue;
        const maxW = Math.max(0.001, wRow[0] || 0.1);

        for (let k = idRow.length - 1; k >= 0; k--) {
          const e = idRow[k];
          const rel = clamp((wRow[k] || 0) / maxW, 0.15, 1.0);
          const [ex, ey, ez] = expertPos3D(l, e);
          const p = this._project3D(ex, ey, ez, w, h);
          const isPinned =
            this.pinnedExpert &&
            this.pinnedExpert.expert === e &&
            (this.pinnedExpert.layer === l ||
              (Array.isArray(this.pinnedExpert.visits) && this.pinnedExpert.visits.includes(l)));

          const rgb = isPinned ? [255, 240, 128] : samplePalette(0.25 + 0.75 * rel, this.colormap);
          const rad = (1.8 + rel * 2.9) * (isSel || isPinned ? 1.45 : 1.0);

          // Halo
          if ((k < 2 || isSel || isPinned) && selDim > 0.5) {
            ctx.fillStyle = rgbStr(rgb, 0.24);
            ctx.beginPath();
            ctx.arc(p.sx, p.sy, rad * 2.1, 0, Math.PI * 2);
            ctx.fill();
          }

          ctx.fillStyle = rgbStr(rgb, (0.55 + 0.45 * rel) * selDim);
          ctx.beginPath();
          ctx.arc(p.sx, p.sy, rad, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // Always draw gold beacon ring(s) for pinned expert (supports single visit or physical-layer across passes)
    if (this.pinnedExpert) {
      const pe = this.pinnedExpert.expert;
      const pinnedVisits =
        Array.isArray(this.pinnedExpert.visits) && this.pinnedExpert.visits.length > 0
          ? this.pinnedExpert.visits
          : [this.pinnedExpert.layer];
      for (const pl of pinnedVisits) {
        if (pl >= 0 && pl < L && pe >= 0 && pe < E && (!moeLayerSet || moeLayerSet.has(pl))) {
          const [px, py, pz] = expertPos3D(pl, pe);
          const pp = this._project3D(px, py, pz, w, h);
          const isPrimary = pl === this.pinnedExpert.layer;
          const isActiveNow = this.curActiveMap && this.curActiveMap[pl * E + pe] > 0;
          const ringRad = isActiveNow ? (isPrimary ? 8.0 : 6.8) : isPrimary ? 6.5 : 5.4;

          ctx.fillStyle = isPrimary ? "rgba(255, 230, 109, 0.22)" : "rgba(255, 230, 109, 0.14)";
          ctx.beginPath();
          ctx.arc(pp.sx, pp.sy, ringRad + 3, 0, Math.PI * 2);
          ctx.fill();

          if (!isActiveNow) {
            ctx.fillStyle = isPrimary ? "rgba(255, 230, 109, 0.75)" : "rgba(255, 230, 109, 0.52)";
            ctx.beginPath();
            ctx.arc(pp.sx, pp.sy, 2.2, 0, Math.PI * 2);
            ctx.fill();
          }

          ctx.strokeStyle = isPrimary ? "#ffe66d" : "rgba(255, 230, 109, 0.74)";
          ctx.lineWidth = isPrimary ? 1.8 : 1.3;
          ctx.beginPath();
          ctx.arc(pp.sx, pp.sy, ringRad, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
    }

    ctx.restore();
    ctx.restore();
  }

  _hitTest2D(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const { padTop, padLeft, plotW, plotH } = this._get2DLayout(rect.width, rect.height);
    if (x < padLeft || x > padLeft + plotW || y < padTop || y > padTop + plotH) return null;

    const ux = clamp((x - padLeft) / Math.max(1, plotW), 0, 0.9999);
    const uy = clamp((y - padTop) / Math.max(1, plotH), 0, 0.9999);
    const layer = Math.floor(uy * this.nLayers);
    const visW = 1.0 / this.zoom;
    const expert = Math.min(this.nExperts - 1, Math.floor((this.panX + ux * visW) * this.nExperts));
    return { layer, expert };
  }

  _bindEvents() {
    const c = this.canvas;

    c.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        if (this.mode === "2d") {
          const rect = c.getBoundingClientRect();
          const { padLeft, plotW } = this._get2DLayout(rect.width, rect.height);
          const mouseU = clamp((e.clientX - rect.left - padLeft) / Math.max(1, plotW), 0, 1);
          const oldVisW = 1.0 / this.zoom;
          const anchorU = this.panX + mouseU * oldVisW;

          const factor = e.deltaY < 0 ? 1.25 : 0.8;
          this.zoom = clamp(this.zoom * factor, 1.0, 12.0);
          const newVisW = 1.0 / this.zoom;
          this.panX = clamp(anchorU - mouseU * newVisW, 0, Math.max(0, 1.0 - newVisW));
          this.render();
        } else {
          this.camDist = clamp(this.camDist + e.deltaY * 0.0025, 1.8, 5.5);
          this.render();
        }
      },
      { passive: false }
    );

    c.addEventListener("mousedown", (e) => {
      this._dragging = true;
      this._dragMoved = false;
      this._lastX = e.clientX;
      this._lastY = e.clientY;
    });

    window.addEventListener("mousemove", (e) => {
      if (!this._dragging) return;
      const dx = e.clientX - this._lastX;
      const dy = e.clientY - this._lastY;
      if (Math.abs(dx) + Math.abs(dy) > 3) this._dragMoved = true;
      this._lastX = e.clientX;
      this._lastY = e.clientY;

      if (this.mode === "2d" && this.zoom > 1.0) {
        const rect = c.getBoundingClientRect();
        const { plotW } = this._get2DLayout(rect.width, rect.height);
        const visW = 1.0 / this.zoom;
        this.panX = clamp(this.panX - (dx / Math.max(1, plotW)) * visW, 0, Math.max(0, 1.0 - visW));
        this.render();
      } else if (this.mode === "3d") {
        this.yaw += dx * 0.008;
        this.pitch = clamp(this.pitch + dy * 0.007, -1.15, 1.15);
        this.render();
      }
    });

    window.addEventListener("mouseup", () => {
      this._dragging = false;
    });

    c.addEventListener("mousemove", (e) => {
      if (this.mode !== "2d") return;
      const hit = this._hitTest2D(e.clientX, e.clientY);
      if (!hit || !this.currentFrame || !this.currentFrame.meta.moe) {
        this.hoverCell = null;
        if (this.onHover) this.onHover(null);
        return;
      }
      const { layer, expert } = hit;
      const moe = this.currentFrame.meta.moe;
      if (!this._isMoELayer(layer, moe)) {
        this.hoverCell = { layer, expert: -1, isDense: true };
        if (this.onHover) {
          this.onHover({ layer, expert: -1, isDense: true });
        }
        this.render();
        return;
      }
      this.hoverCell = hit;
      const idRow = moe.topk_indices[layer] || [];
      const wRow = moe.topk_weights[layer] || [];
      const rank = idRow.indexOf(expert);
      const weight = rank >= 0 ? wRow[rank] : 0;
      const rawProb = this.currentFrame.router
        ? this.currentFrame.router[layer * this.nExperts + expert] / 255.0
        : 0;
      const sessionCount = this.cumulativeCounts
        ? this.cumulativeCounts[layer * this.nExperts + expert]
        : 0;
      const sessionTotal = Math.max(1, this.cumulativeTokens);
      if (this.onHover) {
        this.onHover({
          layer,
          expert,
          isDense: false,
          activeRank: rank,
          weight,
          rawProb,
          sessionCount,
          sessionTotal,
          sessionPct: (100.0 * sessionCount) / sessionTotal,
          entropy: moe.layer_entropy ? moe.layer_entropy[layer] : 0,
          turnover: moe.layer_turnover ? moe.layer_turnover[layer] : 0,
        });
      }
      this.render();
    });

    c.addEventListener("mouseleave", () => {
      this.hoverCell = null;
      if (this.onHover) this.onHover(null);
      this.render();
    });

    c.addEventListener("click", (e) => {
      if (this._dragMoved || this.mode !== "2d") return;
      const hit = this._hitTest2D(e.clientX, e.clientY);
      if (!hit) return;
      if (!this._isMoELayer(hit.layer)) {
        if (this.onLayerClick) this.onLayerClick(hit.layer);
        return;
      }
      if (this.onExpertClick) {
        this.onExpertClick(hit.layer, hit.expert);
      } else if (this.onLayerClick) {
        this.onLayerClick(hit.layer);
      }
    });

    c.addEventListener("dblclick", () => {
      this.resetView();
    });
  }
}
