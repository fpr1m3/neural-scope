/**
 * HiDPI Canvas2D Renderer for Sparse Autoencoder (SAE) Features.
 *
 * Supports two complementary interpretability views:
 *   1. "concepts" — Active Concepts bar view for the current/scrubbed token with
 *      live human-readable labels (Neuronpedia / local / demo), L0 & FVE metrics,
 *      active concept steering badges, and click-to-pin filtering.
 *   2. "timeline" — Token x Concept activation matrix across the streamed session.
 */

function truncLabel(text, maxChars = 46) {
  const s = String(text || "").replace(/\s+/g, " ").trim();
  if (s.length <= maxChars) return s;
  return `${s.slice(0, Math.max(4, maxChars - 1))}…`;
}

function heatColor(norm) {
  const t = Math.max(0, Math.min(1, norm));
  if (t <= 0.01) return "rgba(18, 26, 40, 0.72)";
  if (t < 0.5) {
    const u = t * 2.0;
    const r = Math.round(14 + u * 42);
    const g = Math.round(44 + u * 188);
    const b = Math.round(74 + u * 181);
    return `rgb(${r}, ${g}, ${b})`;
  }
  const u = (t - 0.5) * 2.0;
  const r = Math.round(56 + u * 199);
  const g = Math.round(232 - u * 42);
  const b = Math.round(255 - u * 195);
  return `rgb(${r}, ${g}, ${b})`;
}

export class SAERenderer {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.displayMode = "concepts"; // "concepts" | "timeline"
    this.frames = [];
    this.viewIndex = -1;
    this.pinnedFeature = null; // number | null
    this.steeredFeatures = new Map(); // feature_id -> { mode, strength }
    this.labelMap = new Map(); // feature_id -> { label, url }
    this.activeSaeInfo = null;
    this.onHover = callbacks.onHover || null;
    this.onSelectFeature = callbacks.onSelectFeature || null;
    this.onSelectFrame = callbacks.onSelectFrame || null;
    this.onOpenSaeModal = callbacks.onOpenSaeModal || null;

    this._hitRegions = [];
    this._bindEvents();
    this.resize();
  }

  _bindEvents() {
    this.canvas.addEventListener("mousemove", (e) => {
      const hit = this._hitTest(e);
      this.canvas.style.cursor = hit ? "pointer" : "default";
      if (this.onHover) {
        this.onHover(hit);
      }
    });

    this.canvas.addEventListener("mouseleave", () => {
      if (this.onHover) this.onHover(null);
    });

    this.canvas.addEventListener("click", (e) => {
      const hit = this._hitTest(e);
      if (!hit) {
        if (!this.activeSaeInfo && this.onOpenSaeModal) {
          this.onOpenSaeModal();
        }
        return;
      }
      if (typeof hit.frameIndex === "number" && this.onSelectFrame) {
        this.onSelectFrame(hit.frameIndex);
      }
      if (typeof hit.featureId === "number" && this.onSelectFeature) {
        this.onSelectFeature(hit.featureId, hit.label || "");
      }
    });
  }

  _hitTest(e) {
    const rect = this.canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    for (const r of this._hitRegions) {
      if (x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h) {
        return r;
      }
    }
    return null;
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.round(rect.width * dpr);
    this.canvas.height = Math.round(rect.height * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.render();
  }

  setState(frames, viewIndex) {
    this.frames = frames || [];
    this.viewIndex = typeof viewIndex === "number" ? viewIndex : this.frames.length - 1;
    this.render();
  }

  resolveLabel(featureId, fallbackLabel = "") {
    const cached = this.labelMap.get(Number(featureId));
    if (cached && cached.label) return cached.label;
    if (fallbackLabel) return fallbackLabel;
    return `Feature #${featureId}`;
  }

  render() {
    const ctx = this.ctx;
    const rect = this.canvas.getBoundingClientRect();
    const W = rect.width;
    const H = rect.height;
    if (W <= 0 || H <= 0) return;

    this._hitRegions = [];
    ctx.clearRect(0, 0, W, H);

    // Subtle dark observatory backdrop
    ctx.fillStyle = "#080c14";
    ctx.fillRect(0, 0, W, H);

    const frame =
      this.viewIndex >= 0 && this.viewIndex < this.frames.length
        ? this.frames[this.viewIndex]
        : null;
    const sae = frame && frame.meta ? frame.meta.sae : null;

    if (!sae) {
      this._renderEmptyState(ctx, W, H);
      return;
    }

    if (this.displayMode === "timeline") {
      this._renderTimeline(ctx, W, H, sae);
    } else {
      this._renderConcepts(ctx, W, H, sae, frame.meta);
    }
  }

  _renderEmptyState(ctx, W, H) {
    ctx.save();
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const cy = H * 0.46;

    if (this.activeSaeInfo) {
      ctx.font = '600 13px ui-monospace, "JetBrains Mono", Menlo, monospace';
      ctx.fillStyle = "#38e8ff";
      ctx.fillText(
        `SAE ATTACHED · ${this.activeSaeInfo.sae_id} (L${this.activeSaeInfo.layer} · ${(this.activeSaeInfo.d_sae || 0).toLocaleString()}F)`,
        W / 2,
        cy - 12
      );
      ctx.font = '400 12px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
      ctx.fillStyle = "#8a99b5";
      ctx.fillText("Press Generate to watch sparse human-interpretable concepts fire in real time.", W / 2, cy + 14);
    } else {
      ctx.font = '600 13px ui-monospace, "JetBrains Mono", Menlo, monospace';
      ctx.fillStyle = "#ffbe3c";
      ctx.fillText("NO SPARSE AUTOENCODER ATTACHED", W / 2, cy - 16);
      ctx.font = '400 12px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
      ctx.fillStyle = "#8a99b5";
      ctx.fillText(
        "Click SAE ▾ in the top bar (or click here) to attach Gemma Scope 2, Gemma Scope, or an instant Toy SAE.",
        W / 2,
        cy + 10
      );
    }
    ctx.restore();
  }

  _renderHeaderStrip(ctx, W, sae, meta) {
    const padX = 14;
    ctx.save();
    ctx.fillStyle = "rgba(14, 21, 34, 0.9)";
    ctx.fillRect(0, 0, W, 30);
    ctx.strokeStyle = "#1c2536";
    ctx.beginPath();
    ctx.moveTo(0, 30.5);
    ctx.lineTo(W, 30.5);
    ctx.stroke();

    ctx.font = '600 10.5px ui-monospace, "JetBrains Mono", Menlo, monospace';
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    ctx.fillStyle = "#38e8ff";
    const arch = String(sae.architecture || "sae").toUpperCase();
    const leftTxt = `L${String(sae.layer).padStart(2, "0")} · ${(sae.d_sae || 0).toLocaleString()}F · ${arch}`;
    ctx.fillText(leftTxt, padX, 15);

    const fvePct = typeof sae.fve === "number" ? `${(sae.fve * 100).toFixed(1)}%` : "—";
    const cosVal = typeof sae.recon_cos === "number" ? sae.recon_cos.toFixed(3) : "—";
    const tok = meta && meta.token_text ? meta.token_text.replace(/\n/g, "↵") : "";
    const rightTxt = `L0: ${sae.l0 ?? 0} active · FVE: ${fvePct} · Cos: ${cosVal}${tok ? ` · "${truncLabel(tok, 18)}"` : ""}`;
    ctx.textAlign = "right";
    ctx.fillStyle = "#c9d6ee";
    ctx.fillText(rightTxt, W - padX, 15);
    ctx.restore();
  }

  _renderConcepts(ctx, W, H, sae, meta) {
    this._renderHeaderStrip(ctx, W, sae, meta);

    const features = Array.isArray(sae.top_features) ? sae.top_features : [];
    const topY = 38;
    const bottomPad = 44;
    const availH = Math.max(60, H - topY - bottomPad);

    if (features.length === 0) {
      ctx.save();
      ctx.textAlign = "center";
      ctx.fillStyle = "#8a99b5";
      ctx.font = '12px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
      ctx.fillText("No active SAE features above threshold on this token.", W / 2, topY + availH / 2);
      ctx.restore();
      return;
    }

    const maxRows = Math.min(features.length, Math.max(4, Math.floor(availH / 24)));
    const rowH = Math.min(30, availH / maxRows);
    const padX = 14;
    const idColW = 68;
    const valColW = 64;
    const labelColW = Math.min(340, Math.max(150, W * 0.42));
    const barX = padX + idColW + labelColW + 10;
    const barMaxW = Math.max(60, W - barX - valColW - padX);

    ctx.save();
    for (let i = 0; i < maxRows; i++) {
      const f = features[i];
      const y = topY + i * rowH;
      const midY = y + rowH * 0.5;
      const isPinned = this.pinnedFeature === f.id;
      const steer = this.steeredFeatures.get(f.id);
      const label = this.resolveLabel(f.id, f.label);

      // Row card background
      ctx.fillStyle = isPinned
        ? "rgba(56, 232, 255, 0.14)"
        : i % 2 === 0
          ? "rgba(15, 22, 35, 0.72)"
          : "rgba(11, 16, 26, 0.55)";
      ctx.fillRect(padX - 4, y + 2, W - padX * 2 + 8, rowH - 4);
      if (isPinned || steer) {
        ctx.strokeStyle = steer
          ? steer.mode === "boost"
            ? "rgba(46, 230, 166, 0.65)"
            : steer.mode === "ablate"
              ? "rgba(255, 93, 108, 0.7)"
              : "rgba(255, 190, 60, 0.7)"
          : "rgba(56, 232, 255, 0.65)";
        ctx.lineWidth = 1;
        ctx.strokeRect(padX - 3.5, y + 2.5, W - padX * 2 + 7, rowH - 5);
      }

      // Feature ID pill
      ctx.font = '600 10.5px ui-monospace, "JetBrains Mono", Menlo, monospace';
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillStyle = isPinned ? "#38e8ff" : "#8a99b5";
      ctx.fillText(`#${f.id}`, padX + 2, midY);

      // Concept label (plus compact steering tag if active)
      let dispLabel = label;
      if (steer) {
        const tag =
          steer.mode === "boost"
            ? `[+${steer.strength}] `
            : steer.mode === "suppress"
              ? `[−${steer.strength}] `
              : "[0 ABL] ";
        dispLabel = tag + dispLabel;
      }
      ctx.font = '500 11.5px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
      ctx.fillStyle = steer ? "#fefad8" : "#e6edf8";
      ctx.fillText(truncLabel(dispLabel, Math.max(18, Math.floor(labelColW / 6.7))), padX + idColW, midY);

      // Activation bar track
      const barH = Math.max(8, rowH - 12);
      const barY = midY - barH * 0.5;
      ctx.fillStyle = "rgba(28, 37, 54, 0.85)";
      ctx.fillRect(barX, barY, barMaxW, barH);

      const norm = Math.max(0.02, Math.min(1, Number(f.norm) || 0));
      const fillW = Math.max(3, barMaxW * norm);
      const grad = ctx.createLinearGradient(barX, 0, barX + barMaxW, 0);
      grad.addColorStop(0, "#1ca8cc");
      grad.addColorStop(0.55, "#38e8ff");
      grad.addColorStop(1, "#ffbe3c");
      ctx.fillStyle = grad;
      ctx.fillRect(barX, barY, fillW, barH);

      // Numeric activation readout
      ctx.font = '600 10.5px ui-monospace, "JetBrains Mono", Menlo, monospace';
      ctx.textAlign = "right";
      ctx.fillStyle = "#ffbe3c";
      ctx.fillText(Number(f.act || 0).toFixed(2), W - padX - 2, midY);

      this._hitRegions.push({
        x: padX - 4,
        y: y + 2,
        w: W - padX * 2 + 8,
        h: rowH - 4,
        featureId: f.id,
        act: f.act,
        norm: f.norm,
        label,
      });
    }
    ctx.restore();
  }

  _renderTimeline(ctx, W, H, curSae) {
    const curFrame = this.frames[this.viewIndex];
    this._renderHeaderStrip(ctx, W, curSae, curFrame ? curFrame.meta : null);

    const saeFrames = [];
    for (let i = 0; i < this.frames.length; i++) {
      const m = this.frames[i] && this.frames[i].meta;
      if (m && m.sae) {
        saeFrames.push({ idx: i, meta: m, sae: m.sae });
      }
    }
    if (saeFrames.length === 0) return;

    // Collect top session concepts (prioritizing pinned feature + hot_features)
    const totals = new Map();
    const fallbackLabels = new Map();
    for (const sf of saeFrames) {
      for (const f of sf.sae.top_features || []) {
        totals.set(f.id, (totals.get(f.id) || 0) + (Number(f.act) || 0));
        if (f.label && !fallbackLabels.has(f.id)) fallbackLabels.set(f.id, f.label);
      }
    }
    const rankedIds = Array.from(totals.entries())
      .sort((a, b) => b[1] - a[1])
      .map((kv) => kv[0]);
    if (this.pinnedFeature !== null && !rankedIds.includes(this.pinnedFeature)) {
      rankedIds.unshift(this.pinnedFeature);
    }

    const topY = 38;
    const bottomH = 62;
    const availH = Math.max(60, H - topY - bottomH);
    const maxRows = Math.min(rankedIds.length, Math.max(4, Math.floor(availH / 20)));
    const featureIds = rankedIds.slice(0, maxRows);
    if (featureIds.length === 0) return;

    const labelW = Math.min(230, Math.max(130, W * 0.28));
    const padR = 14;
    const gridX = labelW + 8;
    const gridW = Math.max(80, W - gridX - padR);
    const maxCols = Math.min(saeFrames.length, Math.max(8, Math.floor(gridW / 18)));
    const visibleFrames = saeFrames.slice(Math.max(0, saeFrames.length - maxCols));
    const colW = gridW / Math.max(1, visibleFrames.length);
    const rowH = Math.min(26, availH / featureIds.length);

    // Find peak activation across visible slice for clean color scaling
    let peakAct = 1e-4;
    const frameMaps = visibleFrames.map((sf) => {
      const m = new Map();
      for (const f of sf.sae.top_features || []) {
        m.set(f.id, Number(f.act) || 0);
        if (f.act > peakAct) peakAct = f.act;
      }
      return m;
    });

    ctx.save();
    for (let r = 0; r < featureIds.length; r++) {
      const fid = featureIds[r];
      const y = topY + r * rowH;
      const isPinned = this.pinnedFeature === fid;
      const label = this.resolveLabel(fid, fallbackLabels.get(fid) || "");

      ctx.font = '500 10.5px ui-monospace, "JetBrains Mono", Menlo, monospace';
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillStyle = isPinned ? "#38e8ff" : "#9aaac6";
      ctx.fillText(truncLabel(`#${fid} ${label}`, Math.max(16, Math.floor((labelW - 10) / 6.3))), labelW, y + rowH * 0.5);

      for (let c = 0; c < visibleFrames.length; c++) {
        const sf = visibleFrames[c];
        const act = frameMaps[c].get(fid) || 0;
        const norm = act > 0 ? Math.pow(Math.min(1, act / peakAct), 0.72) : 0;
        const x = gridX + c * colW;

        ctx.fillStyle = heatColor(norm);
        ctx.fillRect(x + 1, y + 1, Math.max(2, colW - 2), Math.max(2, rowH - 2));

        if (sf.idx === this.viewIndex) {
          ctx.strokeStyle = "rgba(56, 232, 255, 0.75)";
          ctx.lineWidth = 1;
          ctx.strokeRect(x + 0.5, y + 0.5, Math.max(2, colW - 1), Math.max(2, rowH - 1));
        }

        this._hitRegions.push({
          x,
          y,
          w: colW,
          h: rowH,
          featureId: fid,
          frameIndex: sf.idx,
          act,
          label,
          tokenText: sf.meta.token_text || "",
        });
      }
    }

    // Bottom token labels
    const labelY = topY + featureIds.length * rowH + 10;
    ctx.font = '500 9.5px ui-monospace, "JetBrains Mono", Menlo, monospace';
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const stepSkip = Math.max(1, Math.ceil(32 / Math.max(1, colW)));
    for (let c = 0; c < visibleFrames.length; c += stepSkip) {
      const sf = visibleFrames[c];
      const tok = String(sf.meta.token_text || "").replace(/\n/g, "↵").trim() || "·";
      ctx.fillStyle = sf.idx === this.viewIndex ? "#38e8ff" : "#7788a6";
      ctx.fillText(truncLabel(tok, 8), gridX + (c + 0.5) * colW, labelY);
    }
    ctx.restore();
  }
}
