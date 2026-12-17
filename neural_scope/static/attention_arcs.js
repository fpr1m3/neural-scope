/**
 * HiDPI Canvas2D Attention Arc Visualizer + Interactive Token Rail.
 *
 * Draws smooth luminous Bezier arcs from the active/inspected token back to
 * every attended earlier token in the sequence, with:
 * - Layer selection (All Layers Mean OR specific L0..L35)
 * - Head selection (Mean, Max, OR individual H0..H31)
 * - One-click "Hide BOS Sink" toggle to reveal semantic arcs behind token 0
 * - Interactive Head Sharpness strip to spot induction/syntax heads instantly
 */

export class AttentionArcRenderer {
  constructor({ arcCanvas, tokenRail, headStrip, onSelectToken, onSelectHead }) {
    this.arcCanvas = arcCanvas;
    this.tokenRail = tokenRail;
    this.headStrip = headStrip;
    this.onSelectToken = onSelectToken;
    this.onSelectHead = onSelectHead;
    this.ctx = arcCanvas.getContext("2d");

    this.tokens = [];
    this.promptLen = 0;
    this.frame = null;
    this.activeTokenIndex = -1;
    this.hoverSourceIndex = -1;

    this.selectedLayer = -1; // -1 = All Layers Mean
    this.headMode = "mean";  // "mean" | "max" | number (0..H-1)
    this.hideSink = true;
    this.minWeight = 0.025;
    this.hiddenSinkWeight = 0;
    this.isSinkMasked = false;

    this._tokenEls = [];
    this._weights = new Float32Array(0);
    this._headSharpness = new Float32Array(0);
    this._highlightedTokens = new Set();

    this.tokenRail.addEventListener("scroll", () => this.renderArcs());
    window.addEventListener("resize", () => this.resize());
    this.resize();
  }

  setHighlightedTokens(tokenIndices) {
    this._highlightedTokens = new Set(tokenIndices || []);
    for (let i = 0; i < this._tokenEls.length; i++) {
      this._tokenEls[i].classList.toggle("tok-expert-hit", this._highlightedTokens.has(i));
    }
  }

  resize() {
    const rect = this.arcCanvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(2, Math.floor(rect.width * dpr));
    const h = Math.max(2, Math.floor(rect.height * dpr));
    if (this.arcCanvas.width !== w || this.arcCanvas.height !== h) {
      this.arcCanvas.width = w;
      this.arcCanvas.height = h;
    }
    this.renderArcs();
  }

  setPromptTokens(promptTokens) {
    this.tokens = promptTokens.slice();
    this.promptLen = promptTokens.length;
    this.frame = null;
    this._weights = new Float32Array(0);
    this.hiddenSinkWeight = 0;
    this.isSinkMasked = false;
    this.activeTokenIndex = this.tokens.length - 1;
    this._rebuildTokenRail();
    this.renderArcs();
  }

  appendToken(tokenText) {
    this.tokens.push(tokenText);
    const idx = this.tokens.length - 1;
    const chip = this._createTokenChip(tokenText, idx, false);
    this.tokenRail.appendChild(chip);
    this._tokenEls.push(chip);
  }

  syncTokens(allTokens, promptLen) {
    this.promptLen = promptLen;
    if (
      this.tokens.length === allTokens.length &&
      this._tokenEls.length === allTokens.length
    ) {
      return;
    }
    this.tokens = allTokens.slice();
    this._rebuildTokenRail();
  }

  _formatTokenLabel(raw) {
    if (raw === "\n") return "↵";
    if (raw === "\n\n") return "↵↵";
    return raw.replace(/\n/g, "↵").replace(/^ /, "·");
  }

  _createTokenChip(text, index, isPrompt) {
    const el = document.createElement("button");
    el.type = "button";
    el.className = `tok-chip ${isPrompt ? "tok-prompt" : "tok-gen"}`;
    el.dataset.index = String(index);
    el.title = `Token #${index}: ${JSON.stringify(text)}`;

    const label = document.createElement("span");
    label.className = "tok-text";
    label.textContent = this._formatTokenLabel(text);

    const weightBadge = document.createElement("span");
    weightBadge.className = "tok-weight";
    weightBadge.textContent = "";

    el.appendChild(label);
    el.appendChild(weightBadge);

    el.addEventListener("click", () => {
      if (this.onSelectToken) this.onSelectToken(index);
    });
    el.addEventListener("mouseenter", () => {
      this.hoverSourceIndex = index;
      this.renderArcs();
    });
    el.addEventListener("mouseleave", () => {
      this.hoverSourceIndex = -1;
      this.renderArcs();
    });

    return el;
  }

  _rebuildTokenRail() {
    this.tokenRail.innerHTML = "";
    this._tokenEls = [];
    const frag = document.createDocumentFragment();
    for (let i = 0; i < this.tokens.length; i++) {
      const chip = this._createTokenChip(this.tokens[i], i, i < this.promptLen);
      this._tokenEls.push(chip);
      frag.appendChild(chip);
    }
    this.tokenRail.appendChild(frag);
  }

  setFrame(frame, autoScroll = true) {
    this.frame = frame;
    this.activeTokenIndex = frame.meta.token_index;
    this._computeWeights();
    this._updateTokenChipStates(autoScroll);
    this._renderHeadStrip();
    this.renderArcs();
  }

  refresh() {
    if (!this.frame) return;
    this._computeWeights();
    this._updateTokenChipStates(false);
    this._renderHeadStrip();
    this.renderArcs();
  }

  _computeWeights() {
    const { meta, attention } = this.frame;
    const L = meta.n_layers;
    const H = meta.n_heads;
    const S = meta.attn_len;
    const offset = meta.attn_offset || 0;

    if (!L || !H || !S) {
      this._weights = new Float32Array(0);
      this.hiddenSinkWeight = 0;
      this.isSinkMasked = false;
      return;
    }

    const out = new Float32Array(S);
    const lStart = this.selectedLayer >= 0 ? Math.min(L - 1, this.selectedLayer) : 0;
    const lEnd = this.selectedLayer >= 0 ? lStart + 1 : L;
    const layerCount = lEnd - lStart;

    // Also compute per-head peak sharpness for the head selector strip
    const headSharp = new Float32Array(H);
    const sinkOffset = this.hideSink && offset === 0 && S > 1 ? 1 : 0;

    for (let l = lStart; l < lEnd; l++) {
      const lBase = l * H * S;
      for (let h = 0; h < H; h++) {
        const hBase = lBase + h * S;
        let peakNonSink = 0;
        for (let s = sinkOffset; s < S; s++) {
          const w = attention[hBase + s] / 255.0;
          if (w > peakNonSink) peakNonSink = w;
        }
        headSharp[h] += peakNonSink / layerCount;
      }

      if (typeof this.headMode === "number") {
        const h = Math.min(H - 1, Math.max(0, this.headMode));
        const hBase = lBase + h * S;
        for (let s = 0; s < S; s++) {
          out[s] += attention[hBase + s] / 255.0;
        }
      } else if (this.headMode === "max") {
        for (let s = 0; s < S; s++) {
          let m = 0;
          for (let h = 0; h < H; h++) {
            const v = attention[lBase + h * S + s];
            if (v > m) m = v;
          }
          out[s] += m / 255.0;
        }
      } else {
        // Mean across heads
        const invH = 1.0 / (H * 255.0);
        for (let h = 0; h < H; h++) {
          const hBase = lBase + h * S;
          for (let s = 0; s < S; s++) {
            out[s] += attention[hBase + s] * invH;
          }
        }
      }
    }

    if (layerCount > 1) {
      const invL = 1.0 / layerCount;
      for (let s = 0; s < S; s++) out[s] *= invL;
    }

    // Mask Token 0 attention sink without renormalizing remaining weights so
    // displayed percentages stay truthful and quantization noise is never amplified.
    if (this.hideSink && offset === 0 && S > 1) {
      this.hiddenSinkWeight = out[0];
      this.isSinkMasked = true;
      out[0] = 0.0;
    } else {
      this.hiddenSinkWeight = 0;
      this.isSinkMasked = false;
    }

    this._weights = out;
    this._headSharpness = headSharp;
  }

  _renderHeadStrip() {
    if (!this.headStrip || !this.frame) return;
    const H = this.frame.meta.n_heads;
    if (this.headStrip.childElementCount !== H) {
      this.headStrip.innerHTML = "";
      const frag = document.createDocumentFragment();
      for (let h = 0; h < H; h++) {
        const bar = document.createElement("button");
        bar.type = "button";
        bar.className = "head-pill";
        bar.title = `Click to solo Head H${h}`;
        bar.dataset.head = String(h);
        bar.addEventListener("click", () => {
          if (this.onSelectHead) {
            this.onSelectHead(this.headMode === h ? "mean" : h);
          }
        });
        frag.appendChild(bar);
      }
      this.headStrip.appendChild(frag);
    }

    const children = this.headStrip.children;
    for (let h = 0; h < H; h++) {
      const el = children[h];
      const sharp = Math.min(1, this._headSharpness[h] * 1.45);
      el.style.setProperty("--sharp", sharp.toFixed(3));
      el.classList.toggle("active", this.headMode === h);
    }
  }

  _updateTokenChipStates(autoScroll) {
    if (!this.frame) return;
    const offset = this.frame.meta.attn_offset || 0;
    const activeIdx = this.activeTokenIndex;

    // Find top-3 attended positions to display weight badges
    const ranked = [];
    for (let s = 0; s < this._weights.length; s++) {
      const tokIdx = offset + s;
      if (tokIdx <= activeIdx && this._weights[s] >= this.minWeight) {
        ranked.push([tokIdx, this._weights[s]]);
      }
    }
    ranked.sort((a, b) => b[1] - a[1]);
    const topSet = new Set(ranked.slice(0, 4).map((x) => x[0]));

    for (let i = 0; i < this._tokenEls.length; i++) {
      const el = this._tokenEls[i];
      const isActive = i === activeIdx;
      const isFuture = i > activeIdx;
      el.classList.toggle("tok-active", isActive);
      el.classList.toggle("tok-future", isFuture);
      el.classList.toggle("tok-expert-hit", this._highlightedTokens.has(i));

      const s = i - offset;
      const w = s >= 0 && s < this._weights.length && !isFuture ? this._weights[s] : 0;
      const glow = w >= this.minWeight ? Math.min(1, Math.pow(w, 0.6)) : 0;
      el.style.setProperty("--attn", glow.toFixed(3));

      const badge = el.querySelector(".tok-weight");
      if (badge) {
        badge.textContent = topSet.has(i) ? `${Math.round(w * 100)}%` : "";
      }
    }

    if (autoScroll && activeIdx >= 0 && this._tokenEls[activeIdx]) {
      const chip = this._tokenEls[activeIdx];
      const targetScroll = chip.offsetLeft - this.tokenRail.clientWidth + chip.offsetWidth + 44;
      if (targetScroll > this.tokenRail.scrollLeft) {
        this.tokenRail.scrollLeft = targetScroll;
      }
    }
  }

  renderArcs() {
    const ctx = this.ctx;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = this.arcCanvas.width / dpr;
    const h = this.arcCanvas.height / dpr;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    // Subtle baseline rail
    ctx.strokeStyle = "rgba(110, 140, 190, 0.16)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h - 2);
    ctx.lineTo(w, h - 2);
    ctx.stroke();

    if (!this.frame || this.activeTokenIndex < 0 || !this._tokenEls[this.activeTokenIndex]) {
      ctx.restore();
      return;
    }

    const railRect = this.tokenRail.getBoundingClientRect();
    const canvasRect = this.arcCanvas.getBoundingClientRect();
    const activeChip = this._tokenEls[this.activeTokenIndex];
    const activeRect = activeChip.getBoundingClientRect();
    const targetX = activeRect.left + activeRect.width * 0.5 - canvasRect.left;
    const baseY = h - 3;

    const offset = this.frame.meta.attn_offset || 0;
    const arcs = [];

    for (let s = 0; s < this._weights.length; s++) {
      const weight = this._weights[s];
      if (weight < this.minWeight) continue;
      const tokIdx = offset + s;
      if (tokIdx > this.activeTokenIndex || tokIdx >= this._tokenEls.length) continue;

      const chip = this._tokenEls[tokIdx];
      const chipRect = chip.getBoundingClientRect();
      if (chipRect.left > railRect.right + 40) continue;

      const rawSrcX = chipRect.left + chipRect.width * 0.5 - canvasRect.left;
      const srcX = Math.max(-18, rawSrcX);
      arcs.push({ tokIdx, srcX, weight });
    }

    // Draw weaker arcs first so strongest attention beams sit crisply on top
    arcs.sort((a, b) => a.weight - b.weight);

    for (const arc of arcs) {
      const dist = Math.abs(targetX - arc.srcX);
      const isHovered = this.hoverSourceIndex === arc.tokIdx;
      const dimOthers = this.hoverSourceIndex >= 0 && !isHovered;
      const strength = Math.min(1.0, Math.pow(arc.weight, 0.62));

      // Color encodes span: local syntax = cyan, mid-range = violet, long-range retrieval = amber-gold
      let r, g, b;
      const distNorm = Math.min(1.0, dist / Math.max(180, w * 0.65));
      if (distNorm < 0.35) {
        // Electric Cyan
        r = 56; g = 224; b = 255;
      } else if (distNorm < 0.7) {
        // Luminous Indigo-Violet
        r = 168; g = 132; b = 255;
      } else {
        // Warm Amber-Gold
        r = 255; g = 192; b = 68;
      }

      const alpha = dimOthers
        ? 0.08
        : Math.min(0.96, (isHovered ? 0.96 : 0.16 + strength * 0.82));
      const lineW = (isHovered ? 3.2 : 1.0 + strength * 4.0);

      // Arc apex height scales smoothly with horizontal distance & canvas height
      const apex = Math.min(h - 14, Math.max(18, Math.pow(dist, 0.72) * 1.45));
      const midX = (arc.srcX + targetX) * 0.5;

      // Soft bloom pass for high-weight arcs
      if ((strength > 0.42 || isHovered) && !dimOthers) {
        ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${(alpha * 0.28).toFixed(3)})`;
        ctx.lineWidth = lineW * 3.0;
        ctx.beginPath();
        if (dist < 4) {
          // Self-attention loop
          ctx.arc(targetX, baseY - 12, 10, 0, Math.PI * 2);
        } else {
          ctx.moveTo(arc.srcX, baseY);
          ctx.quadraticCurveTo(midX, baseY - apex * 1.65, targetX, baseY);
        }
        ctx.stroke();
      }

      ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`;
      ctx.lineWidth = lineW;
      ctx.beginPath();
      if (dist < 4) {
        ctx.arc(targetX, baseY - 12, 10, 0, Math.PI * 2);
      } else {
        ctx.moveTo(arc.srcX, baseY);
        ctx.quadraticCurveTo(midX, baseY - apex * 1.65, targetX, baseY);
      }
      ctx.stroke();

      // Anchor dot at attended source token
      ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${Math.min(1, alpha + 0.15).toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(arc.srcX, baseY - 1, Math.max(2, lineW * 0.75), 0, Math.PI * 2);
      ctx.fill();

      // Weight callout when hovered
      if (isHovered) {
        const label = `${(arc.weight * 100).toFixed(1)}%`;
        ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
        const tw = ctx.measureText(label).width;
        const lx = Math.max(8, Math.min(w - tw - 14, midX - tw * 0.5));
        const ly = Math.max(18, baseY - apex * 0.85 - 6);
        ctx.fillStyle = "rgba(10, 14, 22, 0.92)";
        ctx.fillRect(lx - 5, ly - 12, tw + 10, 17);
        ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, 0.85)`;
        ctx.lineWidth = 1;
        ctx.strokeRect(lx - 5, ly - 12, tw + 10, 17);
        ctx.fillStyle = "#f4f7fb";
        ctx.fillText(label, lx, ly);
      }
    }

    // Active target beacon on the current token
    if (targetX >= -10 && targetX <= w + 10) {
      ctx.fillStyle = "#38e8ff";
      ctx.beginPath();
      ctx.arc(targetX, baseY - 1, 4.5, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.restore();
  }
}
