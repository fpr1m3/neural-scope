/**
 * Neural Scope Main Application Controller.
 * Connects binary WebSocket telemetry to the WebGL2 Neuron Observatory,
 * MoE Routing Matrix & 3D Circuit Pathways, HiDPI Attention Arcs,
 * History Ring-Buffer Scrubber, and Live Telemetry Inspector.
 */

import { AttentionArcRenderer } from "/static/attention_arcs.js";
import { MoERoutingRenderer } from "/static/moe_viz.js";
import { decodeBinaryFrame } from "/static/protocol.js";
import { NeuronWebGLRenderer } from "/static/webgl_neurons.js";

const MAX_HISTORY = 256;

const COLORMAP_GRADIENTS = {
  cyber: "linear-gradient(90deg, #2ee6ff, #0c1018, #ffbe3c)",
  inferno: "linear-gradient(90deg, #090915, #7d1b6e, #fa9823, #fefad8)",
  biolum: "linear-gradient(90deg, #d65cff, #080b10, #29fab7)",
  thermal: "linear-gradient(90deg, #4294ff, #0c1018, #ff4738)",
};

const MOE_COLORMAP_GRADIENTS = {
  cyber: "linear-gradient(90deg, #0a101a, #38d8ff, #ffc03e, #fff8dc)",
  inferno: "linear-gradient(90deg, #0b0918, #761880, #f47a24, #fff8d6)",
  biolum: "linear-gradient(90deg, #08121a, #1cc4b2, #d2ffe8)",
  thermal: "linear-gradient(90deg, #0b1024, #b42a54, #ffecce)",
};

const MOE_PRESETS = [
  {
    label: "Think + Code",
    prompt: "Explain sparse Top-8 MoE routing with <think> reasoning and a concise Python implementation.",
  },
  {
    label: "Math Proof",
    prompt: "Calculate the active FLOPs ratio for Qwen3-30B-A3B with 128 experts and Top-8 routing.",
  },
  {
    label: "Story",
    prompt: "Describe a 48-layer Mixture-of-Experts network as a poetic metaphor of luminous switchboards.",
  },
];

const state = {
  ws: null,
  modelInfo: null,
  isMoE: false,
  streaming: false,
  paused: false,
  followLive: true,
  viewMode: "2d",        // "2d" | "3d"
  source: "mlp",         // "experts" | "mlp" | "residual"
  normMode: "delta",     // "delta" | "raw"
  moeDisplay: "current", // "current" | "heatmap"
  moeTab: "hot",         // "hot" | "layer" | "neurons"
  maxTps: 12,
  selectedLayer: -1,
  pinnedExpert: null,    // { layer, expert } | null
  pinnedTokenSet: new Set(),
  headMode: "mean",
  promptTokens: [],
  allTokens: [],
  frames: [],            // Ring buffer of decoded ActivationFrame objects
  viewIndex: -1,
};

// DOM Elements
const $ = (id) => document.getElementById(id);
const modelBadge = $("model-badge");
const statTps = $("stat-tps");
const statMs = $("stat-ms");
const statNeuronsLabel = $("stat-neurons-label");
const statNeurons = $("stat-neurons");
const metricMoeRouting = $("metric-moe-routing");
const statMoe = $("stat-moe");
const statStep = $("stat-step");
const connPill = $("conn-pill");
const connLabel = $("conn-label");
const promptForm = $("prompt-form");
const promptInput = $("prompt-input");
const presetGroup = $("preset-group");
const btnStop = $("btn-stop");
const btnPause = $("btn-pause");
const btnStep = $("btn-step");
const speedSelect = $("speed-select");
const scrubber = $("history-scrubber");
const btnLive = $("btn-live");
const primaryPanelTitle = $("primary-panel-title");
const neuronDimsLabel = $("neuron-dims-label");
const neuronHud = $("neuron-hud");
const legendBar = $("legend-bar");
const legendLo = $("legend-lo");
const legendHi = $("legend-hi");
const layerRail = $("layer-rail");
const neuronCanvas = $("neuron-canvas");
const moeCanvas = $("moe-canvas");
const btnSourceExperts = $("btn-source-experts");
const btnSourceMlp = $("btn-source-mlp");
const moeDisplayGroup = $("moe-display-group");
const moePathwaysWrap = $("moe-pathways-wrap");
const moePathwaysToggle = $("moe-pathways-toggle");
const normGroup = $("norm-group");
const gateSliderWrap = $("gate-slider-wrap");
const attnScopeLabel = $("attn-scope-label");
const attnLayerSelect = $("attn-layer-select");
const attnHeadSelect = $("attn-head-select");
const hideSinkToggle = $("hide-sink-toggle");
const attnMinSlider = $("attn-min-slider");
const transcriptBody = $("transcript-body");
const transcriptHint = $("transcript-hint");
const logitsList = $("logits-list");
const spikesList = $("spikes-list");
const inspectorPanelTitle = $("inspector-panel-title");
const inspectorPanelHint = $("inspector-panel-hint");
const moeInspectorTabs = $("moe-inspector-tabs");
const moeTelemetryBox = $("moe-telemetry-box");
const moeEntropyVal = $("moe-entropy-val");
const moeEntropyBar = $("moe-entropy-bar");
const moeTurnoverVal = $("moe-turnover-val");
const moeTurnoverBar = $("moe-turnover-bar");
const pinnedExpertBar = $("pinned-expert-bar");
const pinnedExpertLabel = $("pinned-expert-label");
const btnClearExpert = $("btn-clear-expert");

function defaultHudText() {
  if (state.isMoE && state.source === "experts") {
    if (state.viewMode === "3d") {
      return "Drag to orbit 3D expert circuits · Scroll to zoom · Click layer rail to solo · Double-click to reset";
    }
    const modeTag = state.moeDisplay === "heatmap" ? "Session Heatmap" : "Top-K Routing";
    return `${modeTag} · Scroll to zoom · Click any expert (L,E) to highlight its tokens · Click layer rail to solo`;
  }
  return state.viewMode === "2d"
    ? `Zoom ${neuronRenderer.zoom.toFixed(1)}× · Scroll to zoom · Drag to pan · Click layer to solo`
    : "Drag to orbit 3D layer stack · Scroll to tilt · Double-click to reset";
}

// Renderers
const neuronRenderer = new NeuronWebGLRenderer(neuronCanvas, {
  onHover: (info) => {
    if (!info) {
      neuronHud.textContent = defaultHudText();
      return;
    }
    const sign = info.signed >= 0 ? "+" : "";
    neuronHud.textContent = `L${String(info.layer).padStart(2, "0")} · Neuron #${info.neuron.toLocaleString()} · val ${sign}${info.signed.toFixed(3)} · ${info.zoom.toFixed(1)}×`;
  },
  onLayerClick: (layer) => {
    setSelectedLayer(state.selectedLayer === layer ? -1 : layer);
  },
});

const moeRenderer = new MoERoutingRenderer(moeCanvas, {
  onHover: (info) => {
    if (!info) {
      neuronHud.textContent = defaultHudText();
      return;
    }
    const status =
      info.activeRank >= 0
        ? `ACTIVE #${info.activeRank + 1} (w=${info.weight.toFixed(3)}, p=${info.rawProb.toFixed(3)})`
        : `dormant (p=${info.rawProb.toFixed(3)})`;
    neuronHud.textContent =
      `L${String(info.layer).padStart(2, "0")} · E${String(info.expert).padStart(3, "0")} · ${status} · ` +
      `Session ${info.sessionCount}/${info.sessionTotal} (${info.sessionPct.toFixed(0)}%)`;
  },
  onExpertClick: (layer, expert) => {
    if (
      state.pinnedExpert &&
      state.pinnedExpert.layer === layer &&
      state.pinnedExpert.expert === expert
    ) {
      setPinnedExpert(null);
    } else {
      setPinnedExpert({ layer, expert }, true);
    }
  },
  onLayerClick: (layer) => {
    setSelectedLayer(state.selectedLayer === layer ? -1 : layer);
  },
});

const attnRenderer = new AttentionArcRenderer({
  arcCanvas: $("arc-canvas"),
  tokenRail: $("token-rail"),
  headStrip: $("head-strip"),
  onSelectToken: (tokenIndex) => {
    const idx = state.frames.findIndex((f) => f.meta.token_index === tokenIndex);
    if (idx >= 0) {
      state.followLive = false;
      btnLive.classList.remove("active");
      showFrameAt(idx, false);
    }
  },
  onSelectHead: (headMode) => {
    setHeadMode(headMode);
  },
});

function setConnStatus(status, label) {
  connPill.className = `conn-pill ${status}`;
  connLabel.textContent = label;
}

function updateLegend() {
  const cmap = $("colormap-select").value;
  if (state.isMoE && state.source === "experts") {
    legendBar.style.background = MOE_COLORMAP_GRADIENTS[cmap] || MOE_COLORMAP_GRADIENTS.cyber;
    legendLo.textContent = state.moeDisplay === "heatmap" ? "0" : "0.0";
    legendHi.textContent = state.moeDisplay === "heatmap" ? "Hot" : "Top-1";
  } else {
    legendBar.style.background = COLORMAP_GRADIENTS[cmap] || COLORMAP_GRADIENTS.cyber;
    legendLo.textContent = "−";
    legendHi.textContent = "+";
  }
}

function syncPrimaryCanvasVisibility() {
  const showingExperts = state.isMoE && state.source === "experts";
  moeCanvas.classList.toggle("hidden", !showingExperts);
  neuronCanvas.classList.toggle("hidden", showingExperts);
  moeDisplayGroup.classList.toggle("hidden", !showingExperts);
  moePathwaysWrap.classList.toggle("hidden", !showingExperts);
  normGroup.classList.toggle("hidden", showingExperts);
  gateSliderWrap.classList.toggle("hidden", showingExperts);
  layerRail.classList.toggle("moe-aligned", showingExperts && state.viewMode === "2d");

  if (showingExperts) {
    primaryPanelTitle.textContent =
      state.viewMode === "3d" ? "3D EXPERT CIRCUIT PATHWAYS" : "MOE EXPERT ROUTING MATRIX";
  } else {
    primaryPanelTitle.textContent = "NEURON ACTIVATION MATRIX";
  }

  updateLegend();
  neuronHud.textContent = defaultHudText();
  if (showingExperts) {
    moeRenderer.resize();
  } else {
    neuronRenderer.resize();
  }
}

function setSource(src, notifyServer = true) {
  state.source = src;
  document.querySelectorAll("[data-source]").forEach((b) => {
    b.classList.toggle("active", b.dataset.source === src);
  });
  syncPrimaryCanvasVisibility();
  if (notifyServer) {
    sendJson({ type: "config", source: src });
  }
  if (state.viewIndex >= 0 && state.viewIndex < state.frames.length) {
    showFrameAt(state.viewIndex, false);
  }
}

function configurePresetsForModel(isMoE) {
  if (!isMoE) return;
  promptInput.value = MOE_PRESETS[0].prompt;
  presetGroup.innerHTML = "";
  for (const item of MOE_PRESETS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn-chip";
    btn.dataset.preset = item.prompt;
    btn.textContent = item.label;
    btn.addEventListener("click", () => {
      promptInput.value = item.prompt;
      triggerGenerate();
    });
    presetGroup.appendChild(btn);
  }
}

function populateModelSelectors(info) {
  state.modelInfo = info;
  state.isMoE = Boolean(info.is_moe && info.n_experts > 0);

  if (state.isMoE) {
    const sharedTag = info.has_shared_expert ? "+S" : "";
    modelBadge.textContent =
      `${info.model_id} · ${info.n_layers}L · ${info.n_experts}E (Top-${info.moe_top_k}${sharedTag}) · ${info.n_heads}H · ${info.device.toUpperCase()}`;
    statNeuronsLabel.textContent = "ACTIVE EXPERTS";
    statNeurons.textContent = `Top-${info.moe_top_k} / ${info.n_experts}E`;
    metricMoeRouting.classList.remove("hidden");

    btnSourceExperts.classList.remove("hidden");
    btnSourceMlp.textContent = "MoE MLP";
    inspectorPanelTitle.textContent = "MOE TELEMETRY";
    inspectorPanelHint.classList.add("hidden");
    moeInspectorTabs.classList.remove("hidden");
    moeTelemetryBox.classList.remove("hidden");

    moeRenderer.nLayers = info.n_layers;
    moeRenderer.nExperts = info.n_experts;
    moeRenderer.topK = info.moe_top_k;
    neuronDimsLabel.textContent = `${info.n_layers}L × ${info.n_experts}E · Top-${info.moe_top_k}`;

    configurePresetsForModel(true);
    setSource("experts", false);
  } else {
    const totalN = (info.total_mlp_neurons || info.n_layers * info.mlp_dim || 0).toLocaleString();
    modelBadge.textContent = `${info.model_id} · ${info.n_layers}L · ${info.n_heads}H · ${info.device.toUpperCase()}`;
    statNeuronsLabel.textContent = "NEURONS LIVE";
    statNeurons.textContent = totalN;
    metricMoeRouting.classList.add("hidden");

    btnSourceExperts.classList.add("hidden");
    btnSourceMlp.textContent = "MLP SwiGLU";
    inspectorPanelTitle.textContent = "TOP FIRING NEURONS";
    inspectorPanelHint.classList.remove("hidden");
    moeInspectorTabs.classList.add("hidden");
    moeTelemetryBox.classList.add("hidden");
    pinnedExpertBar.classList.add("hidden");
    neuronDimsLabel.textContent = `${info.n_layers}L × ${(info.mlp_dim || 0).toLocaleString()}N`;

    setSource("mlp", false);
  }

  // Populate layer dropdown
  attnLayerSelect.innerHTML = '<option value="-1">All (Mean)</option>';
  for (let l = 0; l < info.n_layers; l++) {
    const opt = document.createElement("option");
    opt.value = String(l);
    opt.textContent = `L${String(l).padStart(2, "0")}`;
    attnLayerSelect.appendChild(opt);
  }

  // Populate head dropdown
  attnHeadSelect.innerHTML = '<option value="mean">Mean</option><option value="max">Max</option>';
  for (let h = 0; h < info.n_heads; h++) {
    const opt = document.createElement("option");
    opt.value = String(h);
    opt.textContent = `H${String(h).padStart(2, "0")}`;
    attnHeadSelect.appendChild(opt);
  }

  // Build per-layer rail (aligned 1:1 with matrix rows even at 48 layers)
  layerRail.innerHTML = "";
  const isDenseRail = info.n_layers >= 40;
  layerRail.classList.toggle("dense-layers", isDenseRail);
  const frag = document.createDocumentFragment();
  for (let l = 0; l < info.n_layers; l++) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "layer-row-bar";
    btn.dataset.layer = String(l);
    const fillCls = state.isMoE ? "layer-energy-fill moe-fill" : "layer-energy-fill";
    const showNum = !isDenseRail || l % 2 === 0 || l === info.n_layers - 1;
    const labelTxt = showNum ? String(l).padStart(2, "0") : "";
    btn.innerHTML = `<span>${labelTxt}</span><span class="${fillCls}" style="width:12%"></span>`;
    btn.addEventListener("click", () => {
      setSelectedLayer(state.selectedLayer === l ? -1 : l);
    });
    frag.appendChild(btn);
  }
  layerRail.appendChild(frag);
}

function setSelectedLayer(layer) {
  state.selectedLayer = layer;
  neuronRenderer.selectedLayer = layer;
  moeRenderer.selectedLayer = layer;
  attnRenderer.selectedLayer = layer;
  attnLayerSelect.value = String(layer);

  for (const el of layerRail.children) {
    el.classList.toggle("selected", Number(el.dataset.layer) === layer);
  }
  updateAttnScopeLabel();
  neuronRenderer.render();
  moeRenderer.render();
  attnRenderer.refresh();

  if (state.isMoE && state.viewIndex >= 0 && state.frames[state.viewIndex]) {
    renderMoEInspector(state.frames[state.viewIndex]);
  }
}

function computePinnedExpertHits(pinned) {
  const hits = new Set();
  if (!pinned) return hits;
  const { layer, expert } = pinned;
  for (const f of state.frames) {
    const moe = f.meta && f.meta.moe;
    if (!moe || !moe.topk_indices || !moe.topk_indices[layer]) continue;
    if (moe.topk_indices[layer].includes(expert)) {
      hits.add(f.meta.token_index);
    }
  }
  return hits;
}

function setPinnedExpert(pinned, syncLayer = false) {
  state.pinnedExpert = pinned;
  moeRenderer.pinnedExpert = pinned;
  state.pinnedTokenSet = computePinnedExpertHits(pinned);

  if (pinned) {
    const total = Math.max(1, state.frames.length);
    const count = state.pinnedTokenSet.size;
    const pct = ((100.0 * count) / total).toFixed(0);
    pinnedExpertLabel.textContent =
      `L${String(pinned.layer).padStart(2, "0")}·E${String(pinned.expert).padStart(3, "0")} · ${count}/${total} tok (${pct}%)`;
    pinnedExpertBar.classList.remove("hidden");
    transcriptHint.textContent = `Highlighted: L${String(pinned.layer).padStart(2, "0")}·E${pinned.expert} (${count} hits)`;
    if (syncLayer) {
      setSelectedLayer(pinned.layer);
    }
  } else {
    pinnedExpertBar.classList.add("hidden");
    transcriptHint.textContent = "Click any token to inspect";
  }

  attnRenderer.setHighlightedTokens(state.pinnedTokenSet);
  moeRenderer.render();
  if (state.viewIndex >= 0 && state.frames[state.viewIndex]) {
    const curFrame = state.frames[state.viewIndex];
    renderTranscript(curFrame.meta.token_index);
    if (state.isMoE) renderMoEInspector(curFrame);
  }
}

function setHeadMode(mode) {
  state.headMode = mode;
  attnRenderer.headMode = mode;
  attnHeadSelect.value = String(mode);
  updateAttnScopeLabel();
  attnRenderer.refresh();
}

function updateAttnScopeLabel() {
  const lStr = state.selectedLayer >= 0 ? `Layer L${String(state.selectedLayer).padStart(2, "0")}` : "All Layers";
  const hStr =
    typeof state.headMode === "number"
      ? `Head H${String(state.headMode).padStart(2, "0")}`
      : state.headMode === "max"
        ? "Max Heads"
        : "Mean Heads";
  attnScopeLabel.textContent = `${lStr} · ${hStr}`;
}

function updateLayerRail(frame) {
  const m = frame.meta;
  const bars = layerRail.children;
  if (state.isMoE && state.source === "experts" && m.moe) {
    const ent = m.moe.layer_entropy || [];
    const turn = m.moe.layer_turnover || [];
    const topkIdx = m.moe.topk_indices || [];
    const topkW = m.moe.topk_weights || [];
    for (let i = 0; i < Math.min(bars.length, m.n_layers); i++) {
      const fill = bars[i].querySelector(".layer-energy-fill");
      const hVal = ent[i] ?? 0;
      const tVal = turn[i] ?? 0;
      // Show routing sharpness (1 - entropy) or turnover energy cleanly
      if (fill) {
        fill.classList.add("moe-fill");
        const pct = Math.max(8, Math.round((1.0 - hVal * 0.85) * 100));
        fill.style.width = `${pct}%`;
      }
      const topE = topkIdx[i] && topkIdx[i].length ? `E${topkIdx[i][0]}` : "—";
      const topW = topkW[i] && topkW[i].length ? `${(topkW[i][0] * 100).toFixed(1)}%` : "";
      bars[i].title = `Layer L${i}: Entropy=${hVal.toFixed(2)}, Drift=${Math.round(tVal * 100)}%, Top-1=${topE} (${topW})`;
    }
    return;
  }

  const layerStats = m.layer_stats;
  if (!layerStats || !layerStats.length) return;
  let maxL2 = 1e-4;
  for (const s of layerStats) {
    if (s.l2 > maxL2) maxL2 = s.l2;
  }
  for (let i = 0; i < Math.min(bars.length, layerStats.length); i++) {
    const fill = bars[i].querySelector(".layer-energy-fill");
    if (fill) {
      fill.classList.remove("moe-fill");
      const pct = Math.max(6, Math.round((layerStats[i].l2 / maxL2) * 100));
      fill.style.width = `${pct}%`;
    }
    bars[i].title = `Layer L${i}: L2=${layerStats[i].l2}, peak=${layerStats[i].peak}, active=${layerStats[i].active_pct}%`;
  }
}

function computeCumulativeCountsUpTo(endIdx) {
  if (!state.isMoE || !state.modelInfo || endIdx < 0) return null;
  const L = state.modelInfo.n_layers;
  const E = state.modelInfo.n_experts;
  const counts = new Int32Array(L * E);
  const limit = Math.min(endIdx, state.frames.length - 1);
  for (let i = 0; i <= limit; i++) {
    const moe = state.frames[i].meta && state.frames[i].meta.moe;
    if (!moe || !moe.topk_indices) continue;
    for (let l = 0; l < Math.min(L, moe.topk_indices.length); l++) {
      const row = moe.topk_indices[l];
      const base = l * E;
      for (let k = 0; k < row.length; k++) {
        const e = row[k];
        if (e >= 0 && e < E) counts[base + e] += 1;
      }
    }
  }
  return counts;
}

function renderLogits(topLogits) {
  if (!topLogits || !topLogits.length) return;
  logitsList.innerHTML = "";
  const frag = document.createDocumentFragment();
  for (const item of topLogits) {
    const row = document.createElement("div");
    row.className = "logit-row";
    const tokLabel = (item.text ?? "").replace(/\n/g, "↵");
    const pct = Math.round((item.prob || 0) * 100);
    row.innerHTML = `
      <span class="logit-tok"></span>
      <div class="logit-bar-bg"><div class="logit-bar-fill" style="width:${Math.max(2, pct)}%"></div></div>
      <span class="logit-prob">${pct}%</span>
    `;
    row.querySelector(".logit-tok").textContent = tokLabel || "∅";
    frag.appendChild(row);
  }
  logitsList.appendChild(frag);
}

function renderTopSpikes(topNeurons, normMode) {
  if (!topNeurons || !topNeurons.length) return;
  spikesList.innerHTML = "";
  const frag = document.createDocumentFragment();
  for (const item of topNeurons.slice(0, 10)) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "spike-item";
    const val = normMode === "delta" ? item.z : item.raw;
    const isPos = val >= 0;
    const suffix = normMode === "delta" ? "σ" : "";
    btn.innerHTML = `
      <span class="spike-id">L${String(item.layer).padStart(2, "0")} · N${item.neuron}</span>
      <span class="${isPos ? "spike-pos" : "spike-neg"}">${isPos ? "+" : ""}${val.toFixed(2)}${suffix}</span>
    `;
    btn.addEventListener("click", () => {
      if (state.isMoE && state.source === "experts") {
        setSource("residual", false);
      }
      setSelectedLayer(item.layer);
      neuronRenderer.focusNeuron(item.layer, item.neuron);
    });
    frag.appendChild(btn);
  }
  spikesList.appendChild(frag);
}

function renderMoEInspector(frame) {
  const m = frame.meta;
  const moe = m.moe;
  if (!moe) {
    renderTopSpikes(m.top_neurons, m.norm_mode);
    return;
  }

  const selLayer = state.selectedLayer;
  const ent =
    selLayer >= 0 && moe.layer_entropy && moe.layer_entropy[selLayer] !== undefined
      ? moe.layer_entropy[selLayer]
      : moe.mean_entropy ?? 0;
  const turn =
    selLayer >= 0 && moe.layer_turnover && moe.layer_turnover[selLayer] !== undefined
      ? moe.layer_turnover[selLayer]
      : moe.mean_turnover ?? 0;

  moeEntropyVal.textContent = `${ent.toFixed(2)}${selLayer >= 0 ? ` (L${selLayer})` : ""}`;
  moeEntropyBar.style.width = `${Math.round(ent * 100)}%`;
  moeTurnoverVal.textContent = `${Math.round(turn * 100)}%`;
  moeTurnoverBar.style.width = `${Math.round(turn * 100)}%`;
  statMoe.textContent = `H ${ent.toFixed(2)} · Δ ${Math.round(turn * 100)}%`;

  if (state.moeTab === "neurons") {
    renderTopSpikes(m.top_neurons, m.norm_mode);
    return;
  }

  spikesList.innerHTML = "";
  const frag = document.createDocumentFragment();

  if (state.moeTab === "layer") {
    const targetL = selLayer >= 0 ? selLayer : 0;
    const ids = (moe.topk_indices && moe.topk_indices[targetL]) || [];
    const ws = (moe.topk_weights && moe.topk_weights[targetL]) || [];
    const maxW = Math.max(0.01, ws[0] || 0.2);

    for (let k = 0; k < ids.length; k++) {
      const e = ids[k];
      const w = ws[k] || 0;
      const isPinned =
        state.pinnedExpert &&
        state.pinnedExpert.layer === targetL &&
        state.pinnedExpert.expert === e;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `expert-row${isPinned ? " pinned" : ""}`;
      const barPct = Math.max(4, Math.round((w / maxW) * 100));
      btn.innerHTML = `
        <span class="spike-id">L${String(targetL).padStart(2, "0")}·E${String(e).padStart(3, "0")}</span>
        <div class="expert-bar-bg"><div class="expert-bar-fill" style="width:${barPct}%"></div></div>
        <span class="expert-val">${(w * 100).toFixed(1)}%</span>
      `;
      btn.addEventListener("click", () => {
        if (isPinned) {
          setPinnedExpert(null);
        } else {
          setPinnedExpert({ layer: targetL, expert: e }, true);
          moeRenderer.focusExpert(targetL, e);
        }
      });
      frag.appendChild(btn);
    }
    spikesList.appendChild(frag);
    return;
  }

  // Default "hot" tab: hottest experts in the current session
  const hot = moe.hot_experts || [];
  const maxPct = Math.max(10, hot.length ? hot[0].pct : 100);
  for (const item of hot.slice(0, 12)) {
    const isPinned =
      state.pinnedExpert &&
      state.pinnedExpert.layer === item.layer &&
      state.pinnedExpert.expert === item.expert;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `expert-row${isPinned ? " pinned" : ""}`;
    const barPct = Math.max(5, Math.round((item.pct / maxPct) * 100));
    btn.innerHTML = `
      <span class="spike-id">L${String(item.layer).padStart(2, "0")}·E${String(item.expert).padStart(3, "0")}</span>
      <div class="expert-bar-bg"><div class="expert-bar-fill" style="width:${barPct}%"></div></div>
      <span class="expert-val">${item.count}× (${Math.round(item.pct)}%)</span>
    `;
    btn.title = `Click to highlight every token routed through Layer ${item.layer} Expert ${item.expert}`;
    btn.addEventListener("click", () => {
      if (isPinned) {
        setPinnedExpert(null);
      } else {
        setPinnedExpert({ layer: item.layer, expert: item.expert }, true);
        moeRenderer.focusExpert(item.layer, item.expert);
      }
    });
    frag.appendChild(btn);
  }
  spikesList.appendChild(frag);
}

function renderTranscript(activeTokenIndex) {
  const genStart = state.promptTokens.length;
  if (state.allTokens.length <= genStart) {
    transcriptBody.innerHTML = '<span class="placeholder-note">Prefilling prompt...</span>';
    return;
  }
  transcriptBody.innerHTML = "";
  const frag = document.createDocumentFragment();
  let inThink = false;

  for (let i = genStart; i < state.allTokens.length; i++) {
    const tok = state.allTokens[i];
    if (tok.includes("<think>")) inThink = true;
    const span = document.createElement("span");
    const isHit = state.pinnedTokenSet.has(i);
    span.className =
      `tx-tok${i === activeTokenIndex ? " active" : ""}` +
      `${inThink ? " tx-think" : ""}` +
      `${isHit ? " tx-expert-hit" : ""}`;
    span.textContent = tok;
    span.addEventListener("click", () => {
      const fIdx = state.frames.findIndex((f) => f.meta.token_index === i);
      if (fIdx >= 0) {
        state.followLive = false;
        btnLive.classList.remove("active");
        showFrameAt(fIdx, false);
      }
    });
    frag.appendChild(span);
    if (tok.includes("</think>")) inThink = false;
  }
  transcriptBody.appendChild(frag);
  if (state.followLive) {
    transcriptBody.scrollTop = transcriptBody.scrollHeight;
  }
}

function showFrameAt(index, autoScroll = true) {
  if (index < 0 || index >= state.frames.length) return;
  state.viewIndex = index;
  const frame = state.frames[index];
  const m = frame.meta;

  scrubber.max = String(Math.max(0, state.frames.length - 1));
  scrubber.value = String(index);
  scrubber.disabled = state.frames.length <= 1;

  statTps.textContent = `${m.tok_per_sec} t/s`;
  statMs.textContent = `${m.step_ms} ms`;
  statStep.textContent = `${index + 1} / ${state.frames.length}`;

  if (state.isMoE && m.moe) {
    statNeurons.textContent = `Top-${m.moe.top_k} / ${m.moe.n_experts}E`;
    if (state.pinnedExpert) {
      state.pinnedTokenSet = computePinnedExpertHits(state.pinnedExpert);
      const count = state.pinnedTokenSet.size;
      const total = Math.max(1, state.frames.length);
      pinnedExpertLabel.textContent =
        `L${String(state.pinnedExpert.layer).padStart(2, "0")}·E${String(state.pinnedExpert.expert).padStart(3, "0")} · ` +
        `${count}/${total} tok (${Math.round((100 * count) / total)}%)`;
      attnRenderer.setHighlightedTokens(state.pinnedTokenSet);
    }

    if (state.source === "experts") {
      const modeStr = state.moeDisplay === "heatmap" ? "SESSION HEATMAP" : `TOP-${m.moe.top_k} LIVE`;
      const regStr = m.moe.regime ? ` · ${m.moe.regime.toUpperCase()}` : "";
      neuronDimsLabel.textContent = `${m.n_layers}L × ${m.moe.n_experts}E · ${modeStr}${regStr}`;
    } else {
      neuronDimsLabel.textContent = `${m.n_layers}L × ${m.n_neurons.toLocaleString()}N · ${state.source.toUpperCase()} (${m.norm_mode})`;
    }

    const cumCounts = computeCumulativeCountsUpTo(index);
    moeRenderer.setFrame(frame, cumCounts, index + 1);
  } else {
    statNeurons.textContent = (m.n_layers * m.n_neurons).toLocaleString();
    neuronDimsLabel.textContent = `${m.n_layers}L × ${m.n_neurons.toLocaleString()}N · ${m.source.toUpperCase()} (${m.norm_mode})`;
  }

  neuronRenderer.updateFrame(frame.neurons, m.n_layers, m.n_neurons);
  updateLayerRail(frame);
  attnRenderer.syncTokens(state.allTokens, state.promptTokens.length);
  attnRenderer.setFrame(frame, autoScroll);
  renderLogits(m.top_logits);
  if (state.isMoE && m.moe) {
    renderMoEInspector(frame);
  } else {
    renderTopSpikes(m.top_neurons, m.norm_mode);
  }
  renderTranscript(m.token_index);
}

function sendJson(obj) {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify(obj));
  }
}

function connectWebSocket() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  state.ws = ws;

  ws.onopen = () => {
    setConnStatus("connected", "Connected");
  };

  ws.onclose = () => {
    setConnStatus("error", "Disconnected");
    state.streaming = false;
    updateTransportButtons();
    setTimeout(connectWebSocket, 1500);
  };

  ws.onmessage = (evt) => {
    if (evt.data instanceof ArrayBuffer) {
      const frame = decodeBinaryFrame(evt.data);
      if (!frame.meta.is_prompt) {
        state.allTokens.push(frame.meta.token_text);
        attnRenderer.appendToken(frame.meta.token_text);
      }
      state.frames.push(frame);
      if (state.frames.length > MAX_HISTORY) {
        state.frames.shift();
      }
      if (state.followLive) {
        showFrameAt(state.frames.length - 1, true);
      } else {
        scrubber.max = String(Math.max(0, state.frames.length - 1));
        statStep.textContent = `${state.viewIndex + 1} / ${state.frames.length}`;
      }
      return;
    }

    const msg = JSON.parse(evt.data);
    if (msg.type === "model_info") {
      populateModelSelectors(msg.model);
    } else if (msg.type === "session_start") {
      state.streaming = true;
      state.paused = false;
      state.followLive = true;
      btnLive.classList.add("active");
      state.promptTokens = msg.prompt_tokens || [];
      state.allTokens = state.promptTokens.slice();
      state.frames = [];
      state.viewIndex = -1;
      neuronRenderer.highlightLayer = -1;
      moeRenderer.clearTrail();
      setPinnedExpert(null);
      attnRenderer.setPromptTokens(state.promptTokens);
      setConnStatus("streaming", "Streaming");
      updateTransportButtons();
    } else if (msg.type === "session_end" || msg.type === "stopped") {
      state.streaming = false;
      state.paused = false;
      setConnStatus("connected", "Ready");
      updateTransportButtons();
    } else if (msg.type === "paused") {
      state.paused = Boolean(msg.paused);
      setConnStatus(state.paused ? "connected" : "streaming", state.paused ? "Paused" : "Streaming");
      updateTransportButtons();
    } else if (msg.type === "error") {
      state.streaming = false;
      setConnStatus("error", "Error");
      transcriptBody.textContent = `Error: ${msg.message}`;
      updateTransportButtons();
    }
  };
}

function updateTransportButtons() {
  btnStop.disabled = !state.streaming;
  btnPause.disabled = !state.streaming;
  btnStep.disabled = !state.streaming;
  btnPause.textContent = state.paused ? "Resume" : "Pause";
}

function triggerGenerate() {
  const prompt = promptInput.value.trim();
  if (!prompt) return;
  sendJson({
    type: "generate",
    prompt,
    max_new_tokens: 128,
    source: state.source,
    norm_mode: state.normMode,
    max_tps: state.maxTps,
  });
}

// Event bindings
promptForm.addEventListener("submit", (e) => {
  e.preventDefault();
  triggerGenerate();
});

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    promptInput.value = btn.dataset.preset;
    triggerGenerate();
  });
});

btnStop.addEventListener("click", () => sendJson({ type: "stop" }));
btnPause.addEventListener("click", () => sendJson({ type: state.paused ? "resume" : "pause" }));
btnStep.addEventListener("click", () => sendJson({ type: "step" }));

speedSelect.addEventListener("change", () => {
  state.maxTps = Number(speedSelect.value);
  sendJson({ type: "config", max_tps: state.maxTps });
});

scrubber.addEventListener("input", () => {
  state.followLive = false;
  btnLive.classList.remove("active");
  neuronRenderer.clearTrail();
  moeRenderer.clearTrail();
  showFrameAt(Number(scrubber.value), false);
});

btnLive.addEventListener("click", () => {
  state.followLive = true;
  btnLive.classList.add("active");
  if (state.frames.length > 0) {
    showFrameAt(state.frames.length - 1, true);
  }
});

// Panel 1 controls
document.querySelectorAll("[data-view-mode]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-view-mode]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.viewMode = btn.dataset.viewMode;
    neuronRenderer.mode = state.viewMode;
    moeRenderer.mode = state.viewMode;
    syncPrimaryCanvasVisibility();
    neuronRenderer.render();
    moeRenderer.render();
  });
});

document.querySelectorAll("[data-source]").forEach((btn) => {
  btn.addEventListener("click", () => {
    setSource(btn.dataset.source, true);
  });
});

document.querySelectorAll("[data-moe-display]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-moe-display]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.moeDisplay = btn.dataset.moeDisplay;
    moeRenderer.displayMode = state.moeDisplay;
    updateLegend();
    neuronHud.textContent = defaultHudText();
    if (state.viewIndex >= 0 && state.frames[state.viewIndex]) {
      showFrameAt(state.viewIndex, false);
    } else {
      moeRenderer.render();
    }
  });
});

moePathwaysToggle.addEventListener("change", () => {
  moeRenderer.showPathways = moePathwaysToggle.checked;
  moeRenderer.render();
});

document.querySelectorAll("[data-moe-tab]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-moe-tab]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.moeTab = btn.dataset.moeTab;
    if (state.viewIndex >= 0 && state.frames[state.viewIndex]) {
      renderMoEInspector(state.frames[state.viewIndex]);
    }
  });
});

btnClearExpert.addEventListener("click", () => {
  setPinnedExpert(null);
});

document.querySelectorAll("[data-norm]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-norm]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.normMode = btn.dataset.norm;
    sendJson({ type: "config", norm_mode: state.normMode });
  });
});

$("colormap-select").addEventListener("change", (e) => {
  neuronRenderer.colormap = e.target.value;
  moeRenderer.colormap = e.target.value;
  updateLegend();
  neuronRenderer.render();
  moeRenderer.render();
});

$("gain-slider").addEventListener("input", (e) => {
  const v = Number(e.target.value);
  neuronRenderer.gain = v;
  moeRenderer.gain = v;
  neuronRenderer.render();
  moeRenderer.render();
});

$("threshold-slider").addEventListener("input", (e) => {
  neuronRenderer.threshold = Number(e.target.value);
  neuronRenderer.render();
});

$("trail-slider").addEventListener("input", (e) => {
  const v = Number(e.target.value);
  neuronRenderer.trail = v;
  moeRenderer.trail = v;
  neuronRenderer.render();
  moeRenderer.render();
});

$("btn-reset-view").addEventListener("click", () => {
  setPinnedExpert(null);
  setSelectedLayer(-1);
  neuronRenderer.resetView();
  moeRenderer.resetView();
});

// Attention panel controls
attnLayerSelect.addEventListener("change", () => {
  setSelectedLayer(Number(attnLayerSelect.value));
});

attnHeadSelect.addEventListener("change", () => {
  const v = attnHeadSelect.value;
  setHeadMode(v === "mean" || v === "max" ? v : Number(v));
});

hideSinkToggle.addEventListener("change", () => {
  attnRenderer.hideSink = hideSinkToggle.checked;
  attnRenderer.refresh();
});

attnMinSlider.addEventListener("input", () => {
  attnRenderer.minWeight = Number(attnMinSlider.value);
  attnRenderer.refresh();
});

// Keyboard shortcuts
window.addEventListener("keydown", (e) => {
  if (document.activeElement === promptInput) return;
  if (e.code === "Space" && state.streaming) {
    e.preventDefault();
    sendJson({ type: state.paused ? "resume" : "pause" });
  } else if (e.key === "ArrowLeft" && state.viewIndex > 0) {
    e.preventDefault();
    state.followLive = false;
    btnLive.classList.remove("active");
    showFrameAt(state.viewIndex - 1, false);
  } else if (e.key === "ArrowRight" && state.viewIndex < state.frames.length - 1) {
    e.preventDefault();
    showFrameAt(state.viewIndex + 1, false);
  } else if (e.key === "ArrowUp" && state.modelInfo) {
    e.preventDefault();
    const next = state.selectedLayer <= 0 ? state.modelInfo.n_layers - 1 : state.selectedLayer - 1;
    setSelectedLayer(next);
  } else if (e.key === "ArrowDown" && state.modelInfo) {
    e.preventDefault();
    const next =
      state.selectedLayer < 0 || state.selectedLayer >= state.modelInfo.n_layers - 1
        ? 0
        : state.selectedLayer + 1;
    setSelectedLayer(next);
  } else if (e.key === "r" || e.key === "R") {
    setPinnedExpert(null);
    setSelectedLayer(-1);
    neuronRenderer.resetView();
    moeRenderer.resetView();
  } else if (e.key === "3") {
    const nextMode = state.viewMode === "2d" ? "3d" : "2d";
    state.viewMode = nextMode;
    document.querySelectorAll("[data-view-mode]").forEach((b) => {
      b.classList.toggle("active", b.dataset.viewMode === nextMode);
    });
    neuronRenderer.mode = nextMode;
    moeRenderer.mode = nextMode;
    syncPrimaryCanvasVisibility();
    neuronRenderer.render();
    moeRenderer.render();
  }
});

window.addEventListener("resize", () => {
  neuronRenderer.resize();
  moeRenderer.resize();
  attnRenderer.resize();
});

connectWebSocket();
