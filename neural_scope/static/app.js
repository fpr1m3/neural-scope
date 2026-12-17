/**
 * Neural Scope Main Application Controller.
 * Connects binary WebSocket telemetry to the WebGL2 Neuron Observatory,
 * MoE Routing Matrix & 3D Expert Stack, HiDPI Attention Arcs,
 * History Ring-Buffer Scrubber, and Live Telemetry Inspector.
 */

import { AttentionArcRenderer } from "/static/attention_arcs.js";
import { LogitLensRenderer, drawLensSparkline, formatLensToken } from "/static/logit_lens.js";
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
  hasLogitLens: true,
  streaming: false,
  paused: false,
  followLive: true,
  viewMode: "2d",         // "2d" | "3d"
  source: "mlp",          // "experts" | "mlp" | "residual" | "logit_lens"
  prevNonLensSource: "mlp",
  normMode: "delta",      // "delta" | "raw"
  moeDisplay: "current",  // "current" | "heatmap"
  moeTab: "hot",          // "hot" | "layer" | "neurons"
  lensDisplay: "cascade", // "cascade" | "grid"
  lensMetric: "prob",     // "prob" | "entropy" | "kl"
  logitsFollowLayer: true,
  maxTps: 12,
  selectedLayer: -1,
  pinnedExpert: null,     // { layer, expert } | null
  pinnedTokenSet: new Set(),
  headMode: "mean",
  token0IsSpecial: true,
  token0IsBos: false,
  hideSinkUserOverride: false,
  promptTokens: [],
  allTokens: [],
  frames: [],             // Ring buffer of decoded ActivationFrame objects
  viewIndex: -1,
  lastRenderedFrame: null,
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
const layerRailTrack = $("layer-rail-track");
const neuronCanvas = $("neuron-canvas");
const moeCanvas = $("moe-canvas");
const lensCanvas = $("lens-canvas");
const viewModeGroup = $("view-mode-group");
const btnSourceExperts = $("btn-source-experts");
const btnSourceMlp = $("btn-source-mlp");
const btnSourceLens = $("btn-source-lens");
const moeDisplayGroup = $("moe-display-group");
const lensDisplayGroup = $("lens-display-group");
const lensMetricSelect = $("lens-metric-select");
const normGroup = $("norm-group");
const colormapSelect = $("colormap-select");
const gainSliderWrap = $("gain-slider-wrap");
const gateSliderWrap = $("gate-slider-wrap");
const trailSliderWrap = $("trail-slider-wrap");
const attnScopeLabel = $("attn-scope-label");
const attnLayerSelect = $("attn-layer-select");
const attnHeadSelect = $("attn-head-select");
const headStripWrap = $("head-strip-wrap");
const hideSinkWrap = $("hide-sink-wrap");
const hideSinkLabel = $("hide-sink-label");
const hideSinkToggle = $("hide-sink-toggle");
const attnMinSlider = $("attn-min-slider");
const transcriptBody = $("transcript-body");
const transcriptHint = $("transcript-hint");
const logitsPanelTitle = $("logits-panel-title");
const logitsLensPill = $("logits-lens-pill");
const logitsHint = $("logits-hint");
const logitsList = $("logits-list");
const lensSparklineWrap = $("lens-sparkline-wrap");
const lensSparklineMeta = $("lens-sparkline-meta");
const lensSparkline = $("lens-sparkline");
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

function isMoELayer(moe, layer) {
  if (!moe || !Array.isArray(moe.moe_layers) || moe.moe_layers.length === 0) {
    return true;
  }
  return moe.moe_layers.includes(layer);
}

function getFrameNeuronSource(meta) {
  const raw = (meta && (meta.neuron_source || meta.source)) || "residual";
  return raw === "mlp" ? "mlp" : "residual";
}

function isScaledMoEWeights(moe, rowWeights, w = 0) {
  const scale =
    moe && typeof moe.routed_scaling_factor === "number" ? moe.routed_scaling_factor : 1.0;
  if (Math.abs(scale - 1.0) > 1e-3) return true;
  if (w > 1.0) return true;
  if (Array.isArray(rowWeights) && rowWeights.length > 0) {
    let sum = 0;
    for (let i = 0; i < rowWeights.length; i++) {
      const v = rowWeights[i] || 0;
      if (v > 1.0) return true;
      sum += v;
    }
    if (sum > 1.05) return true;
  }
  return false;
}

function formatMoEWeight(w, moe, rowWeights) {
  const val = Number(w) || 0;
  if (isScaledMoEWeights(moe, rowWeights, val)) {
    return val.toFixed(3);
  }
  return `${(val * 100).toFixed(1)}%`;
}

function defaultHudText() {
  if (state.source === "logit_lens") {
    return state.lensDisplay === "grid"
      ? "Token × Layer Logit Lens · Scroll to zoom · Drag to pan · Click any cell to scrub & solo layer"
      : "Layer Cascade (norm + lm_head) · Scroll to zoom layers · Click any layer to solo & sync Attention";
  }
  if (state.isMoE && state.source === "experts") {
    if (state.viewMode === "3d") {
      return "Drag to orbit 3D MoE expert stack · Scroll to zoom · Click layer rail to solo · Double-click to reset";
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
    if (info.isDense) {
      neuronHud.textContent = `L${String(info.layer).padStart(2, "0")} · Dense MLP layer (no MoE routing)`;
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

const lensRenderer = new LogitLensRenderer(lensCanvas, {
  onHover: (info) => {
    if (!info) {
      neuronHud.textContent = defaultHudText();
      return;
    }
    const lTag = `L${String(info.layer).padStart(2, "0")}`;
    const top1 = formatLensToken(info.top1Text);
    const tgt = formatLensToken(info.targetText);
    const inPart = info.tokenText !== undefined ? `In "${formatLensToken(info.tokenText)}" · ` : "";
    const stepPart = info.mode === "grid" ? `Step #${info.step ?? info.frameIdx} · ` : "";
    const sampledDiff =
      info.sampledId !== null &&
      info.sampledId !== undefined &&
      info.targetId !== undefined &&
      info.sampledId !== info.targetId;
    const tgtLabel = sampledDiff ? `Argmax "${tgt}"` : `Target "${tgt}"`;
    const sampledPart = sampledDiff
      ? ` · Sampled "${formatLensToken(info.sampledText)}"`
      : "";
    neuronHud.textContent =
      `${stepPart}${inPart}${lTag} · Top-1 "${top1}" (${(info.top1Prob * 100).toFixed(1)}%) · ` +
      `${tgtLabel} #${info.targetRank} (${(info.targetProb * 100).toFixed(1)}%)${sampledPart} · ` +
      `H=${info.entropy.toFixed(2)} · KL=${info.kl.toFixed(2)}`;
  },
  onLayerClick: (layer) => {
    setSelectedLayer(state.selectedLayer === layer ? -1 : layer);
  },
  onCellClick: (layer, frameIdx) => {
    state.followLive = false;
    btnLive.classList.remove("active");
    setSelectedLayer(layer);
    showFrameAt(frameIdx, false);
  },
  onViewportChange: () => {
    syncLayerRailViewport();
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

function syncHideSinkUI() {
  if (state.token0IsSpecial) {
    hideSinkLabel.textContent = state.token0IsBos ? "Hide BOS Sink" : "Hide Start Sink";
    hideSinkWrap.title = `Hide Token 0 (${state.token0IsBos ? "BOS" : "start special token"}) attention sink without renormalizing remaining weights`;
  } else {
    hideSinkLabel.textContent = "Hide Token 0";
    hideSinkWrap.title =
      "Token 0 is a content word (no BOS/special prefix) — check to hide Token 0 attention anyway";
  }
  if (headStripWrap) {
    headStripWrap.title = attnRenderer.hideSink
      ? "Per-head peak non-sink sharpness (excluding Token 0) — click any bar to solo that head"
      : "Per-head peak attention weight (including Token 0) — click any bar to solo that head";
  }
}

attnRenderer.hideSink = hideSinkToggle.checked;
syncHideSinkUI();

function setConnStatus(status, label) {
  connPill.className = `conn-pill ${status}`;
  connLabel.textContent = label;
}

function updateLegend() {
  const cmap = colormapSelect.value;
  if (state.source === "logit_lens") {
    if (state.lensDisplay === "grid" && state.lensMetric === "entropy") {
      legendBar.style.background = "linear-gradient(90deg, #24e0c4, #6276e8, #2a1654)";
      legendLo.textContent = "Sharp";
      legendHi.textContent = "Diffuse";
    } else if (state.lensDisplay === "grid" && state.lensMetric === "kl") {
      legendBar.style.background = "linear-gradient(90deg, #22daa4, #3eb2ee, #f88040)";
      legendLo.textContent = "0 KL";
      legendHi.textContent = "High";
    } else {
      legendBar.style.background = "linear-gradient(90deg, #1c4a80, #22d298, #ffd45c)";
      legendLo.textContent = "Guess";
      legendHi.textContent = "Lock";
    }
  } else if (state.isMoE && state.source === "experts") {
    legendBar.style.background = MOE_COLORMAP_GRADIENTS[cmap] || MOE_COLORMAP_GRADIENTS.cyber;
    legendLo.textContent = state.moeDisplay === "heatmap" ? "0" : "0.0";
    legendHi.textContent = state.moeDisplay === "heatmap" ? "Hot" : "Top-1";
  } else {
    legendBar.style.background = COLORMAP_GRADIENTS[cmap] || COLORMAP_GRADIENTS.cyber;
    legendLo.textContent = "−";
    legendHi.textContent = "+";
  }
}

function syncLayerRailViewport() {
  const curFrame = state.viewIndex >= 0 ? state.frames[state.viewIndex] : null;
  const hasLens = Boolean(curFrame && curFrame.meta && curFrame.meta.logit_lens);
  if (state.source === "logit_lens" && state.lensDisplay === "cascade" && hasLens) {
    const zoomY = lensRenderer.zoomY || 1.0;
    const panY = lensRenderer.panY || 0.0;
    layerRailTrack.style.height = `${zoomY * 100}%`;
    layerRailTrack.style.transform = `translateY(${-panY * 100}%)`;
    layerRail.classList.toggle("rail-zoomed", zoomY >= 1.35);
  } else {
    layerRailTrack.style.height = "100%";
    layerRailTrack.style.transform = "translateY(0)";
    layerRail.classList.remove("rail-zoomed");
  }
}

function syncSourceAndNormButtons(frame) {
  const inNeuronView =
    state.source !== "logit_lens" && !(state.isMoE && state.source === "experts");
  const hasFrame = Boolean(frame && frame.meta);
  const capturedSrc = hasFrame ? getFrameNeuronSource(frame.meta) : null;
  const capturedNorm = hasFrame ? frame.meta.norm_mode || "delta" : null;

  document.querySelectorAll("[data-source]").forEach((b) => {
    const src = b.dataset.source;
    if (inNeuronView && hasFrame) {
      b.classList.toggle("active", src === capturedSrc);
      b.classList.toggle("pending", state.source !== capturedSrc && src === state.source);
    } else {
      b.classList.toggle("active", src === state.source);
      b.classList.remove("pending");
    }
  });

  document.querySelectorAll("[data-norm]").forEach((b) => {
    const nm = b.dataset.norm;
    if (hasFrame && inNeuronView) {
      b.classList.toggle("active", nm === capturedNorm);
      b.classList.toggle("pending", state.normMode !== capturedNorm && nm === state.normMode);
    } else {
      b.classList.toggle("active", nm === state.normMode);
      b.classList.remove("pending");
    }
  });
}

function syncPrimaryCanvasVisibility() {
  const showingLens = state.source === "logit_lens";
  const showingExperts = !showingLens && state.isMoE && state.source === "experts";
  const showingNeurons = !showingLens && !showingExperts;

  lensCanvas.classList.toggle("hidden", !showingLens);
  moeCanvas.classList.toggle("hidden", !showingExperts);
  neuronCanvas.classList.toggle("hidden", !showingNeurons);

  viewModeGroup.classList.toggle("hidden", showingLens);
  moeDisplayGroup.classList.toggle("hidden", !showingExperts);
  lensDisplayGroup.classList.toggle("hidden", !showingLens);
  lensMetricSelect.classList.toggle("hidden", !(showingLens && state.lensDisplay === "grid"));
  normGroup.classList.toggle("hidden", !showingNeurons);
  colormapSelect.classList.toggle("hidden", showingLens);
  gainSliderWrap.classList.toggle("hidden", showingLens);
  gateSliderWrap.classList.toggle("hidden", !showingNeurons);
  trailSliderWrap.classList.toggle("hidden", showingLens);

  layerRail.classList.toggle("moe-aligned", showingExperts && state.viewMode === "2d");
  layerRail.classList.toggle("lens-aligned", showingLens);
  syncLayerRailViewport();

  if (showingLens) {
    primaryPanelTitle.textContent =
      state.lensDisplay === "grid" ? "LOGIT LENS · TOKEN × LAYER MATRIX" : "LIVE LOGIT LENS · LAYER CASCADE";
  } else if (showingExperts) {
    primaryPanelTitle.textContent =
      state.viewMode === "3d" ? "3D MOE EXPERT STACK" : "MOE EXPERT ROUTING MATRIX";
  } else {
    primaryPanelTitle.textContent = "NEURON ACTIVATION MATRIX";
  }

  updateLegend();
  neuronHud.textContent = defaultHudText();
  if (showingLens) {
    lensRenderer.resize();
  } else if (showingExperts) {
    moeRenderer.resize();
  } else {
    neuronRenderer.resize();
  }
}

function setSource(src, notifyServer = true) {
  if (src !== "logit_lens") {
    state.prevNonLensSource = src;
  }
  state.source = src;
  const curFrame =
    state.viewIndex >= 0 && state.viewIndex < state.frames.length
      ? state.frames[state.viewIndex]
      : null;
  syncSourceAndNormButtons(curFrame);
  syncPrimaryCanvasVisibility();
  if (notifyServer) {
    sendJson({ type: "config", source: src });
  }
  if (curFrame) {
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
  state.hasLogitLens = info.has_logit_lens !== false;
  btnSourceLens.classList.toggle("hidden", !state.hasLogitLens);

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
    moeRenderer.moeLayers = info.moe_layers || [];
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

  // Build per-layer rail inside zoomable track (aligned 1:1 with matrix rows even at 48 layers)
  layerRailTrack.innerHTML = "";
  const isDenseRail = info.n_layers >= 40;
  layerRail.classList.toggle("dense-layers", isDenseRail);
  const frag = document.createDocumentFragment();
  for (let l = 0; l < info.n_layers; l++) {
    const btn = document.createElement("button");
    btn.type = "button";
    const hideNum = isDenseRail && l % 2 !== 0 && l !== info.n_layers - 1;
    btn.className = hideNum ? "layer-row-bar dense-hide-num" : "layer-row-bar";
    btn.dataset.layer = String(l);
    const fillCls = state.isMoE ? "layer-energy-fill moe-fill" : "layer-energy-fill";
    const labelTxt = String(l).padStart(2, "0");
    btn.innerHTML = `<span>${labelTxt}</span><span class="${fillCls}" style="width:12%"></span>`;
    btn.addEventListener("click", () => {
      setSelectedLayer(state.selectedLayer === l ? -1 : l);
    });
    frag.appendChild(btn);
  }
  layerRailTrack.appendChild(frag);
  syncLayerRailViewport();
}

function setSelectedLayer(layer) {
  state.selectedLayer = layer;
  neuronRenderer.selectedLayer = layer;
  moeRenderer.selectedLayer = layer;
  lensRenderer.selectedLayer = layer;
  attnRenderer.selectedLayer = layer;
  attnLayerSelect.value = String(layer);

  for (const el of layerRailTrack.children) {
    el.classList.toggle("selected", Number(el.dataset.layer) === layer);
  }
  neuronRenderer.render();
  moeRenderer.render();
  lensRenderer.render();
  attnRenderer.refresh();
  updateAttnScopeLabel();

  if (state.viewIndex >= 0 && state.frames[state.viewIndex]) {
    const curFrame = state.frames[state.viewIndex];
    renderLogits(curFrame);
    if (state.isMoE) {
      renderMoEInspector(curFrame);
    }
  }
}

function computePinnedExpertHits(pinned) {
  const hits = new Set();
  if (!pinned) return hits;
  const { layer, expert } = pinned;
  for (const f of state.frames) {
    const moe = f.meta && f.meta.moe;
    if (!moe || !isMoELayer(moe, layer)) continue;
    const row = moe.topk_indices && moe.topk_indices[layer];
    if (!row || !row.length) continue;
    if (row.includes(expert)) {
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
  attnRenderer.refresh();
  updateAttnScopeLabel();
}

function updateAttnScopeLabel() {
  const lStr = state.selectedLayer >= 0 ? `Layer L${String(state.selectedLayer).padStart(2, "0")}` : "All Layers";
  const hStr =
    typeof state.headMode === "number"
      ? `Head H${String(state.headMode).padStart(2, "0")}`
      : state.headMode === "max"
        ? "Max Heads"
        : "Mean Heads";
  let sinkStr = "";
  if (attnRenderer.isSinkMasked) {
    const sinkName = state.token0IsBos
      ? "BOS sink"
      : state.token0IsSpecial
        ? "Start sink"
        : "Token 0";
    sinkStr = ` · ${sinkName} hidden (${(attnRenderer.hiddenSinkWeight * 100).toFixed(1)}%)`;
  }
  attnScopeLabel.textContent = `${lStr} · ${hStr}${sinkStr}`;
}

function updateLayerRail(frame) {
  const m = frame.meta;
  const bars = layerRailTrack.children;

  if (state.source === "logit_lens" && m.logit_lens) {
    const lens = m.logit_lens;
    const tProbs = lens.target_probs || [];
    const tRanks = lens.target_ranks || [];
    const topToks = lens.topk_tokens || [];
    const topProbs = lens.topk_probs || [];
    const ents = lens.entropy || [];
    const cLayer = lens.crystallize_layer ?? -1;
    for (let i = 0; i < Math.min(bars.length, tProbs.length); i++) {
      bars[i].classList.remove("dense-layer");
      const fill = bars[i].querySelector(".layer-energy-fill");
      const pTgt = tProbs[i] ?? 0;
      if (fill) {
        fill.classList.remove("moe-fill");
        fill.classList.add("lens-fill");
        const pct = Math.max(6, Math.round(Math.pow(pTgt, 0.65) * 100));
        fill.style.width = `${pct}%`;
      }
      bars[i].classList.toggle("crystallize-mark", i === cLayer);
      const top1 = topToks[i] && topToks[i].length ? formatLensToken(topToks[i][0]) : "—";
      const top1P = topProbs[i] && topProbs[i].length ? `${(topProbs[i][0] * 100).toFixed(1)}%` : "";
      bars[i].title =
        `Layer L${i}: Top-1="${top1}" (${top1P}), Target rank #${tRanks[i] ?? "?"} (${(pTgt * 100).toFixed(1)}%), H=${(ents[i] ?? 0).toFixed(2)}`;
    }
    return;
  }

  for (let i = 0; i < bars.length; i++) {
    bars[i].classList.remove("crystallize-mark");
  }

  if (state.isMoE && state.source === "experts" && m.moe) {
    const moe = m.moe;
    const moeSet =
      Array.isArray(moe.moe_layers) && moe.moe_layers.length ? new Set(moe.moe_layers) : null;
    const ent = moe.layer_entropy || [];
    const turn = moe.layer_turnover || [];
    const topkIdx = moe.topk_indices || [];
    const topkW = moe.topk_weights || [];
    for (let i = 0; i < Math.min(bars.length, m.n_layers); i++) {
      const fill = bars[i].querySelector(".layer-energy-fill");
      const isMoE = !moeSet || moeSet.has(i);
      if (!isMoE) {
        bars[i].classList.add("dense-layer");
        if (fill) {
          fill.classList.remove("lens-fill", "moe-fill");
          fill.style.width = "0%";
        }
        bars[i].title = `Layer L${i}: Dense MLP (no MoE routing)`;
        continue;
      }
      bars[i].classList.remove("dense-layer");
      const hVal = ent[i] ?? 0;
      const tVal = turn[i] ?? 0;
      if (fill) {
        fill.classList.remove("lens-fill");
        fill.classList.add("moe-fill");
        const pct = Math.max(8, Math.round((1.0 - hVal * 0.85) * 100));
        fill.style.width = `${pct}%`;
      }
      const idRow = topkIdx[i] || [];
      const wRow = topkW[i] || [];
      const topE = idRow.length ? `E${idRow[0]}` : "—";
      const topW = wRow.length ? formatMoEWeight(wRow[0], moe, wRow) : "";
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
    bars[i].classList.remove("dense-layer");
    const fill = bars[i].querySelector(".layer-energy-fill");
    if (fill) {
      fill.classList.remove("moe-fill");
      fill.classList.remove("lens-fill");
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
    const moeSet =
      Array.isArray(moe.moe_layers) && moe.moe_layers.length ? new Set(moe.moe_layers) : null;
    for (let l = 0; l < Math.min(L, moe.topk_indices.length); l++) {
      if (moeSet && !moeSet.has(l)) continue;
      const row = moe.topk_indices[l];
      if (!row || !row.length) continue;
      const base = l * E;
      for (let k = 0; k < row.length; k++) {
        const e = row[k];
        if (e >= 0 && e < E) counts[base + e] += 1;
      }
    }
  }
  return counts;
}

function renderLogits(frame) {
  const m = frame && frame.meta ? frame.meta : null;
  if (!m) return;
  const lens = m.logit_lens || null;
  const sampled = m.sampled_token || null;
  const selL = state.selectedLayer;
  const hasLayerLens =
    Boolean(lens && lens.topk_tokens && selL >= 0 && selL < lens.topk_tokens.length);
  const showLayerLens = hasLayerLens && state.logitsFollowLayer;

  let items = m.top_logits || [];
  const argmaxId =
    lens && lens.target_id !== undefined
      ? lens.target_id
      : m.top_logits && m.top_logits.length
        ? m.top_logits[0].id
        : null;
  const sampledDiffers =
    sampled !== null && argmaxId !== null && sampled.id !== argmaxId;

  if (showLayerLens) {
    const toks = lens.topk_tokens[selL] || [];
    const probs = lens.topk_probs[selL] || [];
    const ids = lens.topk_ids[selL] || [];
    items = toks.map((t, idx) => ({ id: ids[idx], text: t, prob: probs[idx] }));
    logitsPanelTitle.textContent = `LAYER L${String(selL).padStart(2, "0")} LOGIT LENS`;
    logitsLensPill.textContent = `L${String(selL).padStart(2, "0")} · Show Final`;
    logitsLensPill.classList.remove("hidden");
    logitsLensPill.classList.add("layer-active");
    logitsHint.textContent = `Rank #${lens.target_ranks[selL]}`;
  } else {
    logitsPanelTitle.textContent = "NEXT-TOKEN PROBS";
    logitsLensPill.classList.remove("layer-active");
    if (lens) {
      const cL = lens.crystallize_layer ?? (lens.target_probs ? lens.target_probs.length - 1 : 0);
      logitsLensPill.textContent = hasLayerLens
        ? `Final · Show L${String(selL).padStart(2, "0")}`
        : `★ Lock L${String(cL).padStart(2, "0")}`;
      logitsLensPill.classList.remove("hidden");
      logitsHint.textContent = sampledDiffers ? `Sampled #${sampled.rank}` : "Top 5";
    } else {
      logitsLensPill.classList.add("hidden");
      logitsHint.textContent = sampledDiffers ? `Sampled #${sampled.rank}` : "Top 5";
    }
  }

  const formatProbPct = (p) => {
    const val = (p || 0) * 100;
    if (val > 0 && val < 1) return `${val.toFixed(1)}%`;
    return `${Math.round(val)}%`;
  };

  const buildLogitRow = (item, isArgmax, isSampled, extraClass = "", rankTag = null) => {
    const row = document.createElement("div");
    row.className =
      `logit-row${isArgmax ? " target-match" : ""}` +
      `${isSampled ? " sampled-match" : ""}` +
      `${extraClass ? ` ${extraClass}` : ""}`;
    const tokLabel = formatLensToken(item.text ?? "");
    const prob = item.prob || 0;
    const pct = Math.min(100, Math.round(prob * 100));

    let tagHtml = "";
    if (rankTag) {
      tagHtml = `<span class="logit-tag tag-sampled">${rankTag}</span>`;
    } else if (isSampled && isArgmax) {
      tagHtml = '<span class="logit-tag tag-both">SMP</span>';
    } else if (isSampled) {
      tagHtml = '<span class="logit-tag tag-sampled">SMP</span>';
    } else if (isArgmax && sampled) {
      tagHtml = '<span class="logit-tag tag-argmax">MAX</span>';
    }

    row.innerHTML = `
      <span class="logit-tok"><span class="logit-tok-text"></span>${tagHtml}</span>
      <div class="logit-bar-bg"><div class="logit-bar-fill" style="width:${Math.max(2, pct)}%"></div></div>
      <span class="logit-prob">${formatProbPct(prob)}</span>
    `;
    row.querySelector(".logit-tok-text").textContent = tokLabel || "∅";
    if (isSampled && sampled) {
      const pRaw = ((sampled.prob || 0) * 100).toFixed(1);
      const pSmp = ((sampled.sample_prob || 0) * 100).toFixed(1);
      row.title = `Sampled token (raw rank #${sampled.rank}, raw ${pRaw}%, post-sampling ${pSmp}%)`;
    } else if (isArgmax) {
      row.title = `Final argmax token (${(prob * 100).toFixed(1)}%)`;
    }
    return row;
  };

  if (items && items.length) {
    logitsList.innerHTML = "";
    const frag = document.createDocumentFragment();
    let sampledShown = false;
    for (let idx = 0; idx < items.length; idx++) {
      const item = items[idx];
      const isArgmax = argmaxId !== null ? item.id === argmaxId : idx === 0;
      const isSampled = sampled !== null && item.id === sampled.id;
      if (isSampled) sampledShown = true;
      frag.appendChild(buildLogitRow(item, isArgmax, isSampled));
    }
    if (!showLayerLens && sampled && !sampledShown) {
      frag.appendChild(
        buildLogitRow(
          { id: sampled.id, text: sampled.text, prob: sampled.prob },
          false,
          true,
          "sampled-outside",
          `#${sampled.rank}`
        )
      );
    }
    logitsList.appendChild(frag);
  }

  if (lens && lens.target_probs && lens.target_probs.length) {
    lensSparklineWrap.classList.remove("hidden");
    const cL = lens.crystallize_layer ?? lens.target_probs.length - 1;
    const tgtLabel = formatLensToken(lens.target_text);
    if (hasLayerLens) {
      const pL = Math.round((lens.target_probs[selL] || 0) * 100);
      lensSparklineMeta.textContent = `L${selL} #${lens.target_ranks[selL]} (${pL}%) · ★ L${cL}`;
    } else {
      const pFinal = Math.round((lens.target_probs[lens.target_probs.length - 1] || 0) * 100);
      lensSparklineMeta.textContent = `"${tgtLabel}" · ★ L${cL} (${pFinal}%)`;
    }
    drawLensSparkline(lensSparkline, lens, selL);
  } else {
    lensSparklineWrap.classList.add("hidden");
  }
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
      if (state.source === "experts" || state.source === "logit_lens") {
        const curFrame =
          state.viewIndex >= 0 && state.viewIndex < state.frames.length
            ? state.frames[state.viewIndex]
            : null;
        const frameSrc = curFrame ? getFrameNeuronSource(curFrame.meta) : "residual";
        setSource(frameSrc, true);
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
  const selIsDense = selLayer >= 0 && !isMoELayer(moe, selLayer);

  if (selIsDense) {
    moeEntropyVal.textContent = `Dense (L${selLayer})`;
    moeEntropyBar.style.width = "0%";
    moeTurnoverVal.textContent = "—";
    moeTurnoverBar.style.width = "0%";
    statMoe.textContent = `L${selLayer} · Dense MLP`;
  } else {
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
  }

  if (state.moeTab === "neurons") {
    renderTopSpikes(m.top_neurons, m.norm_mode);
    return;
  }

  spikesList.innerHTML = "";
  const frag = document.createDocumentFragment();

  if (state.moeTab === "layer") {
    const defaultMoELayer =
      Array.isArray(moe.moe_layers) && moe.moe_layers.length ? moe.moe_layers[0] : 0;
    const targetL = selLayer >= 0 ? selLayer : defaultMoELayer;
    if (!isMoELayer(moe, targetL)) {
      const note = document.createElement("div");
      note.className = "placeholder-note";
      note.style.padding = "8px 4px";
      note.textContent = `Layer L${targetL} is a dense MLP layer (no MoE routing).`;
      spikesList.appendChild(note);
      return;
    }

    const ids = (moe.topk_indices && moe.topk_indices[targetL]) || [];
    const ws = (moe.topk_weights && moe.topk_weights[targetL]) || [];
    if (!ids.length) {
      const note = document.createElement("div");
      note.className = "placeholder-note";
      note.style.padding = "8px 4px";
      note.textContent = `No routed experts recorded for Layer L${targetL}.`;
      spikesList.appendChild(note);
      return;
    }

    let maxW = 1e-4;
    for (let k = 0; k < ws.length; k++) {
      if ((ws[k] || 0) > maxW) maxW = ws[k];
    }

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
      const barPct = Math.max(4, Math.min(100, Math.round((w / maxW) * 100)));
      const formattedW = formatMoEWeight(w, moe, ws);
      btn.innerHTML = `
        <span class="spike-id">L${String(targetL).padStart(2, "0")}·E${String(e).padStart(3, "0")}</span>
        <div class="expert-bar-bg"><div class="expert-bar-fill" style="width:${barPct}%"></div></div>
        <span class="expert-val">${formattedW}</span>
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
    const barPct = Math.max(5, Math.min(100, Math.round((item.pct / maxPct) * 100)));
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

function showFrameAt(index, autoScroll = true, opts = {}) {
  if (index < 0 || index >= state.frames.length) return;
  state.viewIndex = index;
  const frame = state.frames[index];
  const m = frame.meta;
  const prevFrame = state.lastRenderedFrame;
  const isSameFrame = frame === prevFrame;
  const isSequential =
    prevFrame !== null &&
    prevFrame.meta &&
    typeof m.step === "number" &&
    typeof prevFrame.meta.step === "number" &&
    m.step === prevFrame.meta.step + 1;

  const capturedSrc = getFrameNeuronSource(m);
  const capturedNorm = m.norm_mode || "delta";
  const neuronConfigChanged =
    prevFrame !== null &&
    prevFrame.meta &&
    (getFrameNeuronSource(prevFrame.meta) !== capturedSrc ||
      (prevFrame.meta.norm_mode || "delta") !== capturedNorm ||
      prevFrame.meta.n_layers !== m.n_layers ||
      prevFrame.meta.n_neurons !== m.n_neurons);

  const clearMoeTrail = Boolean(opts.clearTrail) || !isSequential;
  const clearNeuronTrail = Boolean(opts.clearTrail) || !isSequential || neuronConfigChanged;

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

    if (isSameFrame) {
      moeRenderer.render();
    } else {
      const cumCounts = computeCumulativeCountsUpTo(index);
      moeRenderer.setFrame(frame, cumCounts, index + 1, { clearTrail: clearMoeTrail });
    }
  } else {
    statNeurons.textContent = (m.n_layers * m.n_neurons).toLocaleString();
  }

  // Format primary header dimensions label honestly from the displayed frame's actual metadata
  if (state.source === "logit_lens") {
    if (m.logit_lens) {
      const tgt = formatLensToken(m.logit_lens.target_text);
      const cL = String(m.logit_lens.crystallize_layer ?? m.n_layers - 1).padStart(2, "0");
      const modeTag = state.lensDisplay === "grid" ? `${state.frames.length} TOK` : "CASCADE";
      neuronDimsLabel.textContent = `${m.n_layers}L · ${modeTag} · Target "${tgt}" · ★ Lock L${cL}`;
    } else {
      neuronDimsLabel.textContent = `${m.n_layers}L · LOGIT LENS UNAVAILABLE FOR THIS FRAME`;
    }
  } else if (state.isMoE && state.source === "experts" && m.moe) {
    const modeStr = state.moeDisplay === "heatmap" ? "SESSION HEATMAP" : `TOP-${m.moe.top_k} LIVE`;
    const regStr = m.moe.regime ? ` · ${m.moe.regime.toUpperCase()}` : "";
    neuronDimsLabel.textContent = `${m.n_layers}L × ${m.moe.n_experts}E · ${modeStr}${regStr}`;
  } else {
    const nextDiffers = state.source !== capturedSrc || state.normMode !== capturedNorm;
    const pendingCue = nextDiffers
      ? ` · next: ${state.source.toUpperCase()} (${state.normMode})`
      : "";
    neuronDimsLabel.textContent =
      `${m.n_layers}L × ${m.n_neurons.toLocaleString()}N · ${capturedSrc.toUpperCase()} (${capturedNorm})${pendingCue}`;
  }

  syncSourceAndNormButtons(frame);

  if (!isSameFrame) {
    neuronRenderer.updateFrame(frame.neurons, m.n_layers, m.n_neurons, {
      clearTrail: clearNeuronTrail,
    });
  }
  state.lastRenderedFrame = frame;

  lensRenderer.setState(state.frames, index);
  syncLayerRailViewport();
  updateLayerRail(frame);
  attnRenderer.syncTokens(state.allTokens, state.promptTokens.length);
  attnRenderer.setFrame(frame, autoScroll);
  updateAttnScopeLabel();
  renderLogits(frame);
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
      state.lastRenderedFrame = null;

      state.token0IsSpecial =
        msg.token0_is_special !== undefined ? Boolean(msg.token0_is_special) : true;
      state.token0IsBos = Boolean(msg.token0_is_bos);
      if (!state.hideSinkUserOverride) {
        hideSinkToggle.checked = state.token0IsSpecial;
        attnRenderer.hideSink = hideSinkToggle.checked;
      }
      syncHideSinkUI();

      neuronRenderer.reset();
      moeRenderer.reset();
      lensRenderer.setState([], -1);
      syncLayerRailViewport();
      syncSourceAndNormButtons(null);
      setPinnedExpert(null);
      attnRenderer.setPromptTokens(state.promptTokens);
      updateAttnScopeLabel();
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
    logit_lens: state.hasLogitLens,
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
  showFrameAt(Number(scrubber.value), false, { clearTrail: true });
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

// Logit Lens controls
document.querySelectorAll("[data-lens-display]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-lens-display]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.lensDisplay = btn.dataset.lensDisplay;
    lensRenderer.displayMode = state.lensDisplay;
    syncPrimaryCanvasVisibility();
    if (state.viewIndex >= 0 && state.frames[state.viewIndex]) {
      showFrameAt(state.viewIndex, false);
    } else {
      lensRenderer.render();
    }
  });
});

lensMetricSelect.addEventListener("change", () => {
  state.lensMetric = lensMetricSelect.value;
  lensRenderer.colorMetric = state.lensMetric;
  updateLegend();
  lensRenderer.render();
});

logitsLensPill.addEventListener("click", () => {
  if (state.selectedLayer >= 0) {
    state.logitsFollowLayer = !state.logitsFollowLayer;
    if (state.viewIndex >= 0 && state.frames[state.viewIndex]) {
      renderLogits(state.frames[state.viewIndex]);
    }
  } else if (state.hasLogitLens) {
    setSource("logit_lens", true);
  }
});

lensSparkline.addEventListener("click", (e) => {
  if (!state.modelInfo || state.viewIndex < 0) return;
  const rect = lensSparkline.getBoundingClientRect();
  const relX = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
  const layer = Math.round(relX * Math.max(0, state.modelInfo.n_layers - 1));
  state.logitsFollowLayer = true;
  setSelectedLayer(state.selectedLayer === layer ? -1 : layer);
});

lensSparkline.addEventListener("dblclick", () => {
  if (state.hasLogitLens) {
    setSource("logit_lens", true);
  }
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
    state.normMode = btn.dataset.norm;
    sendJson({ type: "config", norm_mode: state.normMode });
    if (state.viewIndex >= 0 && state.frames[state.viewIndex]) {
      showFrameAt(state.viewIndex, false);
    } else {
      syncSourceAndNormButtons(null);
    }
  });
});

colormapSelect.addEventListener("change", (e) => {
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
  lensRenderer.resetView();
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
  state.hideSinkUserOverride = true;
  attnRenderer.hideSink = hideSinkToggle.checked;
  syncHideSinkUI();
  attnRenderer.refresh();
  updateAttnScopeLabel();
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
    showFrameAt(state.viewIndex - 1, false, { clearTrail: true });
  } else if (e.key === "ArrowRight" && state.viewIndex < state.frames.length - 1) {
    e.preventDefault();
    showFrameAt(state.viewIndex + 1, false, { clearTrail: true });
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
    lensRenderer.resetView();
  } else if ((e.key === "l" || e.key === "L") && state.hasLogitLens) {
    const nextSrc = state.source === "logit_lens" ? state.prevNonLensSource : "logit_lens";
    setSource(nextSrc, true);
  } else if (e.key === "3" && state.source !== "logit_lens") {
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
  lensRenderer.resize();
  attnRenderer.resize();
  if (state.viewIndex >= 0 && state.frames[state.viewIndex]) {
    const lens = state.frames[state.viewIndex].meta.logit_lens;
    if (lens) drawLensSparkline(lensSparkline, lens, state.selectedLayer);
  }
});

connectWebSocket();
