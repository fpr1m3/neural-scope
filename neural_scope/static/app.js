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
import { SAERenderer } from "/static/sae_viz.js";
import { NeuronWebGLRenderer, STEER_CODE } from "/static/webgl_neurons.js";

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

const DENSE_PRESETS = [
  {
    label: "Induction",
    prompt: "Trace how attention heads and SwiGLU MLP neurons collaborate to predict the next token.",
  },
  {
    label: "Code",
    prompt: "Write a fast Python function to pack GPU activation tensors into a uint8 ring buffer.",
  },
  {
    label: "Metaphor",
    prompt: "Describe a 36-layer neural network as a poetic metaphor of a glass orchestra.",
  },
];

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

const LOOP_PRESETS = [
  {
    label: "Loop Reasoning",
    prompt: "Trace how looped transformer passes refine next-token predictions through cross-loop message gates.",
  },
  {
    label: "Message Gate Code",
    prompt: "Write a clean Python function implementing Attention Residuals and a gated cross-loop residual update.",
  },
  {
    label: "Coda Metaphor",
    prompt: "Describe a 24-layer looped transformer executing 3 passes as an orchestra rehearsing a melody.",
  },
];

const ART_PRESETS = [
  { label: "Torus Knot", prompt: "Sculpt a spinning 3D holographic torus knot and twin orbital MoE helices" },
  { label: "Double Helix", prompt: "Weave a luminous 3D DNA double helix with pulsing base-pair rungs" },
  { label: "Spiral Galaxy", prompt: "Render a rotating barred 3D spiral galaxy with orbital MoE star clusters" },
  { label: "Quantum Ripples", prompt: "Project 3D spherical quantum wave interference and expanding constellation shells" },
  { label: "Turing Coral", prompt: "Grow 3D reaction-diffusion Turing coral waves across the translucent glass stack" },
  { label: "Supernova", prompt: "Launch multi-layer neural fireworks and radial supernova starbursts" },
];

const URL_PARAMS = new URLSearchParams(location.search);
const API_TOKEN = URL_PARAMS.get("token") || "";

const state = {
  ws: null,
  wsHeartbeat: null,
  modelInfo: null,
  modelLoading: false,
  modelsCatalog: null,
  isMoE: false,
  isArt: false,
  isLooped: false,
  loopInfo: null,
  hasBlockAttnRes: false,
  loopPasses: 3,
  codaLensMode: "full_coda",   // "full_coda" | "block_final" | "raw"
  pinScope: "visit",           // "visit" | "physical"
  hasLogitLens: true,
  hasTopology: true,
  hasSteering: true,
  hasSae: false,
  saeInfo: null,
  saeLoading: false,
  saeCatalog: null,
  saeDisplay: "concepts", // "concepts" | "timeline"
  pinnedSaeFeature: null, // number | null
  saeStrength: 150,       // alpha multiplier for SAE concept steering (±alpha * W_dec[f])
  saeSteerMap: new Map(), // feature_id -> { mode, strength, label }
  saeLabelMap: new Map(), // feature_id -> { label, url }
  streaming: false,
  stopPending: false,
  paused: false,
  followLive: true,
  viewMode: "2d",         // "2d" | "3d"
  autoOrbit: false,
  source: "mlp",          // "experts" | "mlp" | "residual" | "logit_lens" | "sae"
  prevNonLensSource: "mlp",
  normMode: "delta",      // "delta" | "raw"
  topologyMode: "index",  // "index" | "weights" | "coact"
  topologies: {
    weights: { mlp: null, residual: null },
    coact: { mlp: null, residual: null },
  },
  topologyNotice: "",
  brushEnabled: false,
  brushMode: "excite",    // "excite" | "suppress" | "ablate" | "erase"
  brushRadius: 4,
  brushStrength: 3.0,
  steerMaps: { mlp: new Map(), residual: new Map() },
  steerOverlays: { mlp: null, residual: null },
  steerSummary: { active_count: 0, mlp_count: 0, residual_count: 0, layers: [] },
  moeDisplay: "current",  // "current" | "heatmap"
  moeTab: "hot",          // "hot" | "layer" | "neurons"
  lensDisplay: "cascade", // "cascade" | "grid"
  lensMetric: "prob",     // "prob" | "entropy" | "kl"
  logitsFollowLayer: true,
  maxTps: 4,
  selectedLayer: -1,
  pinnedExpert: null,     // { layer, expert, visits? } | null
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
const btnModels = $("btn-models");
const btnSaeModal = $("btn-sae-modal");
const modelModalBackdrop = $("model-modal-backdrop");
const btnCloseModels = $("btn-close-models");
const modelHwBadge = $("model-hw-badge");
const modelModalStatus = $("model-modal-status");
const modelPresetsGrid = $("model-presets-grid");
const customModelForm = $("custom-model-form");
const customModelId = $("custom-model-id");
const customModelDtype = $("custom-model-dtype");
const customModel4bit = $("custom-model-4bit");
const btnLoadCustomModel = $("btn-load-custom-model");
const saeModalBackdrop = $("sae-modal-backdrop");
const btnCloseSae = $("btn-close-sae");
const btnUnloadSae = $("btn-unload-sae");
const saeActiveBadge = $("sae-active-badge");
const saeModalStatus = $("sae-modal-status");
const saePresetsGrid = $("sae-presets-grid");
const customSaeForm = $("custom-sae-form");
const customSaeRepo = $("custom-sae-repo");
const customSaeFile = $("custom-sae-file");
const customSaeLayer = $("custom-sae-layer");
const customSaeNpModel = $("custom-sae-np-model");
const customSaeNpSource = $("custom-sae-np-source");
const btnLoadCustomSae = $("btn-load-custom-sae");
const btnGenerate = $("btn-generate");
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
const loopPassesWrap = $("loop-passes-wrap");
const loopPassesSelect = $("loop-passes-select");
const speedSelect = $("speed-select");
const scrubber = $("history-scrubber");
const btnLive = $("btn-live");
const primaryPanelTitle = $("primary-panel-title");
const neuronDimsLabel = $("neuron-dims-label");
const steerActivePill = $("steer-active-pill");
const neuronHud = $("neuron-hud");
const legendBar = $("legend-bar");
const legendLo = $("legend-lo");
const legendHi = $("legend-hi");
const layerRail = $("layer-rail");
const layerRailTrack = $("layer-rail-track");
const neuronCanvas = $("neuron-canvas");
const moeCanvas = $("moe-canvas");
const lensCanvas = $("lens-canvas");
const saeCanvas = $("sae-canvas");
const viewModeGroup = $("view-mode-group");
const btnAutoOrbit = $("btn-auto-orbit");
const btnSourceExperts = $("btn-source-experts");
const btnSourceMlp = $("btn-source-mlp");
const btnSourceLens = $("btn-source-lens");
const btnSourceSae = $("btn-source-sae");
const moeDisplayGroup = $("moe-display-group");
const lensDisplayGroup = $("lens-display-group");
const saeDisplayGroup = $("sae-display-group");
const lensMetricSelect = $("lens-metric-select");
const codaLensSelect = $("coda-lens-select");
const topologyGroup = $("topology-group");
const normGroup = $("norm-group");
const colormapSelect = $("colormap-select");
const gainSliderWrap = $("gain-slider-wrap");
const gateSliderWrap = $("gate-slider-wrap");
const trailSliderWrap = $("trail-slider-wrap");
const btnBrushToggle = $("btn-brush-toggle");
const brushToolbar = $("brush-toolbar");
const brushRadiusSlider = $("brush-radius-slider");
const brushRadiusVal = $("brush-radius-val");
const brushStrengthWrap = $("brush-strength-wrap");
const brushStrengthSlider = $("brush-strength-slider");
const brushStrengthVal = $("brush-strength-val");
const brushStatus = $("brush-status");
const btnClearSteer = $("btn-clear-steer");
const attnScopeLabel = $("attn-scope-label");
const attnLayerSelect = $("attn-layer-select");
const attnHeadSelect = $("attn-head-select");
const headStripWrap = $("head-strip-wrap");
const hideSinkWrap = $("hide-sink-wrap");
const hideSinkLabel = $("hide-sink-label");
const hideSinkToggle = $("hide-sink-toggle");
const attnMinSlider = $("attn-min-slider");
const inspectorColumn = $("inspector-column");
const transcriptBody = $("transcript-body");
const transcriptHint = $("transcript-hint");
const logitsPanelTitle = $("logits-panel-title");
const logitsLensPill = $("logits-lens-pill");
const logitsHint = $("logits-hint");
const logitsList = $("logits-list");
const lensSparklineWrap = $("lens-sparkline-wrap");
const lensSparklineMeta = $("lens-sparkline-meta");
const lensSparkline = $("lens-sparkline");
const panelLoopDynamics = $("panel-loop-dynamics");
const btnLoopCodaMode = $("btn-loop-coda-mode");
const loopPanelHint = $("loop-panel-hint");
const loopPassesList = $("loop-passes-list");
const spikesList = $("spikes-list");
const inspectorPanelTitle = $("inspector-panel-title");
const inspectorPanelHint = $("inspector-panel-hint");
const moeInspectorTabs = $("moe-inspector-tabs");
const moeTelemetryBox = $("moe-telemetry-box");
const moeEntropyVal = $("moe-entropy-val");
const moeEntropyBar = $("moe-entropy-bar");
const moeTurnoverVal = $("moe-turnover-val");
const moeTurnoverBar = $("moe-turnover-bar");
const saeTelemetryBox = $("sae-telemetry-box");
const saeL0Val = $("sae-l0-val");
const saeL0Bar = $("sae-l0-bar");
const saeFveVal = $("sae-fve-val");
const saeFveBar = $("sae-fve-bar");
const saeStrengthSlider = $("sae-strength-slider");
const saeStrengthVal = $("sae-strength-val");
const saeSteerStrip = $("sae-steer-strip");
const saeSteerLabel = $("sae-steer-label");
const btnClearSaeSteer = $("btn-clear-sae-steer");
const pinnedExpertBar = $("pinned-expert-bar");
const pinnedExpertLabel = $("pinned-expert-label");
const btnPinScope = $("btn-pin-scope");
const btnClearExpert = $("btn-clear-expert");

function decodeBase64Int32(b64) {
  if (!b64) return null;
  let bytes;
  if (typeof atob === "function") {
    const bin = atob(b64);
    bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  } else if (typeof Buffer !== "undefined") {
    const buf = Buffer.from(b64, "base64");
    bytes = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  } else {
    return null;
  }
  const aligned = new Uint8Array(bytes.length);
  aligned.set(bytes);
  return new Int32Array(aligned.buffer);
}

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

function getActiveNeuronTarget() {
  const curFrame =
    state.viewIndex >= 0 && state.viewIndex < state.frames.length
      ? state.frames[state.viewIndex]
      : null;
  if (curFrame && curFrame.meta) {
    return getFrameNeuronSource(curFrame.meta);
  }
  return state.source === "mlp" ? "mlp" : "residual";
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

function getVisitMeta(visitIdx) {
  if (!state.isLooped || !state.loopInfo || !Array.isArray(state.loopInfo.visit_map)) {
    return null;
  }
  return state.loopInfo.visit_map[visitIdx] || null;
}

function formatLayerLabel(visitIdx, compact = false, pad = true) {
  const entry = getVisitMeta(visitIdx);
  if (entry) {
    if (compact && entry.rail_label) return entry.rail_label;
    if (entry.label) return entry.label;
  }
  return `L${pad ? String(visitIdx).padStart(2, "0") : String(visitIdx)}`;
}

function getSiblingVisits(visitIdx) {
  const entry = getVisitMeta(visitIdx);
  if (!entry || !state.loopInfo) return [visitIdx];
  if (Array.isArray(state.loopInfo.physical_to_visits)) {
    const list = state.loopInfo.physical_to_visits[entry.physical_layer];
    if (Array.isArray(list) && list.length > 0) return list.slice();
  }
  if (Array.isArray(state.loopInfo.visit_map)) {
    const visits = [];
    for (let v = 0; v < state.loopInfo.visit_map.length; v++) {
      const vm = state.loopInfo.visit_map[v];
      if (vm && vm.physical_layer === entry.physical_layer) visits.push(v);
    }
    if (visits.length > 0) return visits;
  }
  return [visitIdx];
}

function resolvePinnedVisits(pinned) {
  if (!pinned) return [];
  if (Array.isArray(pinned.visits) && pinned.visits.length > 0) return pinned.visits;
  return [pinned.layer];
}

function syncRailSiblingHighlights(anchorVisit = -1) {
  const target = anchorVisit >= 0 ? anchorVisit : state.selectedLayer;
  const siblings =
    state.isLooped && target >= 0 ? new Set(getSiblingVisits(target)) : new Set();
  const hasMultiple = siblings.size > 1;
  for (const el of layerRailTrack.children) {
    const v = Number(el.dataset.layer);
    el.classList.toggle("loop-sibling", hasMultiple && siblings.has(v));
  }
}

function codaModeDisplayLabel(mode) {
  if (mode === "full_coda") return "Full Coda";
  if (mode === "raw") return "Raw Layer";
  return "Block-Final";
}

function setCodaLensMode(mode, notifyServer = true) {
  const valid = mode === "full_coda" || mode === "raw" ? mode : "block_final";
  state.codaLensMode = valid;
  if (codaLensSelect) codaLensSelect.value = valid;
  if (btnLoopCodaMode) btnLoopCodaMode.textContent = codaModeDisplayLabel(valid);
  if (notifyServer) {
    sendJson({ type: "config", coda_lens_mode: valid });
  }
  if (state.viewIndex >= 0 && state.frames[state.viewIndex]) {
    if (state.isLooped) renderLoopInspector(state.frames[state.viewIndex]);
    if (state.source === "logit_lens") showFrameAt(state.viewIndex, false);
  }
}

function defaultHudText() {
  if (state.source === "sae") {
    if (!state.hasSae) {
      return "No SAE attached · Click SAE ▾ in top bar (or canvas) to load Gemma Scope 2 or Toy SAE";
    }
    return state.saeDisplay === "timeline"
      ? "SAE Concept Timeline · Click cell to scrub & pin · Steer via + / − / 0 in inspector"
      : "SAE Active Concepts · Click concept to pin tokens · Steer via + / − / 0 in inspector";
  }
  if (state.source === "logit_lens") {
    return state.lensDisplay === "grid"
      ? "Token × Layer Logit Lens · Scroll to zoom · Drag to pan · Click any cell to scrub & solo layer"
      : "Layer Cascade (norm + lm_head) · Scroll to zoom layers · Click any layer to solo & sync Attention";
  }
  if (state.isMoE && state.source === "experts") {
    if (state.viewMode === "3d") {
      return state.isArt
        ? "3D MoE Particle Constellations · Drag to orbit · Scroll to zoom · Press O to toggle Auto-Orbit"
        : "Drag to orbit 3D MoE expert stack · Scroll to zoom · Click layer rail to solo · Double-click to reset";
    }
    const modeTag = state.moeDisplay === "heatmap" ? "Session Heatmap" : "Top-K Routing";
    return `${modeTag} · Scroll to zoom · Click any expert (L,E) to highlight its tokens · Click layer rail to solo`;
  }
  if (state.brushEnabled) {
    if (state.viewMode === "3d") {
      return state.selectedLayer >= 0
        ? `Brush active on ${formatLayerLabel(state.selectedLayer)} 3D slab · Drag slab to paint · Shift+drag to orbit`
        : "Brush active · Click a layer on the rail to paint its 3D slab (or drag to orbit)";
    }
    return `Brush active (${state.brushMode}) · Drag to paint steering · Shift+drag to pan · Press B to exit`;
  }
  if (state.topologyNotice) {
    return state.topologyNotice;
  }
  const topoTag =
    state.topologyMode === "weights"
      ? "Cortical (Weights) · "
      : state.topologyMode === "coact"
        ? "Cortical (Co-Act) · "
        : "";
  return state.viewMode === "2d"
    ? `${topoTag}Zoom ${neuronRenderer.zoom.toFixed(1)}× · Scroll to zoom · Drag to pan · Click layer to solo`
    : `${topoTag}Drag to orbit 3D layer stack · Scroll to tilt · Press O to auto-orbit · Double-click to reset`;
}

// Renderers
const neuronRenderer = new NeuronWebGLRenderer(neuronCanvas, {
  onHover: (info) => {
    if (!info) {
      neuronHud.textContent = defaultHudText();
      return;
    }
    const sign = info.signed >= 0 ? "+" : "";
    const mapStr = info.mapped ? ` [Map #${info.displaySlot.toLocaleString()}]` : "";
    const slabStr =
      info.slabRow !== undefined ? ` · Slab (${info.slabCol},${info.slabRow})` : ` · ${info.zoom.toFixed(1)}×`;
    neuronHud.textContent = `${formatLayerLabel(info.layer)} · Neuron #${info.neuron.toLocaleString()}${mapStr} · val ${sign}${info.signed.toFixed(3)}${slabStr}`;
  },
  onLayerClick: (layer) => {
    setSelectedLayer(state.selectedLayer === layer ? -1 : layer);
  },
  onBrushStroke: (entries) => {
    handleBrushStroke(entries);
  },
});

const moeRenderer = new MoERoutingRenderer(moeCanvas, {
  onHover: (info) => {
    if (!info) {
      neuronHud.textContent = defaultHudText();
      return;
    }
    if (info.isDense) {
      neuronHud.textContent = `${formatLayerLabel(info.layer)} · Dense MLP layer (no MoE routing)`;
      return;
    }
    const status =
      info.activeRank >= 0
        ? `ACTIVE #${info.activeRank + 1} (w=${info.weight.toFixed(3)}, p=${info.rawProb.toFixed(3)})`
        : `dormant (p=${info.rawProb.toFixed(3)})`;
    neuronHud.textContent =
      `${formatLayerLabel(info.layer)} · E${String(info.expert).padStart(3, "0")} · ${status} · ` +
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
    const lTag = formatLayerLabel(info.layer);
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

const saeRenderer = new SAERenderer(saeCanvas, {
  onHover: (hit) => {
    if (!hit) {
      neuronHud.textContent = defaultHudText();
      return;
    }
    const tokPart = hit.tokenText ? ` · "${formatLensToken(hit.tokenText)}"` : "";
    neuronHud.textContent =
      `SAE #${hit.featureId} · ${hit.label} · act=${Number(hit.act || 0).toFixed(2)}${tokPart}`;
  },
  onSelectFeature: (fid, label) => {
    if (state.pinnedSaeFeature === fid) {
      setPinnedSaeFeature(null);
    } else {
      setPinnedSaeFeature(fid, label);
    }
  },
  onSelectFrame: (frameIdx) => {
    state.followLive = false;
    btnLive.classList.remove("active");
    showFrameAt(frameIdx, false);
  },
  onOpenSaeModal: () => {
    openSaeModal();
  },
});
saeRenderer.steeredFeatures = state.saeSteerMap;
saeRenderer.labelMap = state.saeLabelMap;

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
  if (state.source === "sae") {
    legendBar.style.background = "linear-gradient(90deg, #0e2c4a, #38e8ff, #ffbe3c)";
    legendLo.textContent = "0.0";
    legendHi.textContent = "Peak";
  } else if (state.source === "logit_lens") {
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
    state.source !== "logit_lens" &&
    state.source !== "sae" &&
    !(state.isMoE && state.source === "experts");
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

let _orbitRaf = null;
let _orbitLastTs = 0;

function stopOrbitLoop() {
  if (_orbitRaf !== null && typeof cancelAnimationFrame === "function") {
    cancelAnimationFrame(_orbitRaf);
  }
  _orbitRaf = null;
  _orbitLastTs = 0;
}

function tickOrbit(ts) {
  if (
    !state.autoOrbit ||
    state.viewMode !== "3d" ||
    state.source === "logit_lens" ||
    state.source === "sae"
  ) {
    stopOrbitLoop();
    return;
  }
  if (_orbitLastTs > 0) {
    const dt = Math.min(0.08, Math.max(0.0, (ts - _orbitLastTs) / 1000));
    const speed = 0.36;
    const showingExperts = state.isMoE && state.source === "experts";
    if (showingExperts) {
      if (!moeRenderer._dragging) {
        moeRenderer.yaw += dt * speed;
        moeRenderer.render();
      }
    } else if (!neuronRenderer._dragging && !neuronRenderer._painting) {
      neuronRenderer.yaw += dt * speed;
      neuronRenderer.render();
    }
  }
  _orbitLastTs = ts;
  if (typeof requestAnimationFrame === "function") {
    _orbitRaf = requestAnimationFrame(tickOrbit);
  }
}

function setAutoOrbit(enabled) {
  state.autoOrbit = Boolean(enabled);
  if (btnAutoOrbit) {
    btnAutoOrbit.classList.toggle("active", state.autoOrbit);
  }
  if (
    state.autoOrbit &&
    state.viewMode === "3d" &&
    state.source !== "logit_lens" &&
    state.source !== "sae"
  ) {
    if (_orbitRaf === null && typeof requestAnimationFrame === "function") {
      _orbitLastTs = 0;
      _orbitRaf = requestAnimationFrame(tickOrbit);
    }
  } else {
    stopOrbitLoop();
  }
}

function setViewMode(nextMode) {
  state.viewMode = nextMode === "3d" ? "3d" : "2d";
  document.querySelectorAll("[data-view-mode]").forEach((b) => {
    b.classList.toggle("active", b.dataset.viewMode === state.viewMode);
  });
  neuronRenderer.mode = state.viewMode;
  moeRenderer.mode = state.viewMode;
  syncPrimaryCanvasVisibility();
  neuronRenderer.render();
  moeRenderer.render();
  if (state.viewMode === "3d" && state.autoOrbit) {
    setAutoOrbit(true);
  } else {
    stopOrbitLoop();
  }
}

function syncTopologyButtons() {
  document.querySelectorAll("[data-topology]").forEach((b) => {
    b.classList.toggle("active", b.dataset.topology === state.topologyMode);
  });
}

function applyActiveTopology(targetSrc = null) {
  const effSrc = targetSrc || getActiveNeuronTarget();
  if (state.topologyMode === "index") {
    neuronRenderer.setPermutation(null);
    return;
  }
  const bucket = state.topologies[state.topologyMode];
  const entry = bucket ? bucket[effSrc] : null;
  if (entry && entry.perm) {
    neuronRenderer.setPermutation(entry.perm, {
      shared: entry.shared,
      nLayers: entry.nLayers,
      nNeurons: entry.nNeurons,
    });
  } else {
    neuronRenderer.setPermutation(null);
  }
}

function setTopologyMode(mode) {
  const valid = mode === "weights" || mode === "coact" ? mode : "index";
  state.topologyMode = valid;
  state.topologyNotice = "";
  syncTopologyButtons();

  const effSrc = getActiveNeuronTarget();
  if (valid === "index") {
    neuronRenderer.setPermutation(null);
    neuronHud.textContent = defaultHudText();
    if (state.viewIndex >= 0 && state.frames[state.viewIndex]) {
      showFrameAt(state.viewIndex, false);
    }
    return;
  }

  if (valid === "weights" && state.topologies.weights[effSrc]) {
    applyActiveTopology(effSrc);
    neuronHud.textContent = defaultHudText();
    if (state.viewIndex >= 0 && state.frames[state.viewIndex]) {
      showFrameAt(state.viewIndex, false);
    }
    return;
  }

  state.topologyNotice =
    valid === "coact"
      ? "Computing live co-activation cortical map..."
      : "Computing model weight-geometry cortical map...";
  neuronHud.textContent = state.topologyNotice;
  sendJson({ type: "topology", mode: valid, source: effSrc });
}

function handleTopologyMessage(msg) {
  const mode = msg.mode === "coact" ? "coact" : "weights";
  const src = msg.source === "mlp" ? "mlp" : "residual";
  const perm = decodeBase64Int32(msg.perm_i32_b64);
  if (!perm) return;
  state.topologies[mode][src] = {
    perm,
    shared: Boolean(msg.shared_across_layers),
    nLayers: Number(msg.n_layers) || 0,
    nNeurons: Number(msg.n_neurons) || 0,
    method: msg.method || "",
  };
  state.topologyNotice = "";
  if (state.topologyMode === mode && getActiveNeuronTarget() === src) {
    applyActiveTopology(src);
    if (state.viewIndex >= 0 && state.frames[state.viewIndex]) {
      showFrameAt(state.viewIndex, false);
    }
  }
  neuronHud.textContent = defaultHudText();
}

function ensureSteerOverlay(target) {
  if (!state.modelInfo) return null;
  const nLayers = state.modelInfo.n_layers || neuronRenderer.nLayers;
  const nNeurons =
    target === "mlp"
      ? state.modelInfo.mlp_dim || neuronRenderer.nNeurons
      : state.modelInfo.hidden_dim || neuronRenderer.nNeurons;
  if (nLayers <= 0 || nNeurons <= 0) return null;
  const cur = state.steerOverlays[target];
  if (!cur || cur.length !== nLayers * nNeurons) {
    state.steerOverlays[target] = new Uint8Array(nLayers * nNeurons);
  }
  return { buf: state.steerOverlays[target], nLayers, nNeurons };
}

function syncSteeringOverlayToRenderer(targetSrc = null) {
  const effSrc = targetSrc || getActiveNeuronTarget();
  const map = state.steerMaps[effSrc];
  const info = ensureSteerOverlay(effSrc);
  if (!info || !map || map.size === 0) {
    neuronRenderer.setSteeringOverlay(null, 0, 0, false);
    return;
  }
  neuronRenderer.setSteeringOverlay(info.buf, info.nLayers, info.nNeurons, true);
}

function recomputeLocalSteerSummary() {
  const mlpCount = state.steerMaps.mlp.size;
  const resCount = state.steerMaps.residual.size;
  const layerSet = new Set();
  for (const entry of state.steerMaps.mlp.values()) layerSet.add(entry.layer);
  for (const entry of state.steerMaps.residual.values()) layerSet.add(entry.layer);
  state.steerSummary = {
    active_count: mlpCount + resCount,
    mlp_count: mlpCount,
    residual_count: resCount,
    layers: Array.from(layerSet).sort((a, b) => a - b),
  };
}

function syncSteeringUI() {
  const count = state.steerSummary.active_count || 0;
  const showingNeurons =
    state.source !== "logit_lens" &&
    state.source !== "sae" &&
    !(state.isMoE && state.source === "experts");

  if (btnBrushToggle) {
    btnBrushToggle.classList.toggle("active", state.brushEnabled && showingNeurons);
    btnBrushToggle.classList.toggle("has-steering", count > 0);
    btnBrushToggle.textContent = count > 0 ? `Brush · ${count}` : "Brush";
  }
  if (steerActivePill) {
    steerActivePill.classList.toggle("hidden", count === 0);
    steerActivePill.textContent = `Steered: ${count}N`;
  }
  if (brushToolbar) {
    brushToolbar.classList.toggle("hidden", !(state.brushEnabled && showingNeurons));
  }
  neuronCanvas.classList.toggle("brush-active", Boolean(state.brushEnabled && showingNeurons));
  if (brushStrengthWrap) {
    const dimStrength = state.brushMode === "ablate" || state.brushMode === "erase";
    brushStrengthWrap.classList.toggle("disabled", dimStrength);
  }
  if (brushStatus) {
    if (count > 0) {
      const layerPreview = state.steerSummary.layers
        .slice(0, 4)
        .map((l) => formatLayerLabel(l))
        .join(", ");
      const more = state.steerSummary.layers.length > 4 ? "…" : "";
      const targetTag = getActiveNeuronTarget().toUpperCase();
      brushStatus.textContent = `${count} steered (${layerPreview}${more}) · Painting ${targetTag}`;
    } else if (state.viewMode === "3d") {
      brushStatus.textContent =
        state.selectedLayer >= 0
          ? `3D Slab ${formatLayerLabel(state.selectedLayer)} ready · Drag on slab to paint`
          : "Select a layer on the rail to paint its 3D slab";
    } else {
      brushStatus.textContent = "Drag on canvas to paint causal interventions · Shift+drag pans";
    }
  }
}

function setBrushEnabled(enabled) {
  state.brushEnabled = Boolean(enabled);
  neuronRenderer.brushEnabled = state.brushEnabled;
  syncSteeringUI();
  neuronHud.textContent = defaultHudText();
  neuronRenderer.resize();
}

function setBrushMode(mode) {
  const valid = ["excite", "suppress", "ablate", "erase"].includes(mode) ? mode : "excite";
  state.brushMode = valid;
  neuronRenderer.brushMode = valid;
  document.querySelectorAll("[data-brush-mode]").forEach((b) => {
    b.classList.toggle("active", b.dataset.brushMode === valid);
  });
  syncSteeringUI();
  neuronHud.textContent = defaultHudText();
}

function handleBrushStroke(entries) {
  if (!entries || !entries.length) return;
  const target = getActiveNeuronTarget();
  const map = state.steerMaps[target];
  const overlayInfo = ensureSteerOverlay(target);
  const nNeurons = overlayInfo ? overlayInfo.nNeurons : neuronRenderer.nNeurons;

  for (const item of entries) {
    const key = `${item.layer}:${item.neuron}`;
    const idx = item.layer * nNeurons + item.neuron;
    if (item.mode === "erase") {
      map.delete(key);
      if (overlayInfo && idx >= 0 && idx < overlayInfo.buf.length) {
        overlayInfo.buf[idx] = STEER_CODE.none;
      }
    } else {
      map.set(key, item);
      if (overlayInfo && idx >= 0 && idx < overlayInfo.buf.length) {
        overlayInfo.buf[idx] = STEER_CODE[item.mode] || STEER_CODE.excite;
      }
    }
  }

  recomputeLocalSteerSummary();
  syncSteeringOverlayToRenderer(target);
  syncSteeringUI();
  sendJson({ type: "steer", op: "paint", target, entries });
}

function clearSteering(target = "all") {
  if (target === "all" || target === "mlp") {
    state.steerMaps.mlp.clear();
    if (state.steerOverlays.mlp) state.steerOverlays.mlp.fill(0);
  }
  if (target === "all" || target === "residual") {
    state.steerMaps.residual.clear();
    if (state.steerOverlays.residual) state.steerOverlays.residual.fill(0);
  }
  recomputeLocalSteerSummary();
  syncSteeringOverlayToRenderer();
  syncSteeringUI();
  sendJson({ type: "steer", op: "clear", target });
}

function syncSaeBadge() {
  const info = state.saeInfo;
  const attached = Boolean(state.hasSae && info);
  if (btnSaeModal) {
    btnSaeModal.classList.toggle("attached", attached);
    btnSaeModal.textContent = attached ? `SAE · L${info.layer}` : "SAE ▾";
    btnSaeModal.title = attached
      ? `Attached: ${info.sae_id} (Layer L${info.layer}, ${(info.d_sae || 0).toLocaleString()} features) — click to switch or detach`
      : "Attach or manage a Sparse Autoencoder (Gemma Scope 2 / Gemma Scope / Toy SAE)";
  }
  if (btnSourceSae) {
    btnSourceSae.classList.toggle("attached", attached);
  }
  if (saeActiveBadge) {
    saeActiveBadge.textContent = attached
      ? `${info.sae_id} · L${info.layer} · ${(info.d_sae || 0).toLocaleString()}F`
      : "No SAE attached";
  }
  if (btnUnloadSae) {
    btnUnloadSae.classList.toggle("hidden", !attached);
  }
}

function syncPrimaryCanvasVisibility() {
  const showingSae = state.source === "sae";
  const showingLens = !showingSae && state.source === "logit_lens";
  const showingExperts = !showingSae && !showingLens && state.isMoE && state.source === "experts";
  const showingNeurons = !showingSae && !showingLens && !showingExperts;

  if (saeCanvas) saeCanvas.classList.toggle("hidden", !showingSae);
  lensCanvas.classList.toggle("hidden", !showingLens);
  moeCanvas.classList.toggle("hidden", !showingExperts);
  neuronCanvas.classList.toggle("hidden", !showingNeurons);

  viewModeGroup.classList.toggle("hidden", showingLens || showingSae);
  if (btnAutoOrbit) {
    btnAutoOrbit.classList.toggle("hidden", showingLens || showingSae || state.viewMode !== "3d");
  }
  moeDisplayGroup.classList.toggle("hidden", !showingExperts);
  lensDisplayGroup.classList.toggle("hidden", !showingLens);
  if (saeDisplayGroup) saeDisplayGroup.classList.toggle("hidden", !showingSae);
  lensMetricSelect.classList.toggle("hidden", !(showingLens && state.lensDisplay === "grid"));
  if (codaLensSelect) {
    codaLensSelect.classList.toggle("hidden", !(showingLens && (state.isLooped || state.hasBlockAttnRes)));
  }
  if (topologyGroup) {
    topologyGroup.classList.toggle("hidden", !showingNeurons || !state.hasTopology);
  }
  normGroup.classList.toggle("hidden", !showingNeurons);
  colormapSelect.classList.toggle("hidden", showingLens || showingSae);
  gainSliderWrap.classList.toggle("hidden", showingLens || showingSae);
  gateSliderWrap.classList.toggle("hidden", !showingNeurons);
  trailSliderWrap.classList.toggle("hidden", showingLens || showingSae);
  if (btnBrushToggle) {
    btnBrushToggle.classList.toggle("hidden", !showingNeurons || !state.hasSteering);
  }

  // Sync inspector header & telemetry cards for SAE vs MoE vs Dense
  if (showingSae) {
    inspectorPanelTitle.textContent = "SAE CONCEPTS & STEERING";
    inspectorPanelHint.classList.add("hidden");
    moeInspectorTabs.classList.add("hidden");
    moeTelemetryBox.classList.add("hidden");
    if (saeTelemetryBox) saeTelemetryBox.classList.remove("hidden");
  } else {
    if (saeTelemetryBox) saeTelemetryBox.classList.add("hidden");
    if (state.isArt || state.isMoE) {
      inspectorPanelTitle.textContent = "MOE TELEMETRY";
      inspectorPanelHint.classList.add("hidden");
      moeInspectorTabs.classList.remove("hidden");
      moeTelemetryBox.classList.remove("hidden");
    } else {
      inspectorPanelTitle.textContent = "TOP FIRING NEURONS";
      inspectorPanelHint.classList.remove("hidden");
      moeInspectorTabs.classList.add("hidden");
      moeTelemetryBox.classList.add("hidden");
    }
  }

  layerRail.classList.toggle("moe-aligned", showingExperts && state.viewMode === "2d");
  layerRail.classList.toggle("lens-aligned", showingLens);
  syncLayerRailViewport();
  syncSteeringUI();

  if (showingSae) {
    primaryPanelTitle.textContent =
      state.saeDisplay === "timeline"
        ? "SAE CONCEPT TIMELINE · TOKEN × FEATURE"
        : "SAE FEATURES · ACTIVE CONCEPTS";
  } else if (showingLens) {
    primaryPanelTitle.textContent =
      state.lensDisplay === "grid" ? "LOGIT LENS · TOKEN × LAYER MATRIX" : "LIVE LOGIT LENS · LAYER CASCADE";
  } else if (showingExperts) {
    if (state.isArt) {
      primaryPanelTitle.textContent =
        state.viewMode === "3d" ? "3D MOE PARTICLE CONSTELLATIONS" : "MOE CONSTELLATION MATRIX";
    } else {
      primaryPanelTitle.textContent =
        state.viewMode === "3d" ? "3D MOE EXPERT STACK" : "MOE EXPERT ROUTING MATRIX";
    }
  } else if (state.isArt) {
    primaryPanelTitle.textContent =
      state.viewMode === "3d" ? "3D VOLUMETRIC HOLOGRAM STACK" : "2D HOLOGRAM FIELD MATRIX";
  } else {
    primaryPanelTitle.textContent = "NEURON ACTIVATION MATRIX";
  }

  updateLegend();
  neuronHud.textContent = defaultHudText();
  if (showingSae) {
    saeRenderer.resize();
  } else if (showingLens) {
    lensRenderer.resize();
  } else if (showingExperts) {
    moeRenderer.resize();
  } else {
    neuronRenderer.resize();
  }
}

function setSource(src, notifyServer = true) {
  if (src !== "logit_lens" && src !== "sae") {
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
    if (
      (src === "mlp" || src === "residual") &&
      state.topologyMode === "weights" &&
      !state.topologies.weights[src]
    ) {
      sendJson({ type: "topology", mode: "weights", source: src });
    }
    showFrameAt(state.viewIndex, false);
  } else if (src === "sae") {
    renderSAEInspector(null);
    saeRenderer.render();
  } else if (src === "mlp" || src === "residual") {
    syncSteeringOverlayToRenderer(src);
    if (state.topologyMode !== "index") {
      if (state.topologies[state.topologyMode][src]) {
        applyActiveTopology(src);
      } else {
        sendJson({ type: "topology", mode: state.topologyMode, source: src });
      }
    }
  }
}

function installPresets(presets) {
  if (!presets || !presets.length) return;
  promptInput.value = presets[0].prompt;
  presetGroup.innerHTML = "";
  for (const item of presets) {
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

function configurePresetsForModel(isMoE, isArt = false, isLooped = false) {
  if (isArt) {
    installPresets(ART_PRESETS);
    return;
  }
  if (isLooped) {
    installPresets(LOOP_PRESETS);
    return;
  }
  if (isMoE) {
    installPresets(MOE_PRESETS);
    return;
  }
  installPresets(DENSE_PRESETS);
}

function resetSessionForModelSwitch() {
  state.streaming = false;
  state.paused = false;
  state.followLive = true;
  state.selectedLayer = -1;
  state.pinnedExpert = null;
  state.pinnedSaeFeature = null;
  state.pinnedTokenSet.clear();
  state.saeSteerMap.clear();
  state.saeLabelMap.clear();
  state.promptTokens = [];
  state.allTokens = [];
  state.frames = [];
  state.viewIndex = -1;
  state.lastRenderedFrame = null;
  state.topologyMode = "index";
  state.steerMaps.mlp.clear();
  state.steerMaps.residual.clear();
  state.steerOverlays = { mlp: null, residual: null };
  state.steerSummary = { active_count: 0, mlp_count: 0, residual_count: 0, layers: [] };

  scrubber.value = "0";
  scrubber.max = "0";
  scrubber.disabled = true;
  btnLive.classList.add("active");
  statStep.textContent = "0 / 0";
  statTps.textContent = "—";
  statMs.textContent = "—";
  statMoe.textContent = "—";
  logitsList.innerHTML = "";
  spikesList.innerHTML = "";
  if (loopPassesList) loopPassesList.innerHTML = "";
  lensSparklineWrap.classList.add("hidden");
  pinnedExpertBar.classList.add("hidden");
  if (btnPinScope) btnPinScope.classList.add("hidden");
  transcriptBody.innerHTML =
    '<span class="placeholder-note">Press <strong>Generate</strong> to stream activations and attention arcs in real time.</span>';

  neuronRenderer.reset();
  neuronRenderer.setPermutation(null);
  moeRenderer.reset();
  lensRenderer.setState([], -1);
  saeRenderer.pinnedFeature = null;
  saeRenderer.setState([], -1);
  attnRenderer.setPromptTokens([]);
  syncTopologyButtons();
  syncSteeringUI();
  syncSaeSteerStrip();
  updateTransportButtons();
}

function populateModelSelectors(info) {
  const prevModel = state.modelInfo;
  const prevPasses = prevModel && prevModel.loop ? prevModel.loop.loop_num_passes : null;
  const nextPasses = info && info.loop ? info.loop.loop_num_passes : null;
  const isModelSwitch =
    prevModel !== null &&
    (prevModel.model_id !== info.model_id ||
      prevModel.mode !== info.mode ||
      prevModel.is_moe !== info.is_moe ||
      Boolean(prevModel.is_looped) !== Boolean(info.is_looped));
  const isDepthChange =
    prevModel !== null &&
    !isModelSwitch &&
    (prevModel.n_layers !== info.n_layers || prevPasses !== nextPasses);
  const isInitialOrSwitch = prevModel === null || isModelSwitch;
  const needsStructureRebuild = isInitialOrSwitch || isDepthChange;

  if (isModelSwitch) {
    resetSessionForModelSwitch();
  } else if (isDepthChange) {
    state.selectedLayer = -1;
    state.pinnedExpert = null;
    state.pinnedTokenSet.clear();
    state.topologies.weights = { mlp: null, residual: null };
    state.topologies.coact = { mlp: null, residual: null };
    state.steerMaps.mlp.clear();
    state.steerMaps.residual.clear();
    state.steerOverlays = { mlp: null, residual: null };
    state.steerSummary = { active_count: 0, mlp_count: 0, residual_count: 0, layers: [] };
    neuronRenderer.selectedLayer = -1;
    moeRenderer.selectedLayer = -1;
    moeRenderer.pinnedExpert = null;
    lensRenderer.selectedLayer = -1;
    attnRenderer.selectedLayer = -1;
    pinnedExpertBar.classList.add("hidden");
    if (btnPinScope) btnPinScope.classList.add("hidden");
    syncSteeringUI();
  }

  state.modelInfo = info;
  state.isArt = info.mode === "art";
  state.isMoE = Boolean(info.is_moe && info.n_experts > 0);
  state.isLooped = Boolean(info.is_looped && info.loop);
  state.loopInfo = state.isLooped ? info.loop : null;
  state.hasBlockAttnRes = Boolean(info.has_block_attn_res || state.isLooped);
  if (state.isLooped && state.loopInfo && state.loopInfo.loop_num_passes) {
    state.loopPasses = Number(state.loopInfo.loop_num_passes);
  }
  state.hasLogitLens = info.has_logit_lens !== false;
  state.hasTopology = info.has_topology !== false;
  state.hasSteering = info.has_steering !== false;
  state.hasSae = Boolean(info.has_sae && info.sae);
  state.saeInfo = info.sae || null;
  saeRenderer.activeSaeInfo = state.saeInfo;
  if (!state.hasSae) {
    state.saeSteerMap.clear();
  }
  syncSaeBadge();
  syncSaeSteerStrip();
  btnSourceLens.classList.toggle("hidden", !state.hasLogitLens);

  // Propagate loop metadata to renderers & inspector panels (zero impact for standard models)
  moeRenderer.loopInfo = state.isLooped ? state.loopInfo : null;
  lensRenderer.loopInfo = state.isLooped ? state.loopInfo : null;
  neuronRenderer.loopBoundaries =
    state.isLooped && state.loopInfo && Array.isArray(state.loopInfo.pass_boundaries)
      ? state.loopInfo.pass_boundaries
      : [];

  if (inspectorColumn) {
    inspectorColumn.classList.toggle("has-loop-panel", state.isLooped);
  }
  if (panelLoopDynamics) {
    panelLoopDynamics.classList.toggle("hidden", !state.isLooped);
  }
  if (loopPassesWrap && loopPassesSelect) {
    const canChange = Boolean(state.isLooped && state.loopInfo && state.loopInfo.can_change_passes);
    loopPassesWrap.classList.toggle("hidden", !canChange);
    if (canChange) {
      const pStr = String(state.loopPasses);
      if (!Array.from(loopPassesSelect.options).some((o) => o.value === pStr)) {
        const opt = document.createElement("option");
        opt.value = pStr;
        opt.textContent = `${pStr}P`;
        loopPassesSelect.appendChild(opt);
      }
      loopPassesSelect.value = pStr;
    }
  }
  if (state.isLooped) {
    setCodaLensMode(state.codaLensMode, false);
    if (loopPanelHint) {
      const nPhys = info.n_physical_layers || info.n_layers;
      loopPanelHint.textContent = `${state.loopPasses}P · ${nPhys}L → ${info.n_layers}V`;
    }
  }

  if (needsStructureRebuild) {
    // Reset cached topologies & steering overlays when model dimensions change
    state.topologies.weights = { mlp: null, residual: null };
    state.topologies.coact = { mlp: null, residual: null };
    state.steerOverlays = { mlp: null, residual: null };
  }

  const depthBadge = state.isLooped
    ? `${info.n_physical_layers || info.n_layers}L × ${state.loopPasses}P (${info.n_layers}V)`
    : `${info.n_layers}L`;
  const depthUnit = state.isLooped ? "V" : "L";

  if (state.isArt) {
    modelBadge.textContent =
      `${info.model_id} · ${info.n_layers}L × 128×${Math.ceil((info.mlp_dim || 8192) / 128)} Voxels · ${info.n_experts}E Constellations`;
    statNeuronsLabel.textContent = "HOLOGRAM VOXELS";
    statNeurons.textContent = (info.total_mlp_neurons || info.n_layers * info.mlp_dim || 0).toLocaleString();
    metricMoeRouting.classList.remove("hidden");

    btnSourceExperts.classList.remove("hidden");
    btnSourceExperts.textContent = "MoE Constellations";
    btnSourceMlp.textContent = "3D Hologram";

    moeRenderer.nLayers = info.n_layers;
    moeRenderer.nExperts = info.n_experts;
    moeRenderer.topK = info.moe_top_k;
    moeRenderer.moeLayers = info.moe_layers || [];
    if (state.source !== "sae") {
      neuronDimsLabel.textContent = `${info.n_layers}L × ${(info.mlp_dim || 0).toLocaleString()}V · HOLOGRAM`;
    }

    if (isInitialOrSwitch) {
      configurePresetsForModel(true, true, false);
      state.maxTps = 24;
      if (speedSelect) speedSelect.value = "24";
      neuronRenderer.trail = 0.65;
      moeRenderer.trail = 0.65;
      const trailEl = $("trail-slider");
      if (trailEl) trailEl.value = "0.65";

      setSource("mlp", false);
      setViewMode("3d");
      setAutoOrbit(true);
    }
  } else if (state.isMoE) {
    const sharedTag = info.has_shared_expert ? "+S" : "";
    const shortModel =
      state.isLooped && typeof info.model_id === "string" && info.model_id.includes("/")
        ? info.model_id.split("/").pop()
        : info.model_id;
    modelBadge.textContent =
      `${shortModel} · ${depthBadge} · ${info.n_experts}E (Top-${info.moe_top_k}${sharedTag}) · ${info.n_heads}H · ${info.device.toUpperCase()}`;
    modelBadge.title = `${info.model_id} — click Models to switch`;
    statNeuronsLabel.textContent = "ACTIVE EXPERTS";
    statNeurons.textContent = `Top-${info.moe_top_k} / ${info.n_experts}E`;
    metricMoeRouting.classList.remove("hidden");

    btnSourceExperts.classList.remove("hidden");
    btnSourceExperts.textContent = "MoE Experts";
    btnSourceMlp.textContent = "MoE MLP";

    moeRenderer.nLayers = info.n_layers;
    moeRenderer.nExperts = info.n_experts;
    moeRenderer.topK = info.moe_top_k;
    moeRenderer.moeLayers = info.moe_layers || [];
    if (state.source !== "sae") {
      neuronDimsLabel.textContent = `${info.n_layers}${depthUnit} × ${info.n_experts}E · Top-${info.moe_top_k}`;
    }

    if (isModelSwitch) {
      setAutoOrbit(false);
      setViewMode("2d");
    }
    if (isInitialOrSwitch) {
      configurePresetsForModel(true, false, state.isLooped);
      setSource("experts", false);
    }
  } else {
    const totalN = (info.total_mlp_neurons || info.n_layers * info.mlp_dim || 0).toLocaleString();
    const shortModel =
      state.isLooped && typeof info.model_id === "string" && info.model_id.includes("/")
        ? info.model_id.split("/").pop()
        : info.model_id;
    modelBadge.textContent = `${shortModel} · ${depthBadge} · ${info.n_heads}H · ${info.device.toUpperCase()}`;
    modelBadge.title = `${info.model_id} — click Models to switch`;
    statNeuronsLabel.textContent = "NEURONS LIVE";
    statNeurons.textContent = totalN;
    metricMoeRouting.classList.add("hidden");

    btnSourceExperts.classList.add("hidden");
    btnSourceMlp.textContent = "MLP SwiGLU";
    if (state.source !== "sae") {
      neuronDimsLabel.textContent = `${info.n_layers}${depthUnit} × ${(info.mlp_dim || 0).toLocaleString()}N`;
    }

    if (isModelSwitch) {
      setAutoOrbit(false);
      setViewMode("2d");
      configurePresetsForModel(false, false, state.isLooped);
    }
    if (isInitialOrSwitch) {
      if (state.isLooped && !isModelSwitch) {
        configurePresetsForModel(false, false, true);
      }
      setSource("mlp", false);
    }
  }

  if (!needsStructureRebuild) {
    syncPrimaryCanvasVisibility();
    if (state.source === "sae") {
      const curFrame =
        state.viewIndex >= 0 && state.viewIndex < state.frames.length
          ? state.frames[state.viewIndex]
          : null;
      renderSAEInspector(curFrame);
      saeRenderer.render();
    }
    return;
  }

  // Populate layer dropdown
  attnLayerSelect.innerHTML = '<option value="-1">All (Mean)</option>';
  for (let l = 0; l < info.n_layers; l++) {
    const opt = document.createElement("option");
    opt.value = String(l);
    opt.textContent = formatLayerLabel(l);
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

  // Build per-layer rail inside zoomable track (aligned 1:1 with matrix rows even at 48+ visits)
  layerRailTrack.innerHTML = "";
  const isDenseRail = info.n_layers >= 40;
  layerRail.classList.toggle("dense-layers", isDenseRail);
  layerRail.classList.toggle("loop-rail", state.isLooped);
  const loopBoundSet = new Set(
    state.isLooped && state.loopInfo && Array.isArray(state.loopInfo.pass_boundaries)
      ? state.loopInfo.pass_boundaries
      : []
  );
  const loopStart = state.isLooped && state.loopInfo ? Number(state.loopInfo.loop_start ?? 0) : 0;
  const railStride = state.isLooped && info.n_layers >= 44 ? 4 : 2;
  const frag = document.createDocumentFragment();
  for (let l = 0; l < info.n_layers; l++) {
    const btn = document.createElement("button");
    btn.type = "button";
    const isBound = loopBoundSet.has(l);
    const entry = state.isLooped ? getVisitMeta(l) : null;
    let hideNum = false;
    if (isDenseRail) {
      if (state.isLooped) {
        const nearBound =
          !isBound &&
          (l === 1 ||
            l === info.n_layers - 2 ||
            loopBoundSet.has(l + 1) ||
            loopBoundSet.has(l + 2) ||
            loopBoundSet.has(l - 1) ||
            loopBoundSet.has(l - 2));
        if (isBound || l === 0 || l === info.n_layers - 1) {
          hideNum = false;
        } else if (nearBound) {
          hideNum = true;
        } else if (entry && entry.phase === "loop") {
          hideNum = (entry.physical_layer - loopStart) % railStride !== 0;
        } else {
          hideNum = l % railStride !== 0;
        }
      } else {
        hideNum = l !== 0 && l !== info.n_layers - 1 && l % railStride !== 0;
      }
    }
    const classes = ["layer-row-bar"];
    if (hideNum) classes.push("dense-hide-num");
    if (state.isLooped) {
      if (entry) {
        if (entry.phase === "pre") classes.push("loop-phase-pre");
        else if (entry.phase === "post") classes.push("loop-phase-post");
        else classes.push(`loop-pass-${(entry.pass_idx ?? 0) % 4}`);
      }
      if (isBound) classes.push("loop-boundary");
    }
    btn.className = classes.join(" ");
    btn.dataset.layer = String(l);
    const fillCls = state.isMoE ? "layer-energy-fill moe-fill" : "layer-energy-fill";
    const labelTxt = state.isLooped ? formatLayerLabel(l, true) : String(l).padStart(2, "0");
    btn.innerHTML = `<span>${labelTxt}</span><span class="${fillCls}" style="width:12%"></span>`;
    btn.addEventListener("click", () => {
      setSelectedLayer(state.selectedLayer === l ? -1 : l);
    });
    if (state.isLooped) {
      btn.addEventListener("mouseenter", () => {
        syncRailSiblingHighlights(l);
      });
      btn.addEventListener("mouseleave", () => {
        syncRailSiblingHighlights(-1);
      });
    }
    frag.appendChild(btn);
  }
  layerRailTrack.appendChild(frag);
  if (state.isLooped) {
    renderLoopInspector(null);
  }
  if (isDepthChange) {
    syncPrimaryCanvasVisibility();
  }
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
  syncRailSiblingHighlights(-1);
  neuronRenderer.render();
  moeRenderer.render();
  lensRenderer.render();
  attnRenderer.refresh();
  updateAttnScopeLabel();
  syncSteeringUI();
  neuronHud.textContent = defaultHudText();

  if (state.viewIndex >= 0 && state.frames[state.viewIndex]) {
    const curFrame = state.frames[state.viewIndex];
    renderLogits(curFrame);
    if (state.isLooped) {
      renderLoopInspector(curFrame);
    }
    if (state.isMoE && state.source !== "sae") {
      renderMoEInspector(curFrame);
    }
  }
}

function computePinnedExpertHits(pinned) {
  const hits = new Set();
  if (!pinned) return hits;
  const expert = pinned.expert;
  const visits = resolvePinnedVisits(pinned);
  for (const f of state.frames) {
    const moe = f.meta && f.meta.moe;
    if (!moe || !moe.topk_indices) continue;
    for (const v of visits) {
      if (!isMoELayer(moe, v)) continue;
      const row = moe.topk_indices[v];
      if (row && row.length && row.includes(expert)) {
        hits.add(f.meta.token_index);
        break;
      }
    }
  }
  return hits;
}

function formatPinnedExpertTag(pinned) {
  if (!pinned) return "";
  const visits = resolvePinnedVisits(pinned);
  if (state.isLooped && visits.length > 1) {
    const entry = getVisitMeta(pinned.layer);
    const phys = entry ? entry.physical_layer : pinned.layer;
    return `L${String(phys).padStart(2, "0")}·AllP·E${String(pinned.expert).padStart(3, "0")}`;
  }
  return `${formatLayerLabel(pinned.layer)}·E${String(pinned.expert).padStart(3, "0")}`;
}

function setPinnedExpert(pinned, syncLayer = false) {
  let normalized = null;
  if (pinned) {
    const siblings = state.isLooped ? getSiblingVisits(pinned.layer) : [pinned.layer];
    const hasSiblings = state.isLooped && siblings.length > 1;
    const visits = hasSiblings && state.pinScope === "physical" ? siblings : [pinned.layer];
    normalized = { layer: pinned.layer, expert: pinned.expert, visits };
  }
  state.pinnedExpert = normalized;
  moeRenderer.pinnedExpert = normalized;
  if (normalized) {
    state.pinnedSaeFeature = null;
    saeRenderer.pinnedFeature = null;
  }
  state.pinnedTokenSet = computePinnedExpertHits(normalized);

  if (normalized) {
    const total = Math.max(1, state.frames.length);
    const count = state.pinnedTokenSet.size;
    const pct = ((100.0 * count) / total).toFixed(0);
    const tag = formatPinnedExpertTag(normalized);
    pinnedExpertLabel.textContent = `${tag} · ${count}/${total} tok (${pct}%)`;
    pinnedExpertBar.classList.remove("hidden");
    if (btnPinScope) {
      const hasSiblings = state.isLooped && getSiblingVisits(normalized.layer).length > 1;
      btnPinScope.classList.toggle("hidden", !hasSiblings);
      btnPinScope.textContent = state.pinScope === "physical" ? "All Passes" : "This Visit";
      btnPinScope.title =
        state.pinScope === "physical"
          ? "Pinned physical layer across all loop passes — click to pin only this pass visit"
          : "Pinned this pass visit only — click to pin physical layer across all passes";
    }
    transcriptHint.textContent = `Highlighted: ${tag} (${count} hits)`;
    if (syncLayer) {
      setSelectedLayer(normalized.layer);
    }
  } else if (state.pinnedSaeFeature === null) {
    pinnedExpertBar.classList.add("hidden");
    if (btnPinScope) btnPinScope.classList.add("hidden");
    transcriptHint.textContent = "Click any token to inspect";
  }

  attnRenderer.setHighlightedTokens(state.pinnedTokenSet);
  moeRenderer.render();
  if (state.viewIndex >= 0 && state.frames[state.viewIndex]) {
    const curFrame = state.frames[state.viewIndex];
    renderTranscript(curFrame.meta.token_index);
    if (state.isMoE && state.source !== "sae") renderMoEInspector(curFrame);
  }
}

function resolveSaeLabel(featureId, fallbackLabel = "") {
  const cached = state.saeLabelMap.get(Number(featureId));
  if (cached && cached.label) return cached.label;
  if (fallbackLabel) return fallbackLabel;
  return `Feature #${featureId}`;
}

function resolveSaeUrl(featureId, fallbackUrl = "") {
  const cached = state.saeLabelMap.get(Number(featureId));
  if (cached && cached.url) return cached.url;
  return fallbackUrl || "";
}

function computePinnedSaeHits(featureId) {
  const hits = new Set();
  if (featureId === null || featureId === undefined) return hits;
  const fid = Number(featureId);
  for (const f of state.frames) {
    const sae = f.meta && f.meta.sae;
    if (!sae || !Array.isArray(sae.top_features)) continue;
    for (const item of sae.top_features) {
      if (Number(item.id) === fid) {
        hits.add(f.meta.token_index);
        break;
      }
    }
  }
  return hits;
}

function setPinnedSaeFeature(featureId, label = "") {
  const nextId = featureId === null || featureId === undefined ? null : Number(featureId);
  state.pinnedSaeFeature = nextId;
  saeRenderer.pinnedFeature = nextId;
  if (nextId !== null) {
    state.pinnedExpert = null;
    moeRenderer.pinnedExpert = null;
  }
  state.pinnedTokenSet = computePinnedSaeHits(nextId);

  if (nextId !== null) {
    const total = Math.max(1, state.frames.length);
    const count = state.pinnedTokenSet.size;
    const pct = Math.round((100.0 * count) / total);
    const shortLbl = resolveSaeLabel(nextId, label).slice(0, 30);
    pinnedExpertLabel.textContent = `SAE #${nextId} (${shortLbl}) · ${count}/${total} tok (${pct}%)`;
    pinnedExpertBar.classList.remove("hidden");
    if (btnPinScope) btnPinScope.classList.add("hidden");
    transcriptHint.textContent = `Highlighted: SAE #${nextId} (${count} hits)`;
  } else if (!state.pinnedExpert) {
    pinnedExpertBar.classList.add("hidden");
    if (btnPinScope) btnPinScope.classList.add("hidden");
    transcriptHint.textContent = "Click any token to inspect";
  }

  attnRenderer.setHighlightedTokens(state.pinnedTokenSet);
  saeRenderer.render();
  if (state.viewIndex >= 0 && state.frames[state.viewIndex]) {
    const curFrame = state.frames[state.viewIndex];
    renderTranscript(curFrame.meta.token_index);
    if (state.source === "sae") renderSAEInspector(curFrame);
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
  const lStr =
    state.selectedLayer >= 0
      ? `${state.isLooped ? "Visit" : "Layer"} ${formatLayerLabel(state.selectedLayer)}`
      : state.isLooped
        ? "All Visits"
        : "All Layers";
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
  const loopGate = m.loop && Array.isArray(m.loop.visit_gate_open) ? m.loop.visit_gate_open : null;
  const gateNote = (i) =>
    loopGate && loopGate[i] !== undefined && loopGate[i] > 0.001
      ? `, Gate=${Number(loopGate[i]).toFixed(2)}`
      : "";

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
        `${formatLayerLabel(i)}: Top-1="${top1}" (${top1P}), Target rank #${tRanks[i] ?? "?"} (${(pTgt * 100).toFixed(1)}%), H=${(ents[i] ?? 0).toFixed(2)}${gateNote(i)}`;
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
        bars[i].title = `${formatLayerLabel(i)}: Dense MLP (no MoE routing)`;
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
      bars[i].title = `${formatLayerLabel(i)}: Entropy=${hVal.toFixed(2)}, Drift=${Math.round(tVal * 100)}%, Top-1=${topE} (${topW})${gateNote(i)}`;
    }
    return;
  }

  const saeLayer = state.source === "sae" && m.sae ? Number(m.sae.layer) : -1;
  const layerStats = m.layer_stats;
  if (!layerStats || !layerStats.length) return;
  let maxL2 = 1e-4;
  for (const s of layerStats) {
    if (s.l2 > maxL2) maxL2 = s.l2;
  }
  for (let i = 0; i < Math.min(bars.length, layerStats.length); i++) {
    bars[i].classList.remove("dense-layer");
    bars[i].classList.toggle("crystallize-mark", saeLayer >= 0 && i === saeLayer);
    const fill = bars[i].querySelector(".layer-energy-fill");
    if (fill) {
      fill.classList.remove("moe-fill");
      fill.classList.toggle("lens-fill", saeLayer >= 0 && i === saeLayer);
      const pct = Math.max(6, Math.round((layerStats[i].l2 / maxL2) * 100));
      fill.style.width = `${pct}%`;
    }
    const saeNote = saeLayer >= 0 && i === saeLayer ? " · [SAE HOOKED]" : "";
    bars[i].title = `${formatLayerLabel(i)}: L2=${layerStats[i].l2}, peak=${layerStats[i].peak}, active=${layerStats[i].active_pct}%${gateNote(i)}${saeNote}`;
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
    const selTag = formatLayerLabel(selL);
    logitsPanelTitle.textContent = `${selTag} LOGIT LENS`;
    logitsLensPill.textContent = `${selTag} · Show Final`;
    logitsLensPill.classList.remove("hidden");
    logitsLensPill.classList.add("layer-active");
    logitsHint.textContent = `Rank #${lens.target_ranks[selL]}`;
  } else {
    logitsPanelTitle.textContent = "NEXT-TOKEN PROBS";
    logitsLensPill.classList.remove("layer-active");
    if (lens) {
      const cL = lens.crystallize_layer ?? (lens.target_probs ? lens.target_probs.length - 1 : 0);
      logitsLensPill.textContent = hasLayerLens
        ? `Final · Show ${formatLayerLabel(selL)}`
        : `★ Lock ${formatLayerLabel(cL)}`;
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
      lensSparklineMeta.textContent = `${formatLayerLabel(selL)} #${lens.target_ranks[selL]} (${pL}%) · ★ ${formatLayerLabel(cL)}`;
    } else {
      const pFinal = Math.round((lens.target_probs[lens.target_probs.length - 1] || 0) * 100);
      lensSparklineMeta.textContent = `"${tgtLabel}" · ★ ${formatLayerLabel(cL)} (${pFinal}%)`;
    }
    drawLensSparkline(lensSparkline, lens, selL, state.isLooped ? state.loopInfo : null);
  } else {
    lensSparklineWrap.classList.add("hidden");
  }
}

function renderLoopInspector(frame) {
  if (!panelLoopDynamics || !loopPassesList) return;
  if (!state.isLooped) {
    panelLoopDynamics.classList.add("hidden");
    return;
  }
  panelLoopDynamics.classList.remove("hidden");

  const loop = frame && frame.meta && frame.meta.loop ? frame.meta.loop : null;
  if (!loop) {
    loopPassesList.innerHTML =
      '<div class="placeholder-note" style="padding:4px 2px;">Press <strong>Generate</strong> to inspect pass-by-pass Coda Lens &amp; message gates.</div>';
    return;
  }

  const numPasses = Number(loop.num_passes || state.loopPasses || 1);
  const frameMode = loop.coda_lens_mode || state.codaLensMode;
  if (loopPanelHint) {
    const modeTag =
      frameMode !== state.codaLensMode
        ? `${codaModeDisplayLabel(frameMode)} → ${codaModeDisplayLabel(state.codaLensMode)}`
        : `${numPasses}P · ${codaModeDisplayLabel(frameMode)}`;
    loopPanelHint.textContent = modeTag;
  }

  const codaList = Array.isArray(loop.coda_lens) ? loop.coda_lens : [];
  const turnovers = Array.isArray(loop.pass_expert_turnover) ? loop.pass_expert_turnover : [];
  const cosines = Array.isArray(loop.pass_residual_cosine) ? loop.pass_residual_cosine : [];
  const gates = Array.isArray(loop.pass_gate_open) ? loop.pass_gate_open : [];
  const forgets = Array.isArray(loop.pass_forget_mean) ? loop.pass_forget_mean : [];
  const endVisits =
    state.loopInfo && Array.isArray(state.loopInfo.pass_end_visits)
      ? state.loopInfo.pass_end_visits
      : [];

  loopPassesList.innerHTML = "";
  const frag = document.createDocumentFragment();
  for (let p = 0; p < numPasses; p++) {
    const coda = codaList.find((c) => Number(c.pass_idx) === p) || codaList[p] || null;
    const prevCoda = p > 0 ? codaList.find((c) => Number(c.pass_idx) === p - 1) || codaList[p - 1] || null : null;
    const visitEnd =
      coda && typeof coda.visit === "number"
        ? coda.visit
        : endVisits[p] !== undefined
          ? endVisits[p]
          : -1;
    const turnover = Number(turnovers[p] ?? 0);
    const cosine = Number(cosines[p] ?? 1.0);
    const gateOpen = Number(gates[p] ?? 0);
    const forgetMean = Number(forgets[p] ?? 0);

    const topTokRaw = coda && Array.isArray(coda.top_tokens) && coda.top_tokens.length ? coda.top_tokens[0] : null;
    const topTok = topTokRaw !== null ? formatLensToken(topTokRaw) : "—";
    const topProb = coda && Array.isArray(coda.top_probs) && coda.top_probs.length ? Number(coda.top_probs[0] || 0) : 0;
    const isLocked = Boolean(coda && coda.target_rank === 1);
    const flipped = Boolean(
      prevCoda &&
        coda &&
        Array.isArray(prevCoda.top_ids) &&
        Array.isArray(coda.top_ids) &&
        prevCoda.top_ids.length > 0 &&
        coda.top_ids.length > 0 &&
        prevCoda.top_ids[0] !== coda.top_ids[0]
    );

    const card = document.createElement("button");
    card.type = "button";
    const isSelected = visitEnd >= 0 && state.selectedLayer === visitEnd;
    card.className = `loop-pass-card pass-${p % 4}${isSelected ? " selected" : ""}`;
    card.dataset.passIdx = String(p);
    if (visitEnd >= 0) card.dataset.visit = String(visitEnd);

    const endTag = visitEnd >= 0 ? ` · ${formatLayerLabel(visitEnd)}` : "";
    const turnPct = Math.max(0, Math.min(100, Math.round(turnover * 100)));
    const cosPct = Math.max(0, Math.min(100, Math.round(Math.max(0, cosine) * 100)));
    const gatePct = Math.max(0, Math.min(100, Math.round(gateOpen * 100)));
    const flipHtml = flipped ? '<span class="loop-coda-flip" title="Top-1 shifted from prior pass">→</span>' : "";
    const tokCls = isLocked ? "loop-coda-tok locked" : "loop-coda-tok";

    card.innerHTML = `
      <div class="loop-pass-top">
        <span class="loop-pass-badge">P${p + 1}${escapeHtml(endTag)}</span>
        <span class="loop-coda-pred">
          ${flipHtml}<span class="${tokCls}"></span>
          <span class="loop-coda-prob">${Math.round(topProb * 100)}%</span>
        </span>
      </div>
      <div class="loop-pass-metrics">
        <div class="loop-metric-cell">
          <div class="loop-metric-head"><span>MoE Δ</span><strong>${p === 0 ? "base" : `${turnPct}%`}</strong></div>
          <div class="loop-mini-track"><div class="loop-mini-fill turn" style="width:${p === 0 ? 0 : turnPct}%"></div></div>
        </div>
        <div class="loop-metric-cell">
          <div class="loop-metric-head"><span>Cos</span><strong>${p === 0 ? "1.00" : cosine.toFixed(2)}</strong></div>
          <div class="loop-mini-track"><div class="loop-mini-fill cos" style="width:${p === 0 ? 100 : cosPct}%"></div></div>
        </div>
        <div class="loop-metric-cell">
          <div class="loop-metric-head"><span>Gate</span><strong>${p === 0 ? "off" : gateOpen.toFixed(2)}</strong></div>
          <div class="loop-mini-track"><div class="loop-mini-fill gate" style="width:${p === 0 ? 0 : gatePct}%"></div></div>
        </div>
      </div>
    `;
    const tokEl = card.querySelector(".loop-coda-tok");
    if (tokEl) tokEl.textContent = topTok;
    card.title =
      `Pass ${p + 1} (${visitEnd >= 0 ? formatLayerLabel(visitEnd) : "?"}) · ` +
      `Coda (${coda && coda.mode ? coda.mode : frameMode}): Top-1 "${topTok}" (${(topProb * 100).toFixed(1)}%), ` +
      `Target #${coda && coda.target_rank ? coda.target_rank : "?"}, Forget=${forgetMean.toFixed(2)} — click to solo`;

    card.addEventListener("click", () => {
      if (visitEnd >= 0) {
        setSelectedLayer(state.selectedLayer === visitEnd ? -1 : visitEnd);
      }
    });
    frag.appendChild(card);
  }
  loopPassesList.appendChild(frag);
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
      <span class="spike-id">${escapeHtml(formatLayerLabel(item.layer))} · N${item.neuron}</span>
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
    const selTag = formatLayerLabel(selLayer, false, false);
    moeEntropyVal.textContent = `Dense (${selTag})`;
    moeEntropyBar.style.width = "0%";
    moeTurnoverVal.textContent = "—";
    moeTurnoverBar.style.width = "0%";
    statMoe.textContent = `${selTag} · Dense MLP`;
  } else {
    const ent =
      selLayer >= 0 && moe.layer_entropy && moe.layer_entropy[selLayer] !== undefined
        ? moe.layer_entropy[selLayer]
        : moe.mean_entropy ?? 0;
    const turn =
      selLayer >= 0 && moe.layer_turnover && moe.layer_turnover[selLayer] !== undefined
        ? moe.layer_turnover[selLayer]
        : moe.mean_turnover ?? 0;

    moeEntropyVal.textContent = `${ent.toFixed(2)}${selLayer >= 0 ? ` (${formatLayerLabel(selLayer, false, false)})` : ""}`;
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
      note.textContent = `${formatLayerLabel(targetL)} is a dense MLP layer (no MoE routing).`;
      spikesList.appendChild(note);
      return;
    }

    const ids = (moe.topk_indices && moe.topk_indices[targetL]) || [];
    const ws = (moe.topk_weights && moe.topk_weights[targetL]) || [];
    if (!ids.length) {
      const note = document.createElement("div");
      note.className = "placeholder-note";
      note.style.padding = "8px 4px";
      note.textContent = `No routed experts recorded for ${formatLayerLabel(targetL)}.`;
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
        state.pinnedExpert.expert === e &&
        resolvePinnedVisits(state.pinnedExpert).includes(targetL);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `expert-row${isPinned ? " pinned" : ""}`;
      const barPct = Math.max(4, Math.min(100, Math.round((w / maxW) * 100)));
      const formattedW = formatMoEWeight(w, moe, ws);
      btn.innerHTML = `
        <span class="spike-id">${escapeHtml(formatLayerLabel(targetL))}·E${String(e).padStart(3, "0")}</span>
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
      state.pinnedExpert.expert === item.expert &&
      resolvePinnedVisits(state.pinnedExpert).includes(item.layer);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `expert-row${isPinned ? " pinned" : ""}`;
    const barPct = Math.max(5, Math.min(100, Math.round((item.pct / maxPct) * 100)));
    const lTag = formatLayerLabel(item.layer);
    btn.innerHTML = `
      <span class="spike-id">${escapeHtml(lTag)}·E${String(item.expert).padStart(3, "0")}</span>
      <div class="expert-bar-bg"><div class="expert-bar-fill" style="width:${barPct}%"></div></div>
      <span class="expert-val">${item.count}× (${Math.round(item.pct)}%)</span>
    `;
    btn.title = `Click to highlight every token routed through ${lTag} Expert ${item.expert}`;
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
    if (tok.includes("<think>") || tok.includes("<|content_thinking|>")) inThink = true;
    const isSpecial = /^<\|[^|]+\|>$/.test(tok.trim());
    if (tok.includes("<|content_text|>") || tok.includes("<|end_message|>")) inThink = false;
    const span = document.createElement("span");
    const isHit = state.pinnedTokenSet.has(i);
    span.className =
      `tx-tok${i === activeTokenIndex ? " active" : ""}` +
      `${isSpecial ? " tx-special" : inThink ? " tx-think" : ""}` +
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

function syncSaeSteerStrip() {
  if (!saeSteerStrip || !saeSteerLabel) return;
  const count = state.saeSteerMap.size;
  saeSteerStrip.classList.toggle("hidden", count === 0);
  if (count > 0) {
    const parts = [];
    for (const [fid, entry] of state.saeSteerMap.entries()) {
      const sym = entry.mode === "boost" ? "+" : entry.mode === "suppress" ? "−" : "0";
      parts.push(`${sym}#${fid}`);
      if (parts.length >= 3) break;
    }
    const more = count > 3 ? ` +${count - 3}` : "";
    saeSteerLabel.textContent = `SAE Steer (${count}): ${parts.join(", ")}${more}`;
  }
  if (state.source === "sae" && state.viewIndex >= 0 && state.frames[state.viewIndex]) {
    const sae = state.frames[state.viewIndex].meta && state.frames[state.viewIndex].meta.sae;
    if (sae) {
      const fvePct = typeof sae.fve === "number" ? `${(sae.fve * 100).toFixed(1)}%` : "—";
      const steerCue = count > 0 ? ` · STEERED (${count}F)` : "";
      neuronDimsLabel.textContent =
        `L${String(sae.layer).padStart(2, "0")} · ${(sae.d_sae || 0).toLocaleString()}F · L0=${sae.l0 ?? 0} · FVE ${fvePct}${steerCue}`;
    }
  }
}

function renderSAEInspector(frame) {
  const m = frame && frame.meta ? frame.meta : null;
  const sae = m && m.sae ? m.sae : null;
  syncSaeSteerStrip();

  if (!sae) {
    if (saeL0Val) saeL0Val.textContent = "—";
    if (saeL0Bar) saeL0Bar.style.width = "0%";
    if (saeFveVal) saeFveVal.textContent = "—";
    if (saeFveBar) saeFveBar.style.width = "0%";
    spikesList.innerHTML = "";
    const note = document.createElement("div");
    note.className = "placeholder-note";
    note.style.padding = "10px 6px";
    if (state.hasSae && state.saeInfo) {
      note.innerHTML = `SAE <strong>${escapeHtml(state.saeInfo.sae_id)}</strong> (L${state.saeInfo.layer}) is attached. Press <strong>Generate</strong> to inspect live concepts.`;
    } else {
      note.innerHTML =
        'No Sparse Autoencoder attached. Click <strong>SAE ▾</strong> in the top bar to attach Gemma Scope 2, Gemma Scope, or a Toy SAE.';
    }
    spikesList.appendChild(note);
    return;
  }

  const l0 = Number(sae.l0 ?? 0);
  const fve = Number(sae.fve ?? 0);
  if (saeL0Val) saeL0Val.textContent = `${l0} / ${(sae.d_sae || 0).toLocaleString()}`;
  if (saeL0Bar) saeL0Bar.style.width = `${Math.max(4, Math.min(100, Math.round((l0 / 160) * 100)))}%`;
  if (saeFveVal) saeFveVal.textContent = `${(fve * 100).toFixed(1)}%`;
  if (saeFveBar) saeFveBar.style.width = `${Math.max(0, Math.min(100, Math.round(fve * 100)))}%`;

  const feats = Array.isArray(sae.top_features) ? sae.top_features : [];
  spikesList.innerHTML = "";
  if (!feats.length) {
    const note = document.createElement("div");
    note.className = "placeholder-note";
    note.style.padding = "8px 6px";
    note.textContent = "No active SAE concepts above threshold for this token.";
    spikesList.appendChild(note);
    return;
  }

  const frag = document.createDocumentFragment();
  for (const item of feats.slice(0, 12)) {
    const fid = Number(item.id);
    const label = resolveSaeLabel(fid, item.label || "");
    const npUrl = resolveSaeUrl(fid, item.url || "");
    const isPinned = state.pinnedSaeFeature === fid;
    const steer = state.saeSteerMap.get(fid);

    const row = document.createElement("div");
    row.className = `sae-concept-row${isPinned ? " pinned" : ""}`;
    row.dataset.featureId = String(fid);

    const topDiv = document.createElement("div");
    topDiv.className = "sae-concept-top";
    topDiv.innerHTML = `
      <span class="sae-concept-id">#${fid}</span>
      <span class="sae-concept-val">${Number(item.act || 0).toFixed(2)}</span>
    `;
    topDiv.title = "Click to pin this concept across LIVE OUTPUT and Attention Arcs";
    topDiv.style.cursor = "pointer";
    topDiv.addEventListener("click", () => {
      if (state.pinnedSaeFeature === fid) {
        setPinnedSaeFeature(null);
      } else {
        setPinnedSaeFeature(fid, label);
      }
    });

    const lblDiv = document.createElement("div");
    lblDiv.className = "sae-concept-label";
    lblDiv.textContent = label;
    lblDiv.title = label;
    lblDiv.style.cursor = "pointer";
    lblDiv.addEventListener("click", () => {
      if (state.pinnedSaeFeature === fid) {
        setPinnedSaeFeature(null);
      } else {
        setPinnedSaeFeature(fid, label);
      }
    });

    const actRow = document.createElement("div");
    actRow.className = "sae-concept-actions";

    const mkSteerBtn = (mode, text, cls, title) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = `sae-steer-btn${steer && steer.mode === mode ? ` ${cls}` : ""}`;
      b.textContent = text;
      b.title = title;
      b.addEventListener("click", (e) => {
        e.stopPropagation();
        toggleSaeSteering(fid, mode, label);
      });
      return b;
    };

    actRow.appendChild(mkSteerBtn("boost", "+ Boost", "active-boost", `Inject +${state.saeStrength}·W_dec[f] into the residual stream`));
    actRow.appendChild(mkSteerBtn("suppress", "− Suppress", "active-suppress", `Subtract ${state.saeStrength}·W_dec[f] from the residual stream`));
    actRow.appendChild(mkSteerBtn("ablate", "0 Ablate", "active-ablate", "Clamp this SAE concept to zero on every forward pass"));

    if (npUrl) {
      const link = document.createElement("a");
      link.className = "sae-np-link";
      link.href = npUrl;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = "NP ↗";
      link.title = "Inspect feature explanation & top activations on Neuronpedia";
      link.addEventListener("click", (e) => e.stopPropagation());
      actRow.appendChild(link);
    }

    row.appendChild(topDiv);
    row.appendChild(lblDiv);
    row.appendChild(actRow);
    frag.appendChild(row);
  }
  spikesList.appendChild(frag);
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
        `${formatPinnedExpertTag(state.pinnedExpert)} · ` +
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

  if (state.pinnedSaeFeature !== null) {
    state.pinnedTokenSet = computePinnedSaeHits(state.pinnedSaeFeature);
    const count = state.pinnedTokenSet.size;
    const total = Math.max(1, state.frames.length);
    const shortLbl = resolveSaeLabel(state.pinnedSaeFeature).slice(0, 30);
    pinnedExpertLabel.textContent =
      `SAE #${state.pinnedSaeFeature} (${shortLbl}) · ${count}/${total} tok (${Math.round((100 * count) / total)}%)`;
    attnRenderer.setHighlightedTokens(state.pinnedTokenSet);
  }

  // Format primary header dimensions label honestly from the displayed frame's actual metadata
  const depthUnit = state.isLooped ? "V" : "L";
  if (state.source === "sae") {
    if (m.sae) {
      const fvePct = typeof m.sae.fve === "number" ? `${(m.sae.fve * 100).toFixed(1)}%` : "—";
      const steerCue =
        state.saeSteerMap.size > 0 ? ` · STEERED (${state.saeSteerMap.size}F)` : "";
      neuronDimsLabel.textContent =
        `L${String(m.sae.layer).padStart(2, "0")} · ${(m.sae.d_sae || 0).toLocaleString()}F · L0=${m.sae.l0 ?? 0} · FVE ${fvePct}${steerCue}`;
    } else if (state.saeInfo) {
      neuronDimsLabel.textContent =
        `SAE READY · ${state.saeInfo.sae_id} (L${state.saeInfo.layer})`;
    } else {
      neuronDimsLabel.textContent = "NO SAE ATTACHED · CLICK SAE ▾";
    }
  } else if (state.source === "logit_lens") {
    if (m.logit_lens) {
      const tgt = formatLensToken(m.logit_lens.target_text);
      const cIdx = m.logit_lens.crystallize_layer ?? m.n_layers - 1;
      const modeTag = state.lensDisplay === "grid" ? `${state.frames.length} TOK` : "CASCADE";
      const capturedCoda = (m.loop && m.loop.coda_lens_mode) || m.logit_lens.lens_mode || state.codaLensMode;
      const codaCue =
        state.isLooped || state.hasBlockAttnRes
          ? capturedCoda !== state.codaLensMode
            ? ` · ${codaModeDisplayLabel(capturedCoda).toUpperCase()} → ${codaModeDisplayLabel(state.codaLensMode).toUpperCase()}`
            : ` · ${codaModeDisplayLabel(capturedCoda).toUpperCase()}`
          : "";
      neuronDimsLabel.textContent = `${m.n_layers}${depthUnit} · ${modeTag}${codaCue} · Target "${tgt}" · ★ Lock ${formatLayerLabel(cIdx)}`;
    } else {
      neuronDimsLabel.textContent = `${m.n_layers}${depthUnit} · LOGIT LENS UNAVAILABLE FOR THIS FRAME`;
    }
  } else if (state.isMoE && state.source === "experts" && m.moe) {
    const modeStr = state.moeDisplay === "heatmap" ? "SESSION HEATMAP" : `TOP-${m.moe.top_k} LIVE`;
    const regStr = m.moe.regime ? ` · ${m.moe.regime.toUpperCase()}` : "";
    neuronDimsLabel.textContent = `${m.n_layers}${depthUnit} × ${m.moe.n_experts}E · ${modeStr}${regStr}`;
  } else {
    const nextDiffers = state.source !== capturedSrc || state.normMode !== capturedNorm;
    const pendingCue = nextDiffers
      ? ` · next: ${state.source.toUpperCase()} (${state.normMode})`
      : "";
    const topoCue =
      state.topologyMode === "weights"
        ? " · CORTICAL (WEIGHTS)"
        : state.topologyMode === "coact"
          ? " · CORTICAL (CO-ACT)"
          : "";
    const steerCue =
      m.steering && m.steering.active_count > 0 ? ` · STEERED (${m.steering.active_count}N)` : "";
    const sceneCue = m.art_scene ? ` · ${m.art_scene}` : "";
    neuronDimsLabel.textContent =
      `${m.n_layers}${depthUnit} × ${m.n_neurons.toLocaleString()}N · ${capturedSrc.toUpperCase()} (${capturedNorm})${topoCue}${steerCue}${sceneCue}${pendingCue}`;
  }

  syncSourceAndNormButtons(frame);

  if (!isSameFrame) {
    if (prevFrame === null || neuronConfigChanged) {
      if (state.topologyMode !== "index") {
        applyActiveTopology(capturedSrc);
      }
      if (state.steerMaps[capturedSrc] && state.steerMaps[capturedSrc].size > 0) {
        syncSteeringOverlayToRenderer(capturedSrc);
      }
    }
    neuronRenderer.updateFrame(frame.neurons, m.n_layers, m.n_neurons, {
      clearTrail: clearNeuronTrail,
    });
  }
  state.lastRenderedFrame = frame;

  lensRenderer.setState(state.frames, index);
  saeRenderer.setState(state.frames, index);
  syncLayerRailViewport();
  updateLayerRail(frame);
  attnRenderer.syncTokens(state.allTokens, state.promptTokens.length);
  attnRenderer.setFrame(frame, autoScroll);
  updateAttnScopeLabel();
  renderLogits(frame);
  if (state.isLooped) {
    renderLoopInspector(frame);
  }
  if (state.source === "sae") {
    renderSAEInspector(frame);
  } else if (state.isMoE && m.moe) {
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

function escapeHtml(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function apiHeaders(extra = {}) {
  const headers = { ...extra };
  if (API_TOKEN) {
    headers["X-Neural-Scope-Token"] = API_TOKEN;
  }
  return headers;
}

function setModelModalStatus(text, tone = "loading") {
  if (!modelModalStatus) return;
  if (!text) {
    modelModalStatus.textContent = "";
    modelModalStatus.className = "model-modal-status hidden";
    return;
  }
  modelModalStatus.textContent = text;
  modelModalStatus.className = `model-modal-status ${tone}`;
}

function formatHardwareBadge(hw, proxyInfo = null) {
  let base = "CPU Host";
  if (hw && hw.cuda_available) {
    const name = hw.gpu_name || "CUDA GPU";
    const total = typeof hw.vram_total_gb === "number" ? `${hw.vram_total_gb.toFixed(1)} GB` : "";
    const free = typeof hw.vram_free_gb === "number" ? `${hw.vram_free_gb.toFixed(1)} GB free` : "";
    const vram = free && total ? `${free} / ${total}` : total;
    base = vram ? `${name} · ${vram}` : name;
  } else if (hw && hw.mps_available) {
    base = "Apple Silicon (MPS)";
  }
  if (proxyInfo && proxyInfo.mode === "proxy" && proxyInfo.upstream) {
    return `${base} · Remote (${proxyInfo.upstream})`;
  }
  return base;
}

function renderModelsModal(catalog, proxyInfo = null) {
  if (!catalog || !modelPresetsGrid) return;
  state.modelsCatalog = catalog;
  if (proxyInfo) {
    state.proxyInfo = proxyInfo;
  }
  if (modelHwBadge) {
    modelHwBadge.textContent = formatHardwareBadge(catalog.hardware, proxyInfo || state.proxyInfo || null);
  }
  if (catalog.loading && catalog.loading_target) {
    setModelModalStatus(`Loading ${catalog.loading_target}… (first download may take 1–3 min)`, "loading");
  } else if (catalog.last_error) {
    setModelModalStatus(`Last load error: ${catalog.last_error}`, "error");
  }

  const currentModelId = (state.modelInfo && state.modelInfo.model_id) || "";
  const currentMode = (state.modelInfo && state.modelInfo.mode) || "";
  const switchAllowed = catalog.allow_model_switch !== false;
  const disabled = !switchAllowed || state.modelLoading || Boolean(catalog.loading);

  if (btnLoadCustomModel) btnLoadCustomModel.disabled = disabled;
  if (customModelId) customModelId.disabled = disabled;
  if (!switchAllowed) {
    setModelModalStatus("Runtime model switching is disabled on this server (--no-model-switch).", "error");
  }

  modelPresetsGrid.innerHTML = "";
  const presets = Array.isArray(catalog.presets) ? catalog.presets : [];
  for (const preset of presets) {
    const btn = document.createElement("button");
    btn.type = "button";
    const isActive =
      (preset.mode === "hf" && currentModelId === preset.model_id) ||
      (preset.mode !== "hf" && currentModelId === preset.model_id) ||
      (preset.mode === "art" && currentMode === "art");
    btn.className = isActive ? "model-preset-card active" : "model-preset-card";
    btn.disabled = disabled;
    btn.dataset.presetId = preset.id;

    let fitLabel = preset.vram_gb > 0 ? `~${preset.vram_gb} GB` : "Zero DL";
    let fitCls = "model-fit-pill";
    if (preset.fits_vram === true) {
      fitCls += " fits";
      if (preset.vram_gb > 0) fitLabel = `~${preset.vram_gb} GB · Fits`;
    } else if (preset.fits_vram === false) {
      fitCls += " tight";
      fitLabel = preset.load_in_4bit && !(catalog.hardware && catalog.hardware.cuda_available)
        ? "CUDA 4-bit"
        : `~${preset.vram_gb} GB · Tight`;
    }

    btn.innerHTML = `
      <div class="model-preset-top">
        <span class="model-preset-title">${escapeHtml(preset.label)}</span>
        <span class="${fitCls}">${escapeHtml(fitLabel)}</span>
      </div>
      <span class="model-preset-meta">${escapeHtml(preset.arch)} · ${escapeHtml(preset.tier)}</span>
      <span class="model-preset-id">${escapeHtml(preset.model_id)}</span>
    `;
    btn.addEventListener("click", () => {
      requestModelSwitch({
        mode: preset.mode,
        model_id: preset.model_id,
        dtype: preset.dtype || "auto",
        load_in_4bit: Boolean(preset.load_in_4bit),
        art_scene: preset.art_scene || "torus_knot",
      });
    });
    modelPresetsGrid.appendChild(btn);
  }
}

async function fetchModelsCatalog() {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    sendJson({ type: "list_models" });
    return;
  }
  try {
    const [modelsRes, proxyRes] = await Promise.all([
      fetch("/api/models", { headers: apiHeaders() }),
      fetch("/api/proxy-status").catch(() => null),
    ]);
    if (!modelsRes.ok) {
      setModelModalStatus(`Failed to query /api/models (HTTP ${modelsRes.status})`, "error");
      return;
    }
    const catalog = await modelsRes.json();
    let proxyInfo = null;
    if (proxyRes && proxyRes.ok) {
      try {
        proxyInfo = await proxyRes.json();
      } catch {
        proxyInfo = null;
      }
    }
    renderModelsModal(catalog, proxyInfo);
  } catch (err) {
    setModelModalStatus(`Could not reach backend /api/models: ${err.message || err}`, "error");
  }
}

function openModelModal() {
  if (!modelModalBackdrop) return;
  modelModalBackdrop.classList.remove("hidden");
  if (!state.modelLoading) {
    setModelModalStatus("");
  }
  fetchModelsCatalog();
}

function closeModelModal() {
  if (!modelModalBackdrop) return;
  modelModalBackdrop.classList.add("hidden");
}

async function requestModelSwitch(payload) {
  if (state.modelLoading) return;
  const label = payload.mode === "hf" ? payload.model_id : payload.mode;
  state.modelLoading = true;
  updateTransportButtons();
  setConnStatus("loading", "Loading…");
  setModelModalStatus(`Loading ${label}… (releasing VRAM and initializing weights)`, "loading");
  if (state.modelsCatalog) {
    renderModelsModal({ ...state.modelsCatalog, loading: true, loading_target: label });
  }

  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    sendJson({ type: "load_model", ...payload });
    return;
  }

  try {
    const res = await fetch("/api/models/load", {
      method: "POST",
      headers: apiHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(payload),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail = data.detail || data.message || `HTTP ${res.status}`;
      state.modelLoading = false;
      updateTransportButtons();
      setConnStatus("error", "Load Error");
      setModelModalStatus(`Model load failed: ${detail}`, "error");
      fetchModelsCatalog();
      return;
    }
    state.modelLoading = false;
    updateTransportButtons();
    setConnStatus("connected", "Ready");
    setModelModalStatus(`Loaded ${(data.model && data.model.model_id) || label}`, "ready");
    if (data.model) {
      populateModelSelectors(data.model);
    }
    setTimeout(() => {
      if (!state.modelLoading) closeModelModal();
    }, 350);
  } catch (err) {
    state.modelLoading = false;
    updateTransportButtons();
    setConnStatus("error", "Load Error");
    setModelModalStatus(`Model load request failed: ${err.message || err}`, "error");
  }
}

// ---------------------------------------------------------------------------
// Sparse Autoencoder (SAE) Plug-In Modal & Concept Steering Controllers
// ---------------------------------------------------------------------------

function setSaeModalStatus(text, tone = "loading") {
  if (!saeModalStatus) return;
  if (!text) {
    saeModalStatus.textContent = "";
    saeModalStatus.className = "model-modal-status hidden";
    return;
  }
  saeModalStatus.textContent = text;
  saeModalStatus.className = `model-modal-status ${tone}`;
}

function renderSaeModal(catalog) {
  if (!catalog || !saePresetsGrid) return;
  state.saeCatalog = catalog;
  if (catalog.active_sae) {
    state.hasSae = true;
    state.saeInfo = catalog.active_sae;
    saeRenderer.activeSaeInfo = catalog.active_sae;
  }
  syncSaeBadge();

  if (catalog.loading) {
    setSaeModalStatus("Attaching Sparse Autoencoder…", "loading");
  } else if (catalog.last_error) {
    setSaeModalStatus(`Last SAE error: ${catalog.last_error}`, "error");
  }

  const switchAllowed = catalog.allow_model_switch !== false;
  const disabled = !switchAllowed || state.saeLoading || Boolean(catalog.loading);
  if (btnLoadCustomSae) btnLoadCustomSae.disabled = disabled;
  if (btnUnloadSae) btnUnloadSae.disabled = disabled;
  if (!switchAllowed) {
    setSaeModalStatus("Runtime SAE switching is disabled on this server (--no-model-switch).", "error");
  }

  const active = catalog.active_sae || state.saeInfo || null;
  saePresetsGrid.innerHTML = "";
  const presets = Array.isArray(catalog.presets) ? catalog.presets : [];
  for (const preset of presets) {
    const btn = document.createElement("button");
    btn.type = "button";
    const isActive =
      active !== null &&
      ((preset.source === "toy" && String(active.sae_id || "").startsWith("toy-sae")) ||
        (preset.repo_id &&
          String(active.sae_id || "").includes(preset.repo_id) &&
          Number(active.layer) === Number(preset.layer)));
    btn.className = isActive ? "model-preset-card active" : "model-preset-card";
    btn.disabled = disabled;
    btn.dataset.saePresetId = preset.id;

    let fitLabel = preset.matches_model ? "Match ✓" : "Needs Base";
    let fitCls = preset.matches_model ? "model-fit-pill fits" : "model-fit-pill tight";
    if (preset.source === "toy") {
      fitLabel = "Any Model";
      fitCls = "model-fit-pill fits";
    }
    const sizeNote = preset.size_mb > 0 ? `${preset.size_mb} MB` : "Instant";
    const layerNote = preset.layer >= 0 ? `L${preset.layer}` : "Mid-Layer";

    btn.innerHTML = `
      <div class="model-preset-top">
        <span class="model-preset-title">${escapeHtml(preset.label)}</span>
        <span class="${fitCls}">${escapeHtml(fitLabel)}</span>
      </div>
      <span class="model-preset-meta">${escapeHtml(preset.architecture)} · ${escapeHtml(layerNote)} · ${escapeHtml(sizeNote)}</span>
      <span class="model-preset-id">${escapeHtml(preset.repo_id || "In-memory random orthogonal SAE")}</span>
    `;
    btn.addEventListener("click", () => {
      requestSaeLoad({
        source: preset.source,
        repo_id: preset.repo_id || "",
        filename: preset.filename || "",
        layer: preset.layer,
        hook_target: preset.hook_target || "residual",
        architecture: preset.architecture || "auto",
        d_sae: preset.d_sae || 1024,
        neuronpedia_model: preset.neuronpedia_model || "",
        neuronpedia_source: preset.neuronpedia_source || "",
      });
    });
    saePresetsGrid.appendChild(btn);
  }
}

async function fetchSaeCatalog() {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    sendJson({ type: "list_sae" });
    return;
  }
  try {
    const res = await fetch("/api/sae", { headers: apiHeaders() });
    if (!res.ok) {
      setSaeModalStatus(`Failed to query /api/sae (HTTP ${res.status})`, "error");
      return;
    }
    const catalog = await res.json();
    renderSaeModal(catalog);
  } catch (err) {
    setSaeModalStatus(`Could not reach backend /api/sae: ${err.message || err}`, "error");
  }
}

function openSaeModal() {
  if (!saeModalBackdrop) return;
  saeModalBackdrop.classList.remove("hidden");
  if (!state.saeLoading) {
    setSaeModalStatus("");
  }
  syncSaeBadge();
  fetchSaeCatalog();
}

function closeSaeModal() {
  if (!saeModalBackdrop) return;
  saeModalBackdrop.classList.add("hidden");
}

async function requestSaeLoad(payload) {
  if (state.saeLoading) return;
  const label = payload.repo_id || (payload.source === "toy" ? "Toy SAE" : payload.filename || "SAE");
  state.saeLoading = true;
  setSaeModalStatus(`Attaching ${label}…`, "loading");
  if (state.saeCatalog) {
    renderSaeModal({ ...state.saeCatalog, loading: true });
  }

  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    sendJson({ type: "load_sae", ...payload });
    return;
  }

  try {
    const res = await fetch("/api/sae/load", {
      method: "POST",
      headers: apiHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(payload),
    });
    const data = await res.json().catch(() => ({}));
    state.saeLoading = false;
    if (!res.ok) {
      const detail = data.detail || data.message || `HTTP ${res.status}`;
      setSaeModalStatus(`SAE load failed: ${detail}`, "error");
      fetchSaeCatalog();
      return;
    }
    if (data.model) populateModelSelectors(data.model);
    setSaeModalStatus(`Attached ${(data.sae && data.sae.sae_id) || label}`, "ready");
    setSource("sae", true);
    setTimeout(() => {
      if (!state.saeLoading) closeSaeModal();
    }, 350);
  } catch (err) {
    state.saeLoading = false;
    setSaeModalStatus(`SAE load failed: ${err.message || err}`, "error");
  }
}

async function requestSaeUnload() {
  if (state.saeLoading) return;
  state.saeSteerMap.clear();
  syncSaeSteerStrip();
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    sendJson({ type: "unload_sae" });
    setSaeModalStatus("Detached Sparse Autoencoder.", "ready");
    return;
  }
  try {
    const res = await fetch("/api/sae/unload", {
      method: "POST",
      headers: apiHeaders(),
    });
    const data = await res.json().catch(() => ({}));
    if (res.ok && data.model) {
      populateModelSelectors(data.model);
      setSaeModalStatus("Detached Sparse Autoencoder.", "ready");
      fetchSaeCatalog();
    }
  } catch (err) {
    setSaeModalStatus(`Detach failed: ${err.message || err}`, "error");
  }
}

function toggleSaeSteering(featureId, mode, label = "") {
  const fid = Number(featureId);
  const existing = state.saeSteerMap.get(fid);
  if (existing && existing.mode === mode) {
    state.saeSteerMap.delete(fid);
    sendJson({ type: "steer_sae", op: "remove", feature_id: fid });
  } else {
    const strength = mode === "ablate" ? 0.0 : state.saeStrength;
    state.saeSteerMap.set(fid, { feature_id: fid, mode, strength, label });
    sendJson({ type: "steer_sae", op: "set", feature_id: fid, mode, strength, label });
  }
  syncSaeSteerStrip();
  saeRenderer.render();
  if (state.viewIndex >= 0 && state.frames[state.viewIndex] && state.source === "sae") {
    renderSAEInspector(state.frames[state.viewIndex]);
  }
}

function clearSaeSteering() {
  state.saeSteerMap.clear();
  sendJson({ type: "steer_sae", op: "clear" });
  syncSaeSteerStrip();
  saeRenderer.render();
  if (state.viewIndex >= 0 && state.frames[state.viewIndex] && state.source === "sae") {
    renderSAEInspector(state.frames[state.viewIndex]);
  }
}

function connectWebSocket() {
  if (state.wsHeartbeat) {
    clearInterval(state.wsHeartbeat);
    state.wsHeartbeat = null;
  }
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const qs = API_TOKEN ? `?token=${encodeURIComponent(API_TOKEN)}` : "";
  const ws = new WebSocket(`${proto}//${location.host}/ws${qs}`);
  ws.binaryType = "arraybuffer";
  state.ws = ws;

  ws.onopen = () => {
    setConnStatus(state.modelLoading ? "loading" : "connected", state.modelLoading ? "Loading…" : "Connected");
    state.wsHeartbeat = setInterval(() => {
      sendJson({ type: "ping" });
    }, 25000);
  };

  ws.onclose = () => {
    if (state.wsHeartbeat) {
      clearInterval(state.wsHeartbeat);
      state.wsHeartbeat = null;
    }
    setConnStatus("error", "Disconnected");
    state.streaming = false;
    updateTransportButtons();
    setTimeout(connectWebSocket, 1500);
  };

  ws.onmessage = (evt) => {
    if (evt.data instanceof ArrayBuffer) {
      if (state.stopPending) {
        return;
      }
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
    if (msg.type === "pong") {
      return;
    } else if (msg.type === "models_catalog") {
      renderModelsModal(msg, msg.proxy || null);
    } else if (msg.type === "sae_catalog") {
      renderSaeModal(msg);
    } else if (msg.type === "sae_loading") {
      if (msg.status === "loading") {
        state.saeLoading = true;
        setSaeModalStatus(`Attaching ${msg.sae_id || "SAE"}…`, "loading");
      } else if (msg.status === "ready") {
        state.saeLoading = false;
        if (msg.sae) {
          state.hasSae = true;
          state.saeInfo = msg.sae;
          saeRenderer.activeSaeInfo = msg.sae;
          syncSaeBadge();
        }
        setSaeModalStatus(
          `Attached ${(msg.sae && msg.sae.sae_id) || "SAE"} (L${msg.sae ? msg.sae.layer : "?"})`,
          "ready"
        );
        setSource("sae", true);
        setTimeout(() => {
          if (!state.saeLoading) closeSaeModal();
        }, 350);
      } else if (msg.status === "error") {
        state.saeLoading = false;
        setSaeModalStatus(`SAE load failed: ${msg.message || "unknown error"}`, "error");
        fetchSaeCatalog();
      }
    } else if (msg.type === "sae_labels" && msg.labels) {
      for (const [fidStr, entry] of Object.entries(msg.labels)) {
        const fid = Number(fidStr);
        if (!Number.isNaN(fid) && entry && entry.label) {
          state.saeLabelMap.set(fid, { label: entry.label, url: entry.url || "" });
        }
      }
      saeRenderer.labelMap = state.saeLabelMap;
      if (state.source === "sae") {
        saeRenderer.render();
        if (state.viewIndex >= 0 && state.frames[state.viewIndex]) {
          renderSAEInspector(state.frames[state.viewIndex]);
        }
      }
    } else if (msg.type === "sae_steering_state" && msg.summary) {
      state.saeSteerMap.clear();
      const feats = Array.isArray(msg.summary.entries)
        ? msg.summary.entries
        : Array.isArray(msg.summary.features)
          ? msg.summary.features
          : [];
      for (const item of feats) {
        const fid = Number(item.feature_id);
        if (!Number.isNaN(fid)) {
          state.saeSteerMap.set(fid, item);
        }
      }
      saeRenderer.steeredFeatures = state.saeSteerMap;
      syncSaeSteerStrip();
      if (state.source === "sae") {
        saeRenderer.render();
        if (state.viewIndex >= 0 && state.frames[state.viewIndex]) {
          renderSAEInspector(state.frames[state.viewIndex]);
        }
      }
    } else if (msg.type === "model_info") {
      populateModelSelectors(msg.model);
    } else if (msg.type === "model_loading") {
      if (msg.status === "loading") {
        state.modelLoading = true;
        state.streaming = false;
        state.stopPending = false;
        setConnStatus("loading", "Loading…");
        modelBadge.textContent = `Loading ${msg.model_id || "model"}…`;
        setModelModalStatus(`Loading ${msg.model_id || "model"}…`, "loading");
        updateTransportButtons();
      } else if (msg.status === "ready") {
        state.modelLoading = false;
        setConnStatus("connected", "Ready");
        setModelModalStatus(`Loaded ${msg.model_id || "model"}`, "ready");
        if (msg.hardware && modelHwBadge) {
          modelHwBadge.textContent = formatHardwareBadge(msg.hardware, state.proxyInfo || null);
        }
        updateTransportButtons();
        setTimeout(() => {
          if (!state.modelLoading) closeModelModal();
        }, 350);
      } else if (msg.status === "error") {
        state.modelLoading = false;
        setConnStatus("error", "Load Error");
        setModelModalStatus(`Model load failed: ${msg.message || "unknown error"}`, "error");
        updateTransportButtons();
      }
    } else if (msg.type === "session_start") {
      if (msg.model) {
        const curPasses =
          state.modelInfo && state.modelInfo.loop ? state.modelInfo.loop.loop_num_passes : null;
        const nextPasses = msg.model.loop ? msg.model.loop.loop_num_passes : null;
        if (
          !state.modelInfo ||
          state.modelInfo.n_layers !== msg.model.n_layers ||
          curPasses !== nextPasses
        ) {
          populateModelSelectors(msg.model);
        }
      }
      state.streaming = true;
      state.stopPending = false;
      state.paused = false;
      state.followLive = true;
      btnLive.classList.add("active");
      state.promptTokens = msg.prompt_tokens || [];
      state.allTokens = state.promptTokens.slice();
      state.frames = [];
      state.viewIndex = -1;
      state.lastRenderedFrame = null;
      state.topologies.coact = { mlp: null, residual: null };
      if (state.topologyMode === "coact") {
        state.topologyMode = "index";
        syncTopologyButtons();
        neuronRenderer.setPermutation(null);
      }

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
      saeRenderer.setState([], -1);
      syncLayerRailViewport();
      syncSourceAndNormButtons(null);
      setPinnedExpert(null);
      setPinnedSaeFeature(null);
      if (state.isLooped) {
        renderLoopInspector(null);
      }
      attnRenderer.setPromptTokens(state.promptTokens);
      updateAttnScopeLabel();
      setConnStatus("streaming", "Streaming");
      updateTransportButtons();
    } else if (msg.type === "topology") {
      handleTopologyMessage(msg);
    } else if (msg.type === "topology_status") {
      if (!msg.ok && msg.message) {
        state.topologyNotice = msg.message;
        if (state.topologyMode === msg.mode) {
          state.topologyMode = "index";
          syncTopologyButtons();
          neuronRenderer.setPermutation(null);
        }
        neuronHud.textContent = msg.message;
      }
    } else if (msg.type === "steering_state" && msg.summary) {
      state.steerSummary = msg.summary;
      syncSteeringUI();
    } else if (msg.type === "session_end" || msg.type === "stopped") {
      state.streaming = false;
      state.stopPending = false;
      state.paused = false;
      setConnStatus("connected", "Ready");
      updateTransportButtons();
    } else if (msg.type === "paused") {
      state.paused = Boolean(msg.paused);
      setConnStatus(state.paused ? "connected" : "streaming", state.paused ? "Paused" : "Streaming");
      updateTransportButtons();
    } else if (msg.type === "error") {
      state.streaming = false;
      state.stopPending = false;
      setConnStatus("error", "Error");
      transcriptBody.textContent = `Error: ${msg.message}`;
      updateTransportButtons();
    }
  };
}

function updateTransportButtons() {
  if (btnGenerate) btnGenerate.disabled = state.modelLoading;
  btnStop.disabled = !state.streaming || state.stopPending;
  btnPause.disabled = !state.streaming || state.stopPending;
  btnStep.disabled = !state.streaming || state.stopPending;
  btnPause.textContent = state.paused ? "Resume" : "Pause";
}

function triggerGenerate() {
  if (state.modelLoading) return;
  const prompt = promptInput.value.trim();
  if (!prompt) return;
  state.stopPending = false;
  const payload = {
    type: "generate",
    prompt,
    max_new_tokens: state.isArt ? 320 : 128,
    source: state.source,
    norm_mode: state.normMode,
    logit_lens: state.hasLogitLens,
    coda_lens_mode: state.codaLensMode,
    max_tps: state.maxTps,
  };
  if (state.isLooped && state.loopInfo && state.loopInfo.can_change_passes && state.loopPasses > 0) {
    payload.loop_passes = state.loopPasses;
  }
  sendJson(payload);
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

btnStop.addEventListener("click", () => {
  state.stopPending = true;
  state.streaming = false;
  state.paused = false;
  setConnStatus("connected", "Stopping…");
  updateTransportButtons();
  sendJson({ type: "stop" });
});
btnPause.addEventListener("click", () => sendJson({ type: state.paused ? "resume" : "pause" }));
btnStep.addEventListener("click", () => sendJson({ type: "step" }));

if (loopPassesSelect) {
  loopPassesSelect.addEventListener("change", () => {
    const nextP = Math.max(1, Math.min(8, Number(loopPassesSelect.value) || 3));
    state.loopPasses = nextP;
    if (loopPanelHint && state.modelInfo && state.isLooped) {
      const nPhys = state.modelInfo.n_physical_layers || state.modelInfo.n_layers;
      const curP = (state.loopInfo && state.loopInfo.loop_num_passes) || nextP;
      loopPanelHint.textContent =
        nextP !== curP ? `${curP}P → ${nextP}P (next Gen)` : `${nextP}P · ${nPhys}L`;
    }
  });
}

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
    setViewMode(btn.dataset.viewMode);
  });
});

if (btnAutoOrbit) {
  btnAutoOrbit.addEventListener("click", () => {
    setAutoOrbit(!state.autoOrbit);
  });
}

document.querySelectorAll("[data-source]").forEach((btn) => {
  btn.addEventListener("click", () => {
    setSource(btn.dataset.source, true);
  });
});

document.querySelectorAll("[data-topology]").forEach((btn) => {
  btn.addEventListener("click", () => {
    setTopologyMode(btn.dataset.topology);
  });
});

if (btnBrushToggle) {
  btnBrushToggle.addEventListener("click", () => {
    setBrushEnabled(!state.brushEnabled);
  });
}

if (steerActivePill) {
  steerActivePill.addEventListener("click", () => {
    if (
      state.source === "logit_lens" ||
      state.source === "sae" ||
      (state.isMoE && state.source === "experts")
    ) {
      setSource(getActiveNeuronTarget(), true);
    }
    setBrushEnabled(true);
  });
}

document.querySelectorAll("[data-brush-mode]").forEach((btn) => {
  btn.addEventListener("click", () => {
    setBrushMode(btn.dataset.brushMode);
  });
});

if (brushRadiusSlider) {
  brushRadiusSlider.addEventListener("input", () => {
    const v = Number(brushRadiusSlider.value);
    state.brushRadius = v;
    neuronRenderer.brushRadius = v;
    if (brushRadiusVal) brushRadiusVal.textContent = String(v);
  });
}

if (brushStrengthSlider) {
  brushStrengthSlider.addEventListener("input", () => {
    const v = Number(brushStrengthSlider.value);
    state.brushStrength = v;
    neuronRenderer.brushStrength = v;
    if (brushStrengthVal) brushStrengthVal.textContent = `${v.toFixed(1)}σ`;
  });
}

if (btnClearSteer) {
  btnClearSteer.addEventListener("click", () => {
    clearSteering("all");
  });
}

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

// SAE display mode controls
document.querySelectorAll("[data-sae-display]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-sae-display]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.saeDisplay = btn.dataset.saeDisplay;
    saeRenderer.displayMode = state.saeDisplay;
    syncPrimaryCanvasVisibility();
    if (state.viewIndex >= 0 && state.frames[state.viewIndex]) {
      showFrameAt(state.viewIndex, false);
    } else {
      saeRenderer.render();
    }
  });
});

if (btnClearSaeSteer) {
  btnClearSaeSteer.addEventListener("click", () => {
    clearSaeSteering();
  });
}

if (saeStrengthSlider) {
  saeStrengthSlider.addEventListener("input", () => {
    const v = Number(saeStrengthSlider.value) || 150;
    state.saeStrength = v;
    if (saeStrengthVal) saeStrengthVal.textContent = String(v);
    for (const [fid, entry] of state.saeSteerMap.entries()) {
      if (entry.mode === "boost" || entry.mode === "suppress") {
        entry.strength = v;
        sendJson({
          type: "steer_sae",
          op: "set",
          feature_id: fid,
          mode: entry.mode,
          strength: v,
          label: entry.label || "",
        });
      }
    }
    saeRenderer.render();
  });
}

lensMetricSelect.addEventListener("change", () => {
  state.lensMetric = lensMetricSelect.value;
  lensRenderer.colorMetric = state.lensMetric;
  updateLegend();
  lensRenderer.render();
});

if (codaLensSelect) {
  codaLensSelect.addEventListener("change", () => {
    setCodaLensMode(codaLensSelect.value, true);
  });
}

if (btnLoopCodaMode) {
  btnLoopCodaMode.addEventListener("click", () => {
    const order = ["full_coda", "block_final", "raw"];
    const nextIdx = (order.indexOf(state.codaLensMode) + 1) % order.length;
    setCodaLensMode(order[nextIdx], true);
  });
}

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

if (btnPinScope) {
  btnPinScope.addEventListener("click", () => {
    state.pinScope = state.pinScope === "physical" ? "visit" : "physical";
    if (state.pinnedExpert) {
      setPinnedExpert(
        { layer: state.pinnedExpert.layer, expert: state.pinnedExpert.expert },
        false
      );
    }
  });
}

btnClearExpert.addEventListener("click", () => {
  setPinnedExpert(null);
  setPinnedSaeFeature(null);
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
  setPinnedSaeFeature(null);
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

// Model Switcher modal controls
if (btnModels) {
  btnModels.addEventListener("click", () => {
    openModelModal();
  });
}

if (modelBadge) {
  modelBadge.addEventListener("click", () => {
    openModelModal();
  });
}

if (btnCloseModels) {
  btnCloseModels.addEventListener("click", () => {
    closeModelModal();
  });
}

if (modelModalBackdrop) {
  modelModalBackdrop.addEventListener("click", (e) => {
    if (e.target === modelModalBackdrop) {
      closeModelModal();
    }
  });
}

if (customModelForm) {
  customModelForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const modelId = (customModelId && customModelId.value.trim()) || "";
    if (!modelId) {
      setModelModalStatus("Enter a Hugging Face model ID (e.g. Qwen/Qwen3-4B-Instruct-2507).", "error");
      return;
    }
    requestModelSwitch({
      mode: "hf",
      model_id: modelId,
      dtype: (customModelDtype && customModelDtype.value) || "auto",
      load_in_4bit: Boolean(customModel4bit && customModel4bit.checked),
    });
  });
}

// SAE Plug-In modal controls
if (btnSaeModal) {
  btnSaeModal.addEventListener("click", () => {
    openSaeModal();
  });
}

if (btnCloseSae) {
  btnCloseSae.addEventListener("click", () => {
    closeSaeModal();
  });
}

if (saeModalBackdrop) {
  saeModalBackdrop.addEventListener("click", (e) => {
    if (e.target === saeModalBackdrop) {
      closeSaeModal();
    }
  });
}

if (btnUnloadSae) {
  btnUnloadSae.addEventListener("click", () => {
    requestSaeUnload();
  });
}

if (customSaeForm) {
  customSaeForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const repoVal = (customSaeRepo && customSaeRepo.value.trim()) || "";
    const fileVal = (customSaeFile && customSaeFile.value.trim()) || "";
    const layerRaw = customSaeLayer ? customSaeLayer.value.trim() : "";
    const npModel = (customSaeNpModel && customSaeNpModel.value.trim()) || "";
    const npSource = (customSaeNpSource && customSaeNpSource.value.trim()) || "";

    if (!repoVal && !fileVal) {
      setSaeModalStatus(
        "Enter a Hugging Face SAE repo (e.g. google/gemma-scope-2-1b-it) or local path.",
        "error"
      );
      return;
    }
    const isLocal = repoVal.startsWith("/") || repoVal.startsWith("./") || repoVal.startsWith("~");
    const layer = layerRaw !== "" ? Number(layerRaw) : -1;
    requestSaeLoad({
      source: isLocal ? "local" : "hf",
      repo_id: isLocal ? "" : repoVal,
      filename: isLocal ? repoVal : fileVal,
      layer: Number.isNaN(layer) ? -1 : layer,
      neuronpedia_model: npModel || null,
      neuronpedia_source: npSource || null,
    });
  });
}

// Keyboard shortcuts
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    if (saeModalBackdrop && !saeModalBackdrop.classList.contains("hidden")) {
      closeSaeModal();
      return;
    }
    if (modelModalBackdrop && !modelModalBackdrop.classList.contains("hidden")) {
      closeModelModal();
      return;
    }
  }
  const activeTag = document.activeElement && document.activeElement.tagName;
  if (
    document.activeElement === promptInput ||
    document.activeElement === customModelId ||
    activeTag === "INPUT" ||
    activeTag === "TEXTAREA" ||
    activeTag === "SELECT"
  ) {
    return;
  }
  if (e.key === "m" || e.key === "M") {
    e.preventDefault();
    if (modelModalBackdrop && !modelModalBackdrop.classList.contains("hidden")) {
      closeModelModal();
    } else {
      openModelModal();
    }
    return;
  }
  if (e.key === "s" || e.key === "S") {
    e.preventDefault();
    const nextSrc = state.source === "sae" ? state.prevNonLensSource : "sae";
    setSource(nextSrc, true);
    return;
  }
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
    setPinnedSaeFeature(null);
    setSelectedLayer(-1);
    neuronRenderer.resetView();
    moeRenderer.resetView();
    lensRenderer.resetView();
  } else if ((e.key === "l" || e.key === "L") && state.hasLogitLens) {
    const nextSrc = state.source === "logit_lens" ? state.prevNonLensSource : "logit_lens";
    setSource(nextSrc, true);
  } else if (e.key === "3" && state.source !== "logit_lens" && state.source !== "sae") {
    setViewMode(state.viewMode === "2d" ? "3d" : "2d");
  } else if (
    (e.key === "o" || e.key === "O") &&
    state.viewMode === "3d" &&
    state.source !== "logit_lens" &&
    state.source !== "sae"
  ) {
    setAutoOrbit(!state.autoOrbit);
  } else if ((e.key === "b" || e.key === "B") && state.hasSteering) {
    const showingNeurons =
      state.source !== "logit_lens" &&
      state.source !== "sae" &&
      !(state.isMoE && state.source === "experts");
    if (showingNeurons) {
      setBrushEnabled(!state.brushEnabled);
    }
  }
});

window.addEventListener("resize", () => {
  neuronRenderer.resize();
  moeRenderer.resize();
  lensRenderer.resize();
  saeRenderer.resize();
  attnRenderer.resize();
  if (state.viewIndex >= 0 && state.frames[state.viewIndex]) {
    const lens = state.frames[state.viewIndex].meta.logit_lens;
    if (lens) drawLensSparkline(lensSparkline, lens, state.selectedLayer, state.isLooped ? state.loopInfo : null);
  }
});

connectWebSocket();
