/**
 * Neural Scope Main Application Controller.
 * Connects binary WebSocket telemetry to the WebGL2 Neuron Observatory,
 * HiDPI Attention Arcs, History Ring-Buffer Scrubber, and Live Inspector.
 */

import { AttentionArcRenderer } from "/static/attention_arcs.js";
import { decodeBinaryFrame } from "/static/protocol.js";
import { NeuronWebGLRenderer } from "/static/webgl_neurons.js";

const MAX_HISTORY = 256;

const COLORMAP_GRADIENTS = {
  cyber: "linear-gradient(90deg, #2ee6ff, #0c1018, #ffbe3c)",
  inferno: "linear-gradient(90deg, #090915, #7d1b6e, #fa9823, #fefad8)",
  biolum: "linear-gradient(90deg, #d65cff, #080b10, #29fab7)",
  thermal: "linear-gradient(90deg, #4294ff, #0c1018, #ff4738)",
};

const state = {
  ws: null,
  modelInfo: null,
  streaming: false,
  paused: false,
  followLive: true,
  source: "mlp",
  normMode: "delta",
  maxTps: 12,
  selectedLayer: -1,
  headMode: "mean",
  promptTokens: [],
  allTokens: [],
  frames: [], // Ring buffer of decoded ActivationFrame objects
  viewIndex: -1,
};

// DOM Elements
const $ = (id) => document.getElementById(id);
const modelBadge = $("model-badge");
const statTps = $("stat-tps");
const statMs = $("stat-ms");
const statNeurons = $("stat-neurons");
const statStep = $("stat-step");
const connPill = $("conn-pill");
const connLabel = $("conn-label");
const promptForm = $("prompt-form");
const promptInput = $("prompt-input");
const btnGenerate = $("btn-generate");
const btnStop = $("btn-stop");
const btnPause = $("btn-pause");
const btnStep = $("btn-step");
const speedSelect = $("speed-select");
const scrubber = $("history-scrubber");
const btnLive = $("btn-live");
const neuronDimsLabel = $("neuron-dims-label");
const neuronHud = $("neuron-hud");
const legendBar = $("legend-bar");
const layerRail = $("layer-rail");
const attnScopeLabel = $("attn-scope-label");
const attnLayerSelect = $("attn-layer-select");
const attnHeadSelect = $("attn-head-select");
const hideSinkToggle = $("hide-sink-toggle");
const attnMinSlider = $("attn-min-slider");
const transcriptBody = $("transcript-body");
const logitsList = $("logits-list");
const spikesList = $("spikes-list");

// Renderers
const neuronRenderer = new NeuronWebGLRenderer($("neuron-canvas"), {
  onHover: (info) => {
    if (!info) {
      neuronHud.textContent =
        neuronRenderer.mode === "2d"
          ? `Zoom ${neuronRenderer.zoom.toFixed(1)}× · Scroll to zoom · Drag to pan · Click layer to solo`
          : "Drag to orbit 3D layer stack · Scroll to tilt · Double-click to reset";
      return;
    }
    const sign = info.signed >= 0 ? "+" : "";
    neuronHud.textContent = `L${String(info.layer).padStart(2, "0")} · Neuron #${info.neuron.toLocaleString()} · val ${sign}${info.signed.toFixed(3)} · ${info.zoom.toFixed(1)}×`;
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
    // Jump history scrubber to the frame matching this token index (if captured)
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

function populateModelSelectors(info) {
  state.modelInfo = info;
  const totalN = (info.total_mlp_neurons || info.n_layers * info.mlp_dim || 0).toLocaleString();
  modelBadge.textContent = `${info.model_id} · ${info.n_layers}L · ${info.n_heads}H · ${info.device.toUpperCase()}`;
  statNeurons.textContent = totalN;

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

  // Build per-layer energy rail
  layerRail.innerHTML = "";
  const frag = document.createDocumentFragment();
  for (let l = 0; l < info.n_layers; l++) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "layer-row-bar";
    btn.dataset.layer = String(l);
    btn.innerHTML = `<span>${String(l).padStart(2, "0")}</span><span class="layer-energy-fill" style="width:12%"></span>`;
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
  attnRenderer.selectedLayer = layer;
  attnLayerSelect.value = String(layer);

  for (const el of layerRail.children) {
    el.classList.toggle("selected", Number(el.dataset.layer) === layer);
  }
  updateAttnScopeLabel();
  neuronRenderer.render();
  attnRenderer.refresh();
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

function updateLayerRail(layerStats) {
  if (!layerStats || !layerStats.length) return;
  let maxL2 = 1e-4;
  for (const s of layerStats) {
    if (s.l2 > maxL2) maxL2 = s.l2;
  }
  const bars = layerRail.children;
  for (let i = 0; i < Math.min(bars.length, layerStats.length); i++) {
    const fill = bars[i].querySelector(".layer-energy-fill");
    if (fill) {
      const pct = Math.max(6, Math.round((layerStats[i].l2 / maxL2) * 100));
      fill.style.width = `${pct}%`;
    }
    bars[i].title = `Layer L${i}: L2=${layerStats[i].l2}, peak=${layerStats[i].peak}, active=${layerStats[i].active_pct}%`;
  }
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
      setSelectedLayer(item.layer);
      neuronRenderer.focusNeuron(item.layer, item.neuron);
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
  for (let i = genStart; i < state.allTokens.length; i++) {
    const span = document.createElement("span");
    span.className = `tx-tok${i === activeTokenIndex ? " active" : ""}`;
    span.textContent = state.allTokens[i];
    span.addEventListener("click", () => {
      const fIdx = state.frames.findIndex((f) => f.meta.token_index === i);
      if (fIdx >= 0) {
        state.followLive = false;
        btnLive.classList.remove("active");
        showFrameAt(fIdx, false);
      }
    });
    frag.appendChild(span);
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
  statNeurons.textContent = (m.n_layers * m.n_neurons).toLocaleString();
  statStep.textContent = `${index + 1} / ${state.frames.length}`;
  neuronDimsLabel.textContent = `${m.n_layers}L × ${m.n_neurons.toLocaleString()}N · ${m.source.toUpperCase()} (${m.norm_mode})`;

  neuronRenderer.updateFrame(frame.neurons, m.n_layers, m.n_neurons);
  updateLayerRail(m.layer_stats);
  attnRenderer.syncTokens(state.allTokens, state.promptTokens.length);
  attnRenderer.setFrame(frame, autoScroll);
  renderLogits(m.top_logits);
  renderTopSpikes(m.top_neurons, m.norm_mode);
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
  showFrameAt(Number(scrubber.value), false);
});

btnLive.addEventListener("click", () => {
  state.followLive = true;
  btnLive.classList.add("active");
  if (state.frames.length > 0) {
    showFrameAt(state.frames.length - 1, true);
  }
});

// Neuron panel controls
document.querySelectorAll("[data-view-mode]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-view-mode]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    neuronRenderer.mode = btn.dataset.viewMode;
    neuronHud.textContent =
      neuronRenderer.mode === "2d"
        ? `Zoom ${neuronRenderer.zoom.toFixed(1)}× · Scroll to zoom · Drag to pan · Click layer to solo`
        : "Drag to orbit 3D layer stack · Scroll to tilt · Double-click to reset";
    neuronRenderer.render();
  });
});

document.querySelectorAll("[data-source]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-source]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.source = btn.dataset.source;
    sendJson({ type: "config", source: state.source });
  });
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
  legendBar.style.background = COLORMAP_GRADIENTS[e.target.value] || COLORMAP_GRADIENTS.cyber;
  neuronRenderer.render();
});

$("gain-slider").addEventListener("input", (e) => {
  neuronRenderer.gain = Number(e.target.value);
  neuronRenderer.render();
});

$("threshold-slider").addEventListener("input", (e) => {
  neuronRenderer.threshold = Number(e.target.value);
  neuronRenderer.render();
});

$("trail-slider").addEventListener("input", (e) => {
  neuronRenderer.trail = Number(e.target.value);
  neuronRenderer.render();
});

$("btn-reset-view").addEventListener("click", () => {
  setSelectedLayer(-1);
  neuronRenderer.resetView();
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
    const next = state.selectedLayer < 0 || state.selectedLayer >= state.modelInfo.n_layers - 1 ? 0 : state.selectedLayer + 1;
    setSelectedLayer(next);
  } else if (e.key === "r" || e.key === "R") {
    setSelectedLayer(-1);
    neuronRenderer.resetView();
  } else if (e.key === "3") {
    const nextMode = neuronRenderer.mode === "2d" ? "3d" : "2d";
    document.querySelectorAll("[data-view-mode]").forEach((b) => {
      b.classList.toggle("active", b.dataset.viewMode === nextMode);
    });
    neuronRenderer.mode = nextMode;
    neuronRenderer.render();
  }
});

window.addEventListener("resize", () => {
  neuronRenderer.resize();
  attnRenderer.resize();
});

connectWebSocket();
