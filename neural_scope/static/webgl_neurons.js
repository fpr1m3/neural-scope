/**
 * WebGL2 GPU-accelerated real-time Neuron Activation Observatory.
 *
 * Features:
 * - Uploads full [n_layers x n_neurons] uint8 matrices directly into a WebGL2 R8
 *   texture via gl.texSubImage2D (350,000+ neurons at 60 FPS).
 * - Signed peak-preserving supersampling in GLSL so sparse outlier neurons never
 *   vanish under horizontal downsampling.
 * - Interactive 2D Full-Network Matrix (wheel zoom up to 64x, click-drag pan,
 *   hover crosshair to inspect exact layer/neuron) AND 3D Stacked Layer slabs
 *   with drag-to-orbit perspective.
 * - Optional oscilloscope phosphor decay trail for smooth temporal readability.
 */

const COLORMAP_IDS = {
  cyber: 0,
  inferno: 1,
  biolum: 2,
  thermal: 3,
};

const VS_2D = `#version 300 es
precision highp float;
const vec2 POS[4] = vec2[4](
  vec2(-1.0, -1.0),
  vec2( 1.0, -1.0),
  vec2(-1.0,  1.0),
  vec2( 1.0,  1.0)
);
out vec2 v_uv;
void main() {
  vec2 p = POS[gl_VertexID];
  v_uv = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  gl_Position = vec4(p, 0.0, 1.0);
}
`;

const COLORMAP_GLSL = `
vec3 applyColormap(float s, int cmap) {
  // s in [-1.0, 1.0]
  float mag = abs(s);
  if (cmap == 0) {
    // Cyber Diverging: Electric Cyan (-) -> Obsidian (0) -> Luminous Amber-Gold (+)
    vec3 neg = mix(vec3(0.03, 0.14, 0.24), vec3(0.18, 0.90, 1.00), pow(mag, 0.72));
    vec3 pos = mix(vec3(0.24, 0.10, 0.03), vec3(1.00, 0.76, 0.20), pow(mag, 0.72));
    pos = mix(pos, vec3(1.0, 0.98, 0.90), smoothstep(0.76, 1.0, mag));
    neg = mix(neg, vec3(0.84, 0.98, 1.0), smoothstep(0.82, 1.0, mag));
    vec3 base = vec3(0.035, 0.047, 0.072);
    return mix(base, s >= 0.0 ? pos : neg, smoothstep(0.02, 0.95, mag));
  } else if (cmap == 1) {
    // Inferno Magnitude: Deep Indigo -> Magenta -> Molten Orange -> White
    float t = pow(mag, 0.78);
    vec3 c0 = vec3(0.03, 0.03, 0.08);
    vec3 c1 = vec3(0.32, 0.06, 0.44);
    vec3 c2 = vec3(0.82, 0.22, 0.25);
    vec3 c3 = vec3(0.99, 0.72, 0.16);
    vec3 c4 = vec3(0.99, 0.98, 0.84);
    vec3 col = mix(c0, c1, smoothstep(0.0, 0.28, t));
    col = mix(col, c2, smoothstep(0.28, 0.56, t));
    col = mix(col, c3, smoothstep(0.56, 0.84, t));
    col = mix(col, c4, smoothstep(0.84, 1.0, t));
    return col;
  } else if (cmap == 2) {
    // Bioluminescent: Violet (-) -> Abyss (0) -> Electric Mint (+)
    vec3 neg = mix(vec3(0.14, 0.04, 0.26), vec3(0.84, 0.36, 1.0), pow(mag, 0.75));
    vec3 pos = mix(vec3(0.02, 0.18, 0.14), vec3(0.16, 0.98, 0.72), pow(mag, 0.75));
    pos = mix(pos, vec3(0.88, 1.0, 0.96), smoothstep(0.8, 1.0, mag));
    vec3 base = vec3(0.03, 0.04, 0.06);
    return mix(base, s >= 0.0 ? pos : neg, smoothstep(0.02, 0.95, mag));
  } else {
    // Thermal: Cobalt Blue (-) -> Slate (0) -> Crimson-White (+)
    vec3 neg = mix(vec3(0.04, 0.10, 0.28), vec3(0.26, 0.58, 1.0), pow(mag, 0.78));
    vec3 pos = mix(vec3(0.26, 0.05, 0.06), vec3(1.0, 0.28, 0.22), pow(mag, 0.75));
    pos = mix(pos, vec3(1.0, 0.94, 0.88), smoothstep(0.75, 1.0, mag));
    vec3 base = vec3(0.04, 0.05, 0.07);
    return mix(base, s >= 0.0 ? pos : neg, smoothstep(0.02, 0.95, mag));
  }
}
`;

const FS_2D = `#version 300 es
precision highp float;

uniform sampler2D u_tex;
uniform sampler2D u_prevTex;
uniform float u_nLayers;
uniform float u_nNeurons;
uniform float u_zoom;
uniform float u_panX;
uniform float u_gain;
uniform float u_threshold;
uniform float u_trail;
uniform int u_colormap;
uniform float u_selectedLayer;
uniform float u_highlightLayer;
uniform float u_highlightNeuron;
uniform vec2 u_viewport;

in vec2 v_uv;
out vec4 fragColor;

${COLORMAP_GLSL}

float sampleSigned(sampler2D tex, vec2 uv) {
  float raw = texture(tex, uv).r;
  return (raw * 255.0 - 128.0) / 127.0;
}

float peakSample(sampler2D tex, float x0, float x1, float y) {
  float spanPx = (x1 - x0) * u_nNeurons;
  int taps = int(clamp(ceil(spanPx), 1.0, 14.0));
  float best = 0.0;
  float bestAbs = -1.0;
  for (int i = 0; i < 14; i++) {
    if (i >= taps) break;
    float f = (float(i) + 0.5) / float(taps);
    float sx = mix(x0, x1, f);
    float v = sampleSigned(tex, vec2(sx, y));
    float av = abs(v);
    if (av > bestAbs) {
      bestAbs = av;
      best = v;
    }
  }
  return best;
}

void main() {
  // Visible horizontal slice in normalized [0..1] neuron space
  float visW = 1.0 / max(1.0, u_zoom);
  float nx = u_panX + v_uv.x * visW;
  float halfPx = 0.5 * visW / max(1.0, u_viewport.x);
  float x0 = clamp(nx - halfPx, 0.0, 1.0);
  float x1 = clamp(nx + halfPx, 0.0, 1.0);

  float layerF = v_uv.y * u_nLayers;
  float layerIdx = floor(clamp(layerF, 0.0, u_nLayers - 1.0));
  float layerFrac = fract(layerF);
  float ty = (layerIdx + 0.5) / u_nLayers;

  float cur = peakSample(u_tex, x0, x1, ty);
  float val = cur;
  if (u_trail > 0.0) {
    float prev = peakSample(u_prevTex, x0, x1, ty);
    float activeFloor = max(u_threshold, 0.02);
    bool curVisiblyActive = abs(cur) > activeFloor;
    bool oppositeSign = (cur * prev) < 0.0;
    if (!(curVisiblyActive && oppositeSign) && abs(prev) * u_trail > abs(cur)) {
      val = prev * u_trail;
    }
  }

  // Apply spike threshold & gain
  float mag = abs(val);
  float gated = max(0.0, mag - u_threshold) / max(0.001, 1.0 - u_threshold);
  float signedVal = sign(val) * clamp(gated * u_gain, 0.0, 1.0);

  vec3 col = applyColormap(signedVal, u_colormap);

  // Crisp subtle layer separator hairlines
  float rowPx = u_viewport.y / max(1.0, u_nLayers);
  if (rowPx > 6.0 && (layerFrac < 0.045 || layerFrac > 0.955)) {
    col *= 0.62;
  }

  // Subtle highlight tint on selected layer
  if (u_selectedLayer >= 0.0) {
    if (abs(layerIdx - u_selectedLayer) < 0.5) {
      col += vec3(0.04, 0.08, 0.11);
      if (layerFrac < 0.09 || layerFrac > 0.91) {
        col = mix(col, vec3(0.32, 0.88, 1.0), 0.72);
      }
    } else {
      col *= 0.72;
    }
  }

  // Highlight jumped-to top neuron beacon
  if (u_highlightLayer >= 0.0 && abs(layerIdx - u_highlightLayer) < 0.5) {
    float targetU = (u_highlightNeuron + 0.5) / u_nNeurons;
    float distPx = abs(nx - targetU) * u_viewport.x / visW;
    if (distPx < 9.0 && distPx > 4.5) {
      col = mix(col, vec3(1.0, 0.92, 0.38), 0.85);
    }
  }

  fragColor = vec4(col, 1.0);
}
`;

// 3D Stacked Layer Slab Vertex & Fragment Shaders
const VS_3D = `#version 300 es
precision highp float;

uniform float u_nLayers;
uniform float u_yaw;
uniform float u_pitch;
uniform float u_aspect;
uniform float u_selectedLayer;

out vec2 v_uv;
out float v_layerIdx;

const vec2 QUAD[6] = vec2[6](
  vec2(-1.0, -1.0),
  vec2( 1.0, -1.0),
  vec2( 1.0,  1.0),
  vec2(-1.0, -1.0),
  vec2( 1.0,  1.0),
  vec2(-1.0,  1.0)
);

void main() {
  int layer = gl_InstanceID;
  v_layerIdx = float(layer);
  vec2 q = QUAD[gl_VertexID];
  v_uv = q * 0.5 + 0.5;

  // Stack layers vertically in 3D space (L0 bottom -> L35 top)
  float t = (float(layer) / max(1.0, u_nLayers - 1.0)) * 2.0 - 1.0;
  float slabW = 1.15;
  float slabD = 0.62;
  float slabY = -t * 0.88; // L0 top -> L35 bottom to match 2D waterfall

  // Slight pop-out for selected layer
  float pop = (u_selectedLayer >= 0.0 && abs(v_layerIdx - u_selectedLayer) < 0.5) ? 0.14 : 0.0;
  vec3 pos = vec3(q.x * slabW, slabY, q.y * slabD + pop);

  // Rotate by yaw (around Y) then pitch (around X)
  float cy = cos(u_yaw), sy = sin(u_yaw);
  vec3 r1 = vec3(pos.x * cy + pos.z * sy, pos.y, -pos.x * sy + pos.z * cy);

  float cp = cos(u_pitch), sp = sin(u_pitch);
  vec3 r2 = vec3(r1.x, r1.y * cp - r1.z * sp, r1.y * sp + r1.z * cp);

  // Simple perspective projection
  float camZ = 3.15;
  float z = r2.z + camZ;
  float fov = 1.65;
  vec2 proj = vec2(r2.x * fov / (z * max(0.5, u_aspect)), r2.y * fov / z);
  float ndcZ = (z - 0.5) / 8.0 * 2.0 - 1.0;
  gl_Position = vec4(proj, ndcZ, 1.0);
}
`;

const FS_3D = `#version 300 es
precision highp float;

uniform sampler2D u_tex;
uniform sampler2D u_prevTex;
uniform float u_nLayers;
uniform float u_nNeurons;
uniform float u_gain;
uniform float u_threshold;
uniform float u_trail;
uniform int u_colormap;
uniform float u_selectedLayer;

in vec2 v_uv;
in float v_layerIdx;
out vec4 fragColor;

${COLORMAP_GLSL}

void main() {
  // Fold the 1D neuron vector into a 2D slab grid (e.g. 128 x 76 for 9,728 neurons!)
  float cols = 128.0;
  float rows = ceil(u_nNeurons / cols);
  float colIdx = floor(clamp(v_uv.x * cols, 0.0, cols - 1.0));
  float rowIdx = floor(clamp(v_uv.y * rows, 0.0, rows - 1.0));
  float neuronIdx = rowIdx * cols + colIdx;
  float ty = (v_layerIdx + 0.5) / u_nLayers;

  float tx = clamp((neuronIdx + 0.5) / u_nNeurons, 0.0, 1.0);
  float cur = (texture(u_tex, vec2(tx, ty)).r * 255.0 - 128.0) / 127.0;
  float val = cur;
  if (u_trail > 0.0) {
    float prev = (texture(u_prevTex, vec2(tx, ty)).r * 255.0 - 128.0) / 127.0;
    float activeFloor = max(u_threshold, 0.02);
    bool curVisiblyActive = abs(cur) > activeFloor;
    bool oppositeSign = (cur * prev) < 0.0;
    if (!(curVisiblyActive && oppositeSign) && abs(prev) * u_trail > abs(cur)) {
      val = prev * u_trail;
    }
  }

  float mag = abs(val);
  float gated = max(0.0, mag - u_threshold) / max(0.001, 1.0 - u_threshold);
  float signedVal = sign(val) * clamp(gated * u_gain, 0.0, 1.0);
  vec3 col = applyColormap(signedVal, u_colormap);

  // Glass border around each slab
  float edge = min(min(v_uv.x, 1.0 - v_uv.x), min(v_uv.y, 1.0 - v_uv.y));
  bool isSel = (u_selectedLayer >= 0.0 && abs(v_layerIdx - u_selectedLayer) < 0.5);
  float border = 1.0 - smoothstep(0.0, isSel ? 0.028 : 0.014, edge);

  float alpha = clamp(0.11 + abs(signedVal) * 0.85, 0.08, 0.96);
  if (isSel) {
    col = mix(col, vec3(0.32, 0.90, 1.0), border * 0.9);
    alpha = max(alpha, 0.34 + border * 0.6);
  } else {
    col = mix(col, vec3(0.20, 0.28, 0.40), border * 0.55);
    if (u_selectedLayer >= 0.0) alpha *= 0.45;
  }

  fragColor = vec4(col, alpha);
}
`;

function compileShader(gl, type, source) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, source);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(sh);
    gl.deleteShader(sh);
    throw new Error(`Shader compile error: ${info}`);
  }
  return sh;
}

function createProgram(gl, vsSrc, fsSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    throw new Error(`Program link error: ${gl.getProgramInfoLog(prog)}`);
  }
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  return prog;
}

export class NeuronWebGLRenderer {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.onHover = opts.onHover || null;
    this.onLayerClick = opts.onLayerClick || null;

    this.nLayers = 36;
    this.nNeurons = 9728;
    this.texWidth = 9728;
    this.downsampleFactor = 1;
    this.latestData = null;

    // Interactive camera / shader state
    this.mode = "2d"; // "2d" | "3d"
    this.zoom = 1.0;
    this.panX = 0.0;
    this.yaw = -0.52;
    this.pitch = 0.46;
    this.gain = 1.35;
    this.threshold = 0.06;
    this.trail = 0.55;
    this.colormap = "cyber";
    this.selectedLayer = -1;
    this.highlightLayer = -1;
    this.highlightNeuron = -1;

    this._dragging = false;
    this._dragMoved = false;
    this._lastX = 0;
    this._lastY = 0;
    this._hasCurFrame = false;
    this._hasPrevFrame = false;
    this._skipNextSwap = false;

    this.gl = canvas.getContext("webgl2", {
      antialias: true,
      alpha: false,
      powerPreference: "high-performance",
    });

    if (this.gl) {
      this._initGL();
    } else {
      this._ctx2d = canvas.getContext("2d");
    }

    this._bindEvents();
    this.resize();
  }

  _initGL() {
    const gl = this.gl;
    this.maxTexSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 8192;
    this.prog2d = createProgram(gl, VS_2D, FS_2D);
    this.prog3d = createProgram(gl, VS_3D, FS_3D);
    this.vao = gl.createVertexArray();

    this.texCur = this._createR8Texture(1, 1);
    this.texPrev = this._createR8Texture(1, 1);
    this._allocatedDims = [0, 0];
  }

  _createR8Texture(w, h) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const neutral = new Uint8Array(w * h).fill(128);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, w, h, 0, gl.RED, gl.UNSIGNED_BYTE, neutral);
    return tex;
  }

  _ensureTextureSize(layers, neurons) {
    const gl = this.gl;
    const factor = neurons > this.maxTexSize ? Math.ceil(neurons / this.maxTexSize) : 1;
    const w = Math.ceil(neurons / factor);
    const h = layers;
    this.downsampleFactor = factor;
    this.texWidth = w;

    if (this._allocatedDims[0] === w && this._allocatedDims[1] === h) return;
    this._allocatedDims = [w, h];
    this._hasCurFrame = false;
    this._hasPrevFrame = false;
    const neutral = new Uint8Array(w * h).fill(128);
    for (const tex of [this.texCur, this.texPrev]) {
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, w, h, 0, gl.RED, gl.UNSIGNED_BYTE, neutral);
    }
  }

  _downsamplePeakIfNeeded(u8, layers, neurons) {
    if (this.downsampleFactor === 1) return u8;
    const f = this.downsampleFactor;
    const w = this.texWidth;
    const out = new Uint8Array(layers * w);
    for (let l = 0; l < layers; l++) {
      const rowOff = l * neurons;
      const outOff = l * w;
      for (let x = 0; x < w; x++) {
        let best = 128;
        let bestDist = -1;
        const start = x * f;
        const end = Math.min(neurons, start + f);
        for (let i = start; i < end; i++) {
          const v = u8[rowOff + i];
          const d = Math.abs(v - 128);
          if (d > bestDist) {
            bestDist = d;
            best = v;
          }
        }
        out[outOff + x] = best;
      }
    }
    return out;
  }

  updateFrame(u8, nLayers, nNeurons, { clearTrail = false } = {}) {
    this.nLayers = nLayers;
    this.nNeurons = nNeurons;
    this.latestData = u8;

    if (!this.gl) {
      this._hasCurFrame = true;
      this._hasPrevFrame = false;
      this._skipNextSwap = false;
      this.render();
      return;
    }

    const gl = this.gl;
    this._ensureTextureSize(nLayers, nNeurons);
    const upload = this._downsamplePeakIfNeeded(u8, nLayers, nNeurons);

    const shouldSwap = this._hasCurFrame && !clearTrail && !this._skipNextSwap;
    if (shouldSwap) {
      // Swap current -> previous for smooth phosphor trail
      const tmp = this.texPrev;
      this.texPrev = this.texCur;
      this.texCur = tmp;
      this._hasPrevFrame = true;
    } else {
      this._hasPrevFrame = false;
    }
    this._skipNextSwap = false;
    this._hasCurFrame = true;

    gl.bindTexture(gl.TEXTURE_2D, this.texCur);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, this.texWidth, nLayers, gl.RED, gl.UNSIGNED_BYTE, upload);
    this.render();
  }

  clearTrail() {
    this._hasPrevFrame = false;
    this._skipNextSwap = true;
    this.render();
  }

  reset() {
    this.latestData = null;
    this.highlightLayer = -1;
    this.highlightNeuron = -1;
    this._hasCurFrame = false;
    this._hasPrevFrame = false;
    this._skipNextSwap = false;
    if (this.gl && this._allocatedDims && this._allocatedDims[0] > 0 && this._allocatedDims[1] > 0) {
      const gl = this.gl;
      const [w, h] = this._allocatedDims;
      const neutral = new Uint8Array(w * h).fill(128);
      gl.bindTexture(gl.TEXTURE_2D, this.texCur);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RED, gl.UNSIGNED_BYTE, neutral);
    }
    this.render();
  }

  focusNeuron(layer, neuron) {
    this.selectedLayer = layer;
    this.highlightLayer = layer;
    this.highlightNeuron = neuron;
    if (this.mode === "2d") {
      this.zoom = Math.max(this.zoom, 10.0);
      const visW = 1.0 / this.zoom;
      const targetU = (neuron + 0.5) / Math.max(1, this.nNeurons);
      this.panX = Math.max(0.0, Math.min(1.0 - visW, targetU - visW * 0.5));
    }
    this.render();
  }

  resetView() {
    this.zoom = 1.0;
    this.panX = 0.0;
    this.yaw = -0.52;
    this.pitch = 0.46;
    this.highlightLayer = -1;
    this.highlightNeuron = -1;
    this.render();
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(2, Math.floor(rect.width * dpr));
    const h = Math.max(2, Math.floor(rect.height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    if (this.gl) {
      this.gl.viewport(0, 0, w, h);
    }
    this.render();
  }

  render() {
    if (!this.gl) {
      this._renderFallback2D();
      return;
    }
    const gl = this.gl;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0.027, 0.035, 0.055, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.texCur);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.texPrev);

    const cmapId = COLORMAP_IDS[this.colormap] ?? 0;
    const effectiveTrail = this._hasPrevFrame ? this.trail : 0.0;

    if (this.mode === "2d") {
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.BLEND);
      gl.useProgram(this.prog2d);
      gl.uniform1i(gl.getUniformLocation(this.prog2d, "u_tex"), 0);
      gl.uniform1i(gl.getUniformLocation(this.prog2d, "u_prevTex"), 1);
      gl.uniform1f(gl.getUniformLocation(this.prog2d, "u_nLayers"), this.nLayers);
      gl.uniform1f(gl.getUniformLocation(this.prog2d, "u_nNeurons"), this.texWidth);
      gl.uniform1f(gl.getUniformLocation(this.prog2d, "u_zoom"), this.zoom);
      gl.uniform1f(gl.getUniformLocation(this.prog2d, "u_panX"), this.panX);
      gl.uniform1f(gl.getUniformLocation(this.prog2d, "u_gain"), this.gain);
      gl.uniform1f(gl.getUniformLocation(this.prog2d, "u_threshold"), this.threshold);
      gl.uniform1f(gl.getUniformLocation(this.prog2d, "u_trail"), effectiveTrail);
      gl.uniform1i(gl.getUniformLocation(this.prog2d, "u_colormap"), cmapId);
      gl.uniform1f(gl.getUniformLocation(this.prog2d, "u_selectedLayer"), this.selectedLayer);
      gl.uniform1f(gl.getUniformLocation(this.prog2d, "u_highlightLayer"), this.highlightLayer);
      gl.uniform1f(
        gl.getUniformLocation(this.prog2d, "u_highlightNeuron"),
        this.highlightNeuron / this.downsampleFactor
      );
      gl.uniform2f(gl.getUniformLocation(this.prog2d, "u_viewport"), this.canvas.width, this.canvas.height);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    } else {
      gl.disable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(this.prog3d);
      gl.uniform1i(gl.getUniformLocation(this.prog3d, "u_tex"), 0);
      gl.uniform1i(gl.getUniformLocation(this.prog3d, "u_prevTex"), 1);
      gl.uniform1f(gl.getUniformLocation(this.prog3d, "u_nLayers"), this.nLayers);
      gl.uniform1f(gl.getUniformLocation(this.prog3d, "u_nNeurons"), this.texWidth);
      gl.uniform1f(gl.getUniformLocation(this.prog3d, "u_yaw"), this.yaw);
      gl.uniform1f(gl.getUniformLocation(this.prog3d, "u_pitch"), this.pitch);
      gl.uniform1f(
        gl.getUniformLocation(this.prog3d, "u_aspect"),
        this.canvas.width / Math.max(1, this.canvas.height)
      );
      gl.uniform1f(gl.getUniformLocation(this.prog3d, "u_gain"), this.gain);
      gl.uniform1f(gl.getUniformLocation(this.prog3d, "u_threshold"), this.threshold);
      gl.uniform1f(gl.getUniformLocation(this.prog3d, "u_trail"), effectiveTrail);
      gl.uniform1i(gl.getUniformLocation(this.prog3d, "u_colormap"), cmapId);
      gl.uniform1f(gl.getUniformLocation(this.prog3d, "u_selectedLayer"), this.selectedLayer);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, this.nLayers);
    }
  }

  _renderFallback2D() {
    const ctx = this._ctx2d;
    if (!ctx) return;
    const w = this.canvas.width;
    const h = this.canvas.height;
    ctx.fillStyle = "#07090e";
    ctx.fillRect(0, 0, w, h);
    if (!this.latestData) return;

    const img = ctx.createImageData(w, h);
    const px = img.data;
    const visW = 1.0 / this.zoom;
    for (let y = 0; y < h; y++) {
      const l = Math.min(this.nLayers - 1, Math.floor((y / h) * this.nLayers));
      const rowOff = l * this.nNeurons;
      for (let x = 0; x < w; x++) {
        const n = Math.min(this.nNeurons - 1, Math.floor((this.panX + (x / w) * visW) * this.nNeurons));
        const s = ((this.latestData[rowOff + n] - 128) / 127) * this.gain;
        const mag = Math.min(1, Math.abs(s));
        const i = (y * w + x) * 4;
        if (s >= 0) {
          px[i] = Math.floor(12 + mag * 243);
          px[i + 1] = Math.floor(16 + mag * 185);
          px[i + 2] = Math.floor(24 + mag * 45);
        } else {
          px[i] = Math.floor(12 + mag * 35);
          px[i + 1] = Math.floor(16 + mag * 215);
          px[i + 2] = Math.floor(24 + mag * 231);
        }
        px[i + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  _bindEvents() {
    const c = this.canvas;

    c.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        if (this.mode === "2d") {
          const rect = c.getBoundingClientRect();
          const mouseU = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
          const oldVisW = 1.0 / this.zoom;
          const anchorNeuronU = this.panX + mouseU * oldVisW;

          const factor = e.deltaY < 0 ? 1.25 : 0.8;
          this.zoom = Math.max(1.0, Math.min(64.0, this.zoom * factor));
          const newVisW = 1.0 / this.zoom;
          this.panX = Math.max(0.0, Math.min(1.0 - newVisW, anchorNeuronU - mouseU * newVisW));
          this.render();
        } else {
          this.pitch = Math.max(-1.1, Math.min(1.1, this.pitch + e.deltaY * 0.002));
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
      if (this._dragging) {
        const dx = e.clientX - this._lastX;
        const dy = e.clientY - this._lastY;
        if (Math.abs(dx) + Math.abs(dy) > 3) this._dragMoved = true;
        this._lastX = e.clientX;
        this._lastY = e.clientY;

        if (this.mode === "2d" && this.zoom > 1.0) {
          const rect = c.getBoundingClientRect();
          const visW = 1.0 / this.zoom;
          this.panX = Math.max(0.0, Math.min(1.0 - visW, this.panX - (dx / Math.max(1, rect.width)) * visW));
          this.render();
        } else if (this.mode === "3d") {
          this.yaw += dx * 0.008;
          this.pitch = Math.max(-1.15, Math.min(1.15, this.pitch + dy * 0.007));
          this.render();
        }
      }
    });

    window.addEventListener("mouseup", () => {
      this._dragging = false;
    });

    c.addEventListener("mousemove", (e) => {
      if (this.mode !== "2d" || !this.onHover || !this.latestData) return;
      const rect = c.getBoundingClientRect();
      const ux = Math.max(0, Math.min(0.9999, (e.clientX - rect.left) / Math.max(1, rect.width)));
      const uy = Math.max(0, Math.min(0.9999, (e.clientY - rect.top) / Math.max(1, rect.height)));
      const layer = Math.floor(uy * this.nLayers);
      const visW = 1.0 / this.zoom;
      const neuron = Math.min(this.nNeurons - 1, Math.floor((this.panX + ux * visW) * this.nNeurons));
      const u8 = this.latestData[layer * this.nNeurons + neuron];
      const signed = (u8 - 128) / 127;
      this.onHover({ layer, neuron, signed, zoom: this.zoom });
    });

    c.addEventListener("mouseleave", () => {
      if (this.onHover) this.onHover(null);
    });

    c.addEventListener("click", (e) => {
      if (this._dragMoved || this.mode !== "2d" || !this.onLayerClick) return;
      const rect = c.getBoundingClientRect();
      const uy = Math.max(0, Math.min(0.9999, (e.clientY - rect.top) / Math.max(1, rect.height)));
      const layer = Math.floor(uy * this.nLayers);
      this.onLayerClick(layer);
    });

    c.addEventListener("dblclick", () => {
      this.resetView();
    });
  }
}
