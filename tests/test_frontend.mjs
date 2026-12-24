import assert from "node:assert/strict";
import fs from "node:fs";
import module from "node:module";
import path from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const STATIC_DIR = path.resolve(__dirname, "../neural_scope/static");

// ---- Lightweight DOM / Canvas2D / WebGL2 Mocks ----

class MockClassList {
  constructor(el) {
    this._el = el;
    this._set = new Set();
  }
  _syncFromString(cls) {
    this._set = new Set((cls || "").split(/\s+/).filter(Boolean));
  }
  _toString() {
    return Array.from(this._set).join(" ");
  }
  add(...names) {
    for (const n of names) if (n) this._set.add(n);
  }
  remove(...names) {
    for (const n of names) this._set.delete(n);
  }
  toggle(name, force) {
    if (force === undefined) {
      if (this._set.has(name)) {
        this._set.delete(name);
        return false;
      }
      this._set.add(name);
      return true;
    }
    if (force) {
      this._set.add(name);
      return true;
    }
    this._set.delete(name);
    return false;
  }
  contains(name) {
    return this._set.has(name);
  }
}

class MockEventTarget {
  constructor() {
    this._listeners = new Map();
  }
  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, []);
    this._listeners.get(type).push(fn);
  }
  dispatchEvent(evt) {
    const e = { preventDefault() {}, ...evt };
    for (const fn of this._listeners.get(e.type) || []) {
      fn(e);
    }
  }
}

function createMock2DContext(ops = null) {
  const stack = [];
  const ctx = {
    fillStyle: "#000",
    strokeStyle: "#000",
    lineWidth: 1,
    font: "",
    textAlign: "left",
    textBaseline: "alphabetic",
    globalAlpha: 1,
    _lineDash: [],
    save() {
      stack.push({
        fillStyle: ctx.fillStyle,
        strokeStyle: ctx.strokeStyle,
        lineWidth: ctx.lineWidth,
        _lineDash: ctx._lineDash.slice(),
      });
    },
    restore() {
      const prev = stack.pop();
      if (prev) {
        ctx.fillStyle = prev.fillStyle;
        ctx.strokeStyle = prev.strokeStyle;
        ctx.lineWidth = prev.lineWidth;
        ctx._lineDash = prev._lineDash;
      }
    },
    scale() {},
    setTransform() {},
    beginPath() {
      if (ops) ops.push({ op: "beginPath" });
    },
    closePath() {},
    clip() {},
    rect() {},
    moveTo(x, y) {
      if (ops) ops.push({ op: "moveTo", x, y });
    },
    lineTo(x, y) {
      if (ops) ops.push({ op: "lineTo", x, y, strokeStyle: ctx.strokeStyle, dash: ctx._lineDash.slice() });
    },
    bezierCurveTo() {},
    quadraticCurveTo() {},
    arc(x, y, r, s, e) {
      if (ops) ops.push({ op: "arc", x, y, r, fillStyle: ctx.fillStyle, strokeStyle: ctx.strokeStyle });
    },
    fill() {
      if (ops) ops.push({ op: "fill", fillStyle: ctx.fillStyle });
    },
    stroke() {
      if (ops) ops.push({ op: "stroke", strokeStyle: ctx.strokeStyle, lineWidth: ctx.lineWidth, dash: ctx._lineDash.slice() });
    },
    setLineDash(arr) {
      ctx._lineDash = arr ? arr.slice() : [];
    },
    clearRect() {},
    fillRect(x, y, w, h) {
      if (ops) ops.push({ op: "fillRect", x, y, w, h, fillStyle: ctx.fillStyle });
    },
    strokeRect(x, y, w, h) {
      if (ops) ops.push({ op: "strokeRect", x, y, w, h, strokeStyle: ctx.strokeStyle, lineWidth: ctx.lineWidth });
    },
    fillText(text, x, y) {
      if (ops) ops.push({ op: "fillText", text, x, y, fillStyle: ctx.fillStyle });
    },
    measureText(s) {
      return { width: String(s).length * 6 };
    },
    createLinearGradient() {
      return { addColorStop() {} };
    },
    createRadialGradient() {
      return { addColorStop() {} };
    },
    createImageData(w, h) {
      return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) };
    },
    putImageData() {},
  };
  return ctx;
}

function createMockWebGL2Context() {
  let nextId = 1;
  const textures = new Map();
  let activeUnit = 0;
  const boundUnits = [null, null, null];
  const shaders = [];
  const uniformsByProgram = new Map();
  let currentProgram = null;
  const draws = [];
  const uploads = [];

  const gl = {
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    MAX_TEXTURE_SIZE: 0x0d33,
    TEXTURE_2D: 0x0de1,
    TEXTURE0: 0x84c0,
    TEXTURE1: 0x84c1,
    TEXTURE2: 0x84c2,
    UNPACK_ALIGNMENT: 0x0cf5,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    NEAREST: 0x2600,
    CLAMP_TO_EDGE: 0x812f,
    R8: 0x8229,
    RED: 0x1903,
    UNSIGNED_BYTE: 0x1401,
    COLOR_BUFFER_BIT: 0x4000,
    DEPTH_BUFFER_BIT: 0x0100,
    DEPTH_TEST: 0x0b71,
    BLEND: 0x0be2,
    SRC_ALPHA: 0x0302,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    TRIANGLE_STRIP: 0x0005,
    TRIANGLES: 0x0004,

    _textures: textures,
    _shaders: shaders,
    _draws: draws,
    _uploads: uploads,

    getParameter(p) {
      if (p === gl.MAX_TEXTURE_SIZE) return 16384;
      return 0;
    },
    createShader(type) {
      const sh = { id: nextId++, type, source: "" };
      shaders.push(sh);
      return sh;
    },
    shaderSource(sh, src) {
      sh.source = src;
    },
    compileShader() {},
    deleteShader() {},
    getShaderParameter() {
      return true;
    },
    getShaderInfoLog() {
      return "";
    },
    createProgram() {
      const prog = { id: nextId++, uniforms: {} };
      uniformsByProgram.set(prog, prog.uniforms);
      return prog;
    },
    attachShader() {},
    linkProgram() {},
    getProgramParameter() {
      return true;
    },
    getProgramInfoLog() {
      return "";
    },
    createVertexArray() {
      return { id: nextId++ };
    },
    bindVertexArray() {},
    createTexture() {
      const tex = { id: nextId++, width: 0, height: 0, data: null };
      textures.set(tex.id, tex);
      return tex;
    },
    activeTexture(unit) {
      activeUnit = unit === gl.TEXTURE2 ? 2 : unit === gl.TEXTURE1 ? 1 : 0;
    },
    bindTexture(_target, tex) {
      boundUnits[activeUnit] = tex;
    },
    pixelStorei() {},
    texParameteri() {},
    texImage2D(_target, _lvl, _ifmt, w, h, _border, _fmt, _type, data) {
      const tex = boundUnits[activeUnit];
      tex.width = w;
      tex.height = h;
      tex.data = data ? new Uint8Array(data) : new Uint8Array(w * h);
    },
    texSubImage2D(_target, _lvl, _x, _y, w, h, _fmt, _type, data) {
      const tex = boundUnits[activeUnit];
      tex.width = w;
      tex.height = h;
      tex.data = new Uint8Array(data);
      uploads.push({ texId: tex.id, w, h, data: new Uint8Array(data) });
    },
    viewport() {},
    clearColor() {},
    clear() {},
    disable() {},
    enable() {},
    blendFunc() {},
    useProgram(prog) {
      currentProgram = prog;
    },
    getUniformLocation(prog, name) {
      return { prog, name };
    },
    uniform1i(loc, v) {
      loc.prog.uniforms[loc.name] = v;
    },
    uniform1f(loc, v) {
      loc.prog.uniforms[loc.name] = v;
    },
    uniform1fv(loc, arr) {
      loc.prog.uniforms[loc.name] = Array.from(arr);
    },
    uniform2f(loc, a, b) {
      loc.prog.uniforms[loc.name] = [a, b];
    },
    drawArrays(mode, first, count) {
      draws.push({
        kind: "2d",
        mode,
        first,
        count,
        uniforms: { ...currentProgram.uniforms },
        texCur: boundUnits[0]?.data ? new Uint8Array(boundUnits[0].data) : null,
        texPrev: boundUnits[1]?.data ? new Uint8Array(boundUnits[1].data) : null,
        texSteer: boundUnits[2]?.data ? new Uint8Array(boundUnits[2].data) : null,
      });
    },
    drawArraysInstanced(mode, first, count, inst) {
      draws.push({
        kind: "3d",
        mode,
        first,
        count,
        inst,
        uniforms: { ...currentProgram.uniforms },
        texCur: boundUnits[0]?.data ? new Uint8Array(boundUnits[0].data) : null,
        texPrev: boundUnits[1]?.data ? new Uint8Array(boundUnits[1].data) : null,
        texSteer: boundUnits[2]?.data ? new Uint8Array(boundUnits[2].data) : null,
      });
    },
  };
  return gl;
}

class MockElement extends MockEventTarget {
  constructor(tagName = "div", id = "") {
    super();
    this.tagName = tagName.toUpperCase();
    this.id = id;
    this.classList = new MockClassList(this);
    this.dataset = {};
    this.style = {
      _props: new Map(),
      setProperty(k, v) {
        this._props.set(k, v);
      },
      getPropertyValue(k) {
        return this._props.get(k) || "";
      },
    };
    this.title = "";
    this.type = "";
    this.value = "";
    this.checked = false;
    this.disabled = false;
    this.max = "";
    this.textContent = "";
    this._innerHTML = "";
    this.children = [];
    this.scrollLeft = 0;
    this.scrollTop = 0;
    this.scrollHeight = 100;
    this.clientWidth = 600;
    this.offsetLeft = 0;
    this.offsetWidth = 40;
    this.width = 600;
    this.height = 400;
    this._rect = { left: 0, top: 0, width: 600, height: 400 };
    this._ctx2d = null;
    this._gl2 = null;
  }
  get options() {
    return this.children;
  }
  get className() {
    return this.classList._toString();
  }
  set className(v) {
    this.classList._syncFromString(v);
  }
  get childElementCount() {
    return this.children.length;
  }
  get innerHTML() {
    return this._innerHTML;
  }
  set innerHTML(v) {
    this._innerHTML = String(v);
    this.children = [];
    // Minimal parsing for template strings used by app.js
    if (this._innerHTML.includes("layer-energy-fill")) {
      const sp1 = new MockElement("span");
      const m = this._innerHTML.match(/<span>([^<]*)<\/span>/);
      sp1.textContent = m ? m[1] : "";
      const fill = new MockElement("span");
      const clsM = this._innerHTML.match(/class="([^"]*layer-energy-fill[^"]*)"/);
      fill.className = clsM ? clsM[1] : "layer-energy-fill";
      const wM = this._innerHTML.match(/width:([^"]+)"/);
      if (wM) fill.style.width = wM[1];
      this.children.push(sp1, fill);
    } else if (this._innerHTML.includes("logit-tok-text")) {
      const tokSpan = new MockElement("span");
      tokSpan.className = "logit-tok";
      const tokText = new MockElement("span");
      tokText.className = "logit-tok-text";
      tokSpan.appendChild(tokText);
      const tagM = this._innerHTML.match(/class="(logit-tag[^"]*)"[^>]*>([^<]+)</);
      if (tagM) {
        const tag = new MockElement("span");
        tag.className = tagM[1];
        tag.textContent = tagM[2];
        tokSpan.appendChild(tag);
      }
      const probSpan = new MockElement("span");
      probSpan.className = "logit-prob";
      const probM = this._innerHTML.match(/class="logit-prob">([^<]+)</);
      probSpan.textContent = probM ? probM[1] : "";
      this.children.push(tokSpan, probSpan);
    } else if (this._innerHTML.includes("loop-coda-tok")) {
      const tok = new MockElement("span");
      const clsM = this._innerHTML.match(/class="(loop-coda-tok[^"]*)"/);
      tok.className = clsM ? clsM[1] : "loop-coda-tok";
      this.children.push(tok);
      if (this._innerHTML.includes("loop-coda-flip")) {
        const flip = new MockElement("span");
        flip.className = "loop-coda-flip";
        flip.textContent = "→";
        this.children.push(flip);
      }
    } else if (this._innerHTML.includes("expert-val")) {
      const idSpan = new MockElement("span");
      idSpan.className = "spike-id";
      const idM = this._innerHTML.match(/class="spike-id">([^<]+)</);
      idSpan.textContent = idM ? idM[1] : "";
      const valSpan = new MockElement("span");
      valSpan.className = "expert-val";
      const valM = this._innerHTML.match(/class="expert-val">([^<]+)</);
      valSpan.textContent = valM ? valM[1] : "";
      const barFill = new MockElement("div");
      barFill.className = "expert-bar-fill";
      const barM = this._innerHTML.match(/expert-bar-fill" style="width:([^"]+)"/);
      if (barM) barFill.style.width = barM[1];
      this.children.push(idSpan, barFill, valSpan);
    }
  }
  appendChild(child) {
    if (child && child._isFragment) {
      for (const c of child.children) this.children.push(c);
      child.children = [];
      return child;
    }
    this.children.push(child);
    return child;
  }
  getBoundingClientRect() {
    return this._rect;
  }
  scrollIntoView() {}
  getContext(kind) {
    if (kind === "webgl2") return this._gl2;
    if (kind === "2d") {
      if (!this._ctx2d) this._ctx2d = createMock2DContext();
      return this._ctx2d;
    }
    return null;
  }
  querySelector(sel) {
    const all = this.querySelectorAll(sel);
    return all[0] || null;
  }
  querySelectorAll(sel) {
    const out = [];
    const visit = (node) => {
      for (const ch of node.children || []) {
        if (matchesSelector(ch, sel)) out.push(ch);
        visit(ch);
      }
    };
    visit(this);
    return out;
  }
}

function matchesSelector(el, sel) {
  if (sel.startsWith(".")) {
    return el.classList.contains(sel.slice(1));
  }
  if (sel.startsWith("[data-")) {
    const m = sel.match(/^\[data-([a-z0-9-]+)(?:="([^"]+)")?\]$/i);
    if (!m) return false;
    const camel = m[1].replace(/-([a-z])/g, (_, c) => c.toUpperCase());
    if (!(camel in el.dataset)) return false;
    return m[2] === undefined ? true : el.dataset[camel] === m[2];
  }
  return false;
}

function installGlobalEnv() {
  const win = new MockEventTarget();
  win.devicePixelRatio = 1;
  const doc = {
    activeElement: null,
    _byId: new Map(),
    _all: [],
    createElement(tag) {
      return new MockElement(tag);
    },
    createDocumentFragment() {
      return {
        _isFragment: true,
        children: [],
        appendChild(c) {
          this.children.push(c);
          return c;
        },
      };
    },
    getElementById(id) {
      return this._byId.get(id) || null;
    },
    querySelectorAll(sel) {
      return this._all.filter((el) => matchesSelector(el, sel));
    },
    register(el) {
      if (el.id) this._byId.set(el.id, el);
      this._all.push(el);
      return el;
    },
  };
  globalThis.window = win;
  globalThis.document = doc;
  globalThis.location = { protocol: "http:", host: "localhost:8000" };
  return { win, doc };
}

function packBinaryFrame(meta, neurons, attention, router = null) {
  const fullMeta = {
    ...meta,
    neuron_bytes: neurons.byteLength,
    attn_bytes: attention.byteLength,
    router_bytes: router ? router.byteLength : 0,
  };
  const headerBytes = new TextEncoder().encode(JSON.stringify(fullMeta));
  const total =
    8 +
    headerBytes.byteLength +
    neurons.byteLength +
    attention.byteLength +
    (router ? router.byteLength : 0);
  const buf = new ArrayBuffer(total);
  const view = new DataView(buf);
  view.setUint32(0, 0x5043534e, true);
  view.setUint32(4, headerBytes.byteLength, true);
  const u8 = new Uint8Array(buf);
  let off = 8;
  u8.set(headerBytes, off);
  off += headerBytes.byteLength;
  u8.set(neurons, off);
  off += neurons.byteLength;
  u8.set(attention, off);
  off += attention.byteLength;
  if (router) u8.set(router, off);
  return buf;
}

// Import real frontend ES modules
installGlobalEnv();
const { AttentionArcRenderer } = await import(
  pathToFileURL(path.join(STATIC_DIR, "attention_arcs.js")).href
);
const { NeuronWebGLRenderer } = await import(
  pathToFileURL(path.join(STATIC_DIR, "webgl_neurons.js")).href
);
const { MoERoutingRenderer } = await import(
  pathToFileURL(path.join(STATIC_DIR, "moe_viz.js")).href
);
const { LogitLensRenderer, drawLensSparkline } = await import(
  pathToFileURL(path.join(STATIC_DIR, "logit_lens.js")).href
);

// =========================================================================
// Test 1: Issue #3 — BOS Sink Masking (no hard renormalization blowup)
// =========================================================================
test("AttentionArcRenderer hides BOS sink without renormalizing quantization noise", () => {
  installGlobalEnv();
  const arcCanvas = new MockElement("canvas");
  const tokenRail = new MockElement("div");
  const headStrip = new MockElement("div");
  const renderer = new AttentionArcRenderer({ arcCanvas, tokenRail, headStrip });
  renderer.setPromptTokens(["<bos>", "hello", "world"]);

  // Single layer, 2 heads, S=3:
  // Head 0: [254, 0, 1] -> heavy BOS sink with 1/255 quantization noise on token 2
  // Head 1: [200, 30, 25]
  const attn = new Uint8Array([
    254, 0, 1,
    200, 30, 25,
  ]);
  const frame = {
    meta: { n_layers: 1, n_heads: 2, attn_len: 3, attn_offset: 0, token_index: 2 },
    attention: attn,
  };

  // Solo Head 0 with hideSink = true
  renderer.hideSink = true;
  renderer.selectedLayer = 0;
  renderer.headMode = 0;
  renderer.setFrame(frame, false);

  assert.equal(renderer.isSinkMasked, true);
  assert.ok(Math.abs(renderer.hiddenSinkWeight - 254 / 255) < 1e-6);
  assert.equal(renderer._weights[0], 0.0);
  assert.equal(renderer._weights[1], 0.0);
  // Critical: must stay raw 1/255 (~0.00392), NEVER blown up to 1.0 (100%)
  assert.ok(Math.abs(renderer._weights[2] - 1 / 255) < 1e-6);
  // headSharp[0] matches solo peak non-sink = 1/255; headSharp[1] = 30/255
  assert.ok(Math.abs(renderer._headSharpness[0] - 1 / 255) < 1e-6);
  assert.ok(Math.abs(renderer._headSharpness[1] - 30 / 255) < 1e-6);

  // Compare Mean vs Max across heads: Max must ALWAYS be >= Mean
  renderer.headMode = "mean";
  renderer.refresh();
  const meanWeights = Float32Array.from(renderer._weights);
  assert.ok(Math.abs(renderer.hiddenSinkWeight - ((254 + 200) / (2 * 255))) < 1e-6);

  renderer.headMode = "max";
  renderer.refresh();
  const maxWeights = Float32Array.from(renderer._weights);
  assert.ok(Math.abs(renderer.hiddenSinkWeight - 254 / 255) < 1e-6);

  for (let s = 0; s < 3; s++) {
    assert.ok(
      maxWeights[s] + 1e-7 >= meanWeights[s],
      `Max (${maxWeights[s]}) must be >= Mean (${meanWeights[s]}) at s=${s}`
    );
  }
  assert.ok(Math.abs(maxWeights[2] - 25 / 255) < 1e-6);
  assert.ok(Math.abs(meanWeights[2] - 26 / (2 * 255)) < 1e-6);

  // Sliding window kv_len = 513 (attn_offset = 1): token 0 is outside window,
  // so isSinkMasked must be false, index 0 preserved, and weights remain consistent (no step jump)
  const shiftedFrame = {
    meta: { n_layers: 1, n_heads: 2, attn_len: 3, attn_offset: 1, token_index: 3 },
    attention: new Uint8Array([0, 1, 2, 30, 25, 10]),
  };
  renderer.headMode = 0;
  renderer.setFrame(shiftedFrame, false);
  assert.equal(renderer.isSinkMasked, false);
  assert.equal(renderer.hiddenSinkWeight, 0);
  assert.ok(Math.abs(renderer._weights[1] - 1 / 255) < 1e-6);

  // setPromptTokens resets frame and sink state
  renderer.setPromptTokens(["A", "B"]);
  assert.equal(renderer.frame, null);
  assert.equal(renderer.isSinkMasked, false);
  assert.equal(renderer.hiddenSinkWeight, 0);
});

// =========================================================================
// Test 2: Issue #5 — NeuronWebGLRenderer.clearTrail(), reset(), and opposite-sign guard
// =========================================================================
test("NeuronWebGLRenderer.clearTrail() and reset() eliminate cross-frame ghosting & guard opposite-sign inversion", () => {
  installGlobalEnv();
  const canvas = new MockElement("canvas");
  const gl = createMockWebGL2Context();
  canvas._gl2 = gl;

  const renderer = new NeuronWebGLRenderer(canvas);
  renderer.trail = 0.6;
  renderer.threshold = 0.06;

  // Verify shader sources include both u_trail > 0 guard and opposite-sign activeFloor guard
  const fragShaders = gl._shaders.filter((s) => s.type === gl.FRAGMENT_SHADER);
  assert.equal(fragShaders.length, 2, "Expected FS_2D and FS_3D");
  for (const fsObj of fragShaders) {
    assert.ok(fsObj.source.includes("if (u_trail > 0.0)"));
    assert.ok(fsObj.source.includes("max(u_threshold, 0.02)"));
    assert.ok(fsObj.source.includes("!(curVisiblyActive && oppositeSign)"));
  }

  // Simulate exact GLSL trail blending math to verify edge cases
  const blendShader = (cur, prev, trail, threshold) => {
    let val = cur;
    if (trail > 0.0) {
      const activeFloor = Math.max(threshold, 0.02);
      const curVisiblyActive = Math.abs(cur) > activeFloor;
      const oppositeSign = cur * prev < 0.0;
      if (!(curVisiblyActive && oppositeSign) && Math.abs(prev) * trail > Math.abs(cur)) {
        val = prev * trail;
      }
    }
    return val;
  };
  // Active opposite sign must NOT invert to negative
  assert.equal(blendShader(+0.15, -0.9, 0.7, 0.06), +0.15);
  // Tiny zero-centered noise MUST allow legitimate decay trail
  assert.ok(Math.abs(blendShader(+0.005, -0.8, 0.7, 0.06) - -0.56) < 1e-6);
  // Same sign decays normally
  assert.ok(Math.abs(blendShader(+0.15, +0.9, 0.7, 0.06) - +0.63) < 1e-6);
  // u_trail === 0 ignores prev completely
  assert.equal(blendShader(0.0, -0.9, 0.0, 0.06), 0.0);

  const f0 = new Uint8Array([250, 128, 128, 128]);
  const f1 = new Uint8Array([128, 240, 128, 128]);
  const f2 = new Uint8Array([128, 128, 230, 128]);
  const f3 = new Uint8Array([128, 128, 128, 220]);

  // First frame: no previous frame yet -> u_trail must be 0.0
  renderer.updateFrame(f0, 2, 2);
  let last = gl._draws.at(-1);
  assert.equal(last.uniforms.u_trail, 0.0);
  assert.deepEqual(Array.from(last.texCur), Array.from(f0));

  // Sequential frame: swaps f0 -> texPrev, uploads f1 -> texCur, u_trail = 0.6
  renderer.updateFrame(f1, 2, 2);
  last = gl._draws.at(-1);
  assert.equal(last.uniforms.u_trail, 0.6);
  assert.deepEqual(Array.from(last.texCur), Array.from(f1));
  assert.deepEqual(Array.from(last.texPrev), Array.from(f0));

  // Standalone clearTrail() while paused: u_trail -> 0.0, texCur STILL holds f1 (not blanked!)
  renderer.clearTrail();
  last = gl._draws.at(-1);
  assert.equal(last.uniforms.u_trail, 0.0);
  assert.deepEqual(Array.from(last.texCur), Array.from(f1));

  // Next updateFrame after clearTrail() must NOT swap f1 into texPrev; u_trail stays 0.0
  renderer.updateFrame(f2, 2, 2);
  last = gl._draws.at(-1);
  assert.equal(last.uniforms.u_trail, 0.0);
  assert.deepEqual(Array.from(last.texCur), Array.from(f2));

  // Sequential frame after f2 enables trail again
  renderer.updateFrame(f3, 2, 2);
  last = gl._draws.at(-1);
  assert.equal(last.uniforms.u_trail, 0.6);
  assert.deepEqual(Array.from(last.texCur), Array.from(f3));
  assert.deepEqual(Array.from(last.texPrev), Array.from(f2));

  // Scrubbing / config-change updateFrame(..., { clearTrail: true }) disables trail immediately
  renderer.updateFrame(f0, 2, 2, { clearTrail: true });
  last = gl._draws.at(-1);
  assert.equal(last.uniforms.u_trail, 0.0);
  assert.deepEqual(Array.from(last.texCur), Array.from(f0));

  // Also test 3D mode respects _hasPrevFrame -> u_trail = 0.0
  renderer.mode = "3d";
  renderer.render();
  last = gl._draws.at(-1);
  assert.equal(last.kind, "3d");
  assert.equal(last.uniforms.u_trail, 0.0);

  // reset() clears state and uploads neutral 128 to texCur
  renderer.mode = "2d";
  renderer.reset();
  last = gl._draws.at(-1);
  assert.equal(last.uniforms.u_trail, 0.0);
  assert.deepEqual(Array.from(last.texCur), [128, 128, 128, 128]);
  assert.equal(renderer.latestData, null);
});

// =========================================================================
// Test 3: Issues #1, #2, #5, #8 — MoERoutingRenderer (no pathways, hybrid dense+MoE, trails, 3D slabs/beacon)
// =========================================================================
test("MoERoutingRenderer removes pathways, guards hybrid dense layers, clears trails, and renders 3D slabs/beacon", () => {
  installGlobalEnv();
  const ops = [];
  const canvas = new MockElement("canvas");
  canvas._ctx2d = createMock2DContext(ops);
  canvas._rect = { left: 0, top: 0, width: 400, height: 300 };

  let lastHover = null;
  let clickedExpert = null;
  let clickedLayer = null;
  const renderer = new MoERoutingRenderer(canvas, {
    onHover: (info) => {
      lastHover = info;
    },
    onExpertClick: (l, e) => {
      clickedExpert = { l, e };
    },
    onLayerClick: (l) => {
      clickedLayer = l;
    },
  });

  // Issue #1: showPathways removed
  assert.equal("showPathways" in renderer, false);

  // Hybrid 4-layer model: layers 0 & 2 are dense, layers 1 & 3 are MoE (E=4, K=2)
  const mkHybridFrame = (step, l1Exp, l3Exp, scale = 1.0) => ({
    meta: {
      step,
      n_layers: 4,
      n_experts: 4,
      moe: {
        n_experts: 4,
        top_k: 2,
        moe_layers: [1, 3],
        scoring_func: scale !== 1.0 ? "sigmoid" : "softmax",
        routed_scaling_factor: scale,
        topk_indices: [[], l1Exp, [], l3Exp],
        topk_weights: [[], [0.7 * scale, 0.3 * scale], [], [0.6 * scale, 0.4 * scale]],
        layer_entropy: [0.0, 0.4, 0.0, 0.5],
        layer_turnover: [0.0, 0.2, 0.0, 0.3],
      },
    },
    router: new Uint8Array(16),
  });

  // Corrupt cumulative counts on dense layer 0 with 999 to confirm dense layers cannot inflate cumulativeMax
  const cum = new Int32Array(16);
  cum[0] = 999; // dense layer 0
  cum[1 * 4 + 2] = 4; // MoE layer 1, expert 2
  cum[3 * 4 + 1] = 2; // MoE layer 3, expert 1

  const f0 = mkHybridFrame(0, [0, 1], [2, 3], 2.5);
  renderer.setFrame(f0, cum, 4);

  // Dense layers must remain 0 in curActiveMap and excluded from cumulativeMax
  assert.equal(renderer.topK, 2);
  assert.equal(renderer.cumulativeMax, 4);
  for (let e = 0; e < 4; e++) {
    assert.equal(renderer.curActiveMap[0 * 4 + e], 0);
    assert.equal(renderer.curActiveMap[2 * 4 + e], 0);
  }
  assert.ok(Math.abs(renderer.curActiveMap[1 * 4 + 0] - 1.75) < 1e-6);

  // Sequential step builds trail in prevActiveMap
  const f1 = mkHybridFrame(1, [2, 3], [0, 1], 2.5);
  renderer.setFrame(f1, cum, 5);
  assert.ok(renderer.prevActiveMap[1 * 4 + 0] > 0, "Sequential step should carry phosphor trail");

  // Dragging trail-slider to 0 hides baked MoE trails immediately without needing a new frame
  ops.length = 0;
  renderer.trail = 0.55;
  renderer.render();
  const dormantWithTrail = ops.filter((o) => o.op === "fillRect" && o.fillStyle === "rgba(16, 22, 35, 0.52)").length;
  ops.length = 0;
  renderer.trail = 0.0;
  renderer.render();
  const dormantWithoutTrail = ops.filter((o) => o.op === "fillRect" && o.fillStyle === "rgba(16, 22, 35, 0.52)").length;
  assert.ok(
    dormantWithoutTrail > dormantWithTrail,
    `Expected trail=0 to revert baked trail cells to dormant (${dormantWithoutTrail} vs ${dormantWithTrail})`
  );
  renderer.trail = 0.55;

  // clearTrail() zeroes prevActiveMap AND prevents next setFrame from carrying f1 into prevActiveMap
  renderer.clearTrail();
  assert.equal(renderer.prevActiveMap.every((v) => v === 0), true);
  renderer.setFrame(f0, cum, 5);
  assert.equal(renderer.prevActiveMap.every((v) => v === 0), true);

  // setFrame with { clearTrail: true } also clears prevActiveMap
  renderer.setFrame(f1, cum, 5); // sequential builds trail again
  assert.ok(renderer.prevActiveMap.some((v) => v > 0));
  renderer.setFrame(f0, cum, 5, { clearTrail: true });
  assert.equal(renderer.prevActiveMap.every((v) => v === 0), true);

  // Hover & click on dense layer 0 vs MoE layer 1
  const { padTop, padLeft, plotW, plotH } = renderer._get2DLayout(400, 300);
  const yDense0 = padTop + 0.5 * (plotH / 4);
  const yMoe1 = padTop + 1.5 * (plotH / 4);
  const xExp2 = padLeft + 2.5 * (plotW / 4);

  canvas.dispatchEvent({ type: "mousemove", clientX: xExp2, clientY: yDense0 });
  assert.deepEqual(lastHover, { layer: 0, expert: -1, isDense: true });

  canvas.dispatchEvent({ type: "click", clientX: xExp2, clientY: yDense0 });
  assert.equal(clickedLayer, 0);
  assert.equal(clickedExpert, null);

  canvas.dispatchEvent({ type: "mousemove", clientX: xExp2, clientY: yMoe1 });
  assert.equal(lastHover.layer, 1);
  assert.equal(lastHover.expert, 2);
  assert.equal(lastHover.isDense, false);

  canvas.dispatchEvent({ type: "click", clientX: xExp2, clientY: yMoe1 });
  assert.deepEqual(clickedExpert, { l: 1, e: 2 });

  // 3D mode on L=48 alternating hybrid (decoder_sparse_step=2, odd layers are MoE):
  // Ensure MoE slabs are drawn (not skipped!) and pinned gold beacon ring renders when dormant & in heatmap mode
  const moeLayers48 = [];
  const topkIdx48 = [];
  const topkW48 = [];
  for (let l = 0; l < 48; l++) {
    if (l % 2 === 1) {
      moeLayers48.push(l);
      topkIdx48.push([0, 1]);
      topkW48.push([0.6, 0.4]);
    } else {
      topkIdx48.push([]);
      topkW48.push([]);
    }
  }
  const f48 = {
    meta: {
      step: 0,
      n_layers: 48,
      n_experts: 8,
      moe: {
        n_experts: 8,
        top_k: 2,
        moe_layers: moeLayers48,
        topk_indices: topkIdx48,
        topk_weights: topkW48,
        layer_entropy: new Array(48).fill(0.3),
        layer_turnover: new Array(48).fill(0.1),
      },
    },
    router: new Uint8Array(48 * 8),
  };
  renderer.mode = "3d";
  renderer.pinnedExpert = { layer: 3, expert: 5 }; // dormant expert 5 on MoE layer 3
  ops.length = 0;
  renderer.setFrame(f48, new Int32Array(48 * 8), 1, { clearTrail: true });

  // Count solid MoE slabs (non-dashed stroke with rgba(70, 96, 138, ...))
  const moeSlabStrokes = ops.filter(
    (o) => o.op === "stroke" && o.strokeStyle.startsWith("rgba(70, 96, 138") && o.dash.length === 0
  );
  assert.ok(moeSlabStrokes.length >= 20, `Expected MoE slabs drawn on L=48 hybrid, got ${moeSlabStrokes.length}`);

  // Confirm gold beacon ring drawn for dormant pinned expert in 3D
  const beaconStroke = ops.filter((o) => o.op === "stroke" && o.strokeStyle === "#ffe66d");
  assert.equal(beaconStroke.length, 1, "Expected gold beacon ring for dormant pinned expert in 3D");

  // Also in 3D Session Heatmap mode, gold beacon ring remains visible
  renderer.displayMode = "heatmap";
  ops.length = 0;
  renderer.render();
  const beaconHeatmap = ops.filter((o) => o.op === "stroke" && o.strokeStyle === "#ffe66d");
  assert.equal(beaconHeatmap.length, 1, "Expected gold beacon ring in 3D heatmap mode");

  // reset() clears frame and buffers
  renderer.reset();
  assert.equal(renderer.currentFrame, null);
  assert.equal(renderer.curActiveMap.every((v) => v === 0), true);
  assert.equal(renderer.prevActiveMap.every((v) => v === 0), true);
});

// =========================================================================
// Test 4: Issues #4 & #7 — LogitLensRenderer cascade zoom/pan sync + Grid labels & step
// =========================================================================
test("LogitLensRenderer synchronizes cascade zoom/pan with DOM rail math and renders Grid input+sampled labels", () => {
  const { win } = installGlobalEnv();
  const ops = [];
  const canvas = new MockElement("canvas");
  canvas._ctx2d = createMock2DContext(ops);
  canvas._rect = { left: 0, top: 0, width: 600, height: 482 }; // padTop=24, padBottom=58 => plotH=400!

  const vpEvents = [];
  const renderer = new LogitLensRenderer(canvas, {
    onViewportChange: (vp) => vpEvents.push(vp),
  });

  // Wheel & drag before any lens frame is loaded must be no-ops
  canvas.dispatchEvent({ type: "wheel", deltaY: -100, clientX: 200, clientY: 200 });
  assert.equal(renderer.zoomY, 1.0);
  assert.equal(vpEvents.length, 0);

  const L = 40;
  const makeLensFrame = (step, tokenText, targetId, targetText, sampledId, sampledText) => ({
    meta: {
      step,
      token_index: step,
      token_text: tokenText,
      sampled_token: { id: sampledId, text: sampledText, prob: 0.25, sample_prob: 0.4, rank: 2 },
      logit_lens: {
        target_id: targetId,
        target_text: targetText,
        crystallize_layer: L - 5,
        topk_tokens: Array.from({ length: L }, () => [targetText, sampledText, "x", "y"]),
        topk_ids: Array.from({ length: L }, () => [targetId, sampledId, 90, 91]),
        topk_probs: Array.from({ length: L }, () => [0.55, 0.25, 0.1, 0.05]),
        target_probs: Array.from({ length: L }, (_, i) => (i + 1) / L),
        target_ranks: Array.from({ length: L }, (_, i) => (i >= L - 5 ? 1 : 2)),
        entropy: Array.from({ length: L }, () => 1.2),
        kl_to_final: Array.from({ length: L }, () => 0.4),
      },
    },
  });

  // Step 300 simulates post-ring-buffer-eviction frame at array index 0
  const frames = [
    makeLensFrame(300, "Hello", 10, " world", 11, " there"),
    makeLensFrame(301, " there", 12, "!", 12, "!"),
  ];
  renderer.setState(frames, 1);

  // Zoom in via wheel events at mid-plot
  for (let i = 0; i < 6; i++) {
    canvas.dispatchEvent({ type: "wheel", deltaY: -120, clientX: 200, clientY: 224 });
  }
  assert.ok(renderer.zoomY > 2.0, `Expected zoomY > 2, got ${renderer.zoomY}`);
  assert.ok(vpEvents.length === 6);

  // Pan vertically by dragging -80px (should use plotH = 400)
  const panBefore = renderer.panY;
  canvas.dispatchEvent({ type: "mousedown", clientX: 200, clientY: 200 });
  win.dispatchEvent({ type: "mousemove", clientX: 200, clientY: 120 });
  win.dispatchEvent({ type: "mouseup" });
  const expectedPan = Math.min(1 - 1 / renderer.zoomY, panBefore + (80 / 400) * (1 / renderer.zoomY));
  assert.ok(Math.abs(renderer.panY - expectedPan) < 1e-6);

  // Verify exact 1:1 geometric sync between DOM #layer-rail-track transform and canvas _hitTest!
  // In DOM: viewport starts at padTop=24 with height plotH=400.
  // Track has height = zoomY * plotH and transform translateY(-panY * trackH).
  // Therefore layer l center in viewport is ((l + 0.5) / L - panY) * zoomY * plotH.
  const { padTop, plotH } = renderer._getLayout(600, 482);
  assert.equal(padTop, 24);
  assert.equal(plotH, 400);
  let checkedVisible = 0;
  for (let l = 0; l < L; l++) {
    const domCenterY = padTop + ((l + 0.5) / L - renderer.panY) * renderer.zoomY * plotH;
    if (domCenterY > padTop + 1 && domCenterY < padTop + plotH - 1) {
      const hit = renderer._hitTest(150, domCenterY);
      assert.ok(hit, `Expected hit at layer ${l}`);
      assert.equal(hit.layer, l, `Rail label L${l} misaligned with canvas hit L${hit.layer}`);
      checkedVisible += 1;
    }
  }
  assert.ok(checkedVisible >= 10, `Should verify multiple visible zoomed layers, got ${checkedVisible}`);

  // resetView() resets zoom/pan and emits viewport change
  renderer.resetView();
  assert.equal(renderer.zoomY, 1.0);
  assert.equal(renderer.panY, 0.0);
  assert.deepEqual(vpEvents.at(-1), { displayMode: "cascade", zoomY: 1.0, panY: 0.0 });

  // Switch to Grid mode: verify _hitTest reports frame.meta.step (300, NOT frameIdx 0) + sampled token
  renderer.displayMode = "grid";
  ops.length = 0;
  renderer.render();
  const gridHit = renderer._hitTest(50, padTop + 5);
  assert.equal(gridHit.mode, "grid");
  assert.equal(gridHit.frameIdx, 0);
  assert.equal(gridHit.step, 300);
  assert.equal(gridHit.tokenText, "Hello");
  assert.equal(gridHit.targetId, 10);
  assert.equal(gridHit.targetText, " world");
  assert.equal(gridHit.sampledId, 11);
  assert.equal(gridHit.sampledText, " there");

  // Verify Grid renders both input token and "→" sampled token with amber highlight when sampled != argmax
  const drawnTexts = ops.filter((o) => o.op === "fillText");
  assert.ok(drawnTexts.some((t) => t.text === "Hello"));
  assert.ok(
    drawnTexts.some((t) => t.text.includes("→") && t.text.includes("there") && t.fillStyle === "#ffbe3c"),
    "Expected amber-highlighted sampled token label in Grid mode"
  );
});

// =========================================================================
// Test 5: End-to-End app.js Controller Integration Test (Issues #1-#8)
// =========================================================================
test("app.js wires hybrid rail/inspector, pending source/norm cues, logit badges, BOS toggle, and zoomable rail", async () => {
  const { doc } = installGlobalEnv();

  // Parse real index.html to register every ID and segmented control button into mock DOM
  const html = fs.readFileSync(path.join(STATIC_DIR, "index.html"), "utf-8");
  assert.ok(!html.includes("moe-pathways-toggle"), "Removed pathways toggle must stay absent");
  assert.ok(html.includes("layer-rail-track"));
  assert.ok(html.includes("NEXT-TOKEN PROBS"));

  const mkId = (tag, id, extra = {}) => {
    const el = new MockElement(tag, id);
    Object.assign(el, extra);
    if (tag === "canvas") {
      el._rect = { left: 0, top: 0, width: 600, height: 482 };
      if (id === "neuron-canvas") el._gl2 = createMockWebGL2Context();
      else el._ctx2d = createMock2DContext();
    }
    return doc.register(el);
  };

  const ids = [
    ["span", "model-badge"],
    ["strong", "stat-tps"],
    ["strong", "stat-ms"],
    ["span", "stat-neurons-label"],
    ["strong", "stat-neurons"],
    ["div", "metric-moe-routing"],
    ["strong", "stat-moe"],
    ["strong", "stat-step"],
    ["div", "conn-pill"],
    ["span", "conn-label"],
    ["form", "prompt-form"],
    ["input", "prompt-input"],
    ["div", "preset-group"],
    ["button", "btn-stop"],
    ["button", "btn-pause"],
    ["button", "btn-step"],
    ["select", "speed-select", { value: "12" }],
    ["input", "history-scrubber", { value: "0" }],
    ["button", "btn-live"],
    ["h2", "primary-panel-title"],
    ["span", "neuron-dims-label"],
    ["button", "steer-active-pill"],
    ["div", "neuron-hud"],
    ["span", "legend-bar"],
    ["span", "legend-lo"],
    ["span", "legend-hi"],
    ["div", "layer-rail"],
    ["div", "layer-rail-viewport"],
    ["div", "layer-rail-track"],
    ["canvas", "neuron-canvas"],
    ["canvas", "moe-canvas"],
    ["canvas", "lens-canvas"],
    ["canvas", "sae-canvas"],
    ["button", "btn-sae-modal"],
    ["div", "sae-modal-backdrop"],
    ["button", "btn-close-sae"],
    ["button", "btn-unload-sae"],
    ["span", "sae-active-badge"],
    ["div", "sae-modal-status"],
    ["div", "sae-presets-grid"],
    ["form", "custom-sae-form"],
    ["input", "custom-sae-repo"],
    ["input", "custom-sae-file"],
    ["input", "custom-sae-layer"],
    ["input", "custom-sae-np-model"],
    ["input", "custom-sae-np-source"],
    ["button", "btn-load-custom-sae"],
    ["div", "view-mode-group"],
    ["button", "btn-auto-orbit"],
    ["div", "moe-display-group"],
    ["div", "lens-display-group"],
    ["div", "sae-display-group"],
    ["select", "lens-metric-select", { value: "prob" }],
    ["div", "topology-group"],
    ["div", "norm-group"],
    ["select", "colormap-select", { value: "cyber" }],
    ["label", "gain-slider-wrap"],
    ["label", "gate-slider-wrap"],
    ["label", "trail-slider-wrap"],
    ["input", "gain-slider", { value: "1.35" }],
    ["input", "threshold-slider", { value: "0.06" }],
    ["input", "trail-slider", { value: "0.55" }],
    ["button", "btn-brush-toggle"],
    ["button", "btn-reset-view"],
    ["div", "brush-toolbar"],
    ["input", "brush-radius-slider", { value: "4" }],
    ["span", "brush-radius-val"],
    ["label", "brush-strength-wrap"],
    ["input", "brush-strength-slider", { value: "3.0" }],
    ["span", "brush-strength-val"],
    ["span", "brush-status"],
    ["button", "btn-clear-steer"],
    ["span", "attn-scope-label"],
    ["select", "attn-layer-select", { value: "-1" }],
    ["select", "attn-head-select", { value: "mean" }],
    ["div", "head-strip-wrap"],
    ["div", "head-strip"],
    ["label", "hide-sink-wrap"],
    ["span", "hide-sink-label"],
    ["input", "hide-sink-toggle", { checked: true }],
    ["input", "attn-min-slider", { value: "0.025" }],
    ["canvas", "arc-canvas"],
    ["div", "token-rail"],
    ["div", "transcript-body"],
    ["span", "transcript-hint"],
    ["h2", "logits-panel-title"],
    ["button", "logits-lens-pill"],
    ["span", "logits-hint"],
    ["div", "logits-list"],
    ["div", "lens-sparkline-wrap"],
    ["span", "lens-sparkline-meta"],
    ["canvas", "lens-sparkline"],
    ["div", "spikes-list"],
    ["h2", "inspector-panel-title"],
    ["span", "inspector-panel-hint"],
    ["div", "moe-inspector-tabs"],
    ["div", "moe-telemetry-box"],
    ["strong", "moe-entropy-val"],
    ["div", "moe-entropy-bar"],
    ["strong", "moe-turnover-val"],
    ["div", "moe-turnover-bar"],
    ["div", "sae-telemetry-box"],
    ["strong", "sae-l0-val"],
    ["div", "sae-l0-bar"],
    ["strong", "sae-fve-val"],
    ["div", "sae-fve-bar"],
    ["div", "sae-steer-strip"],
    ["span", "sae-steer-label"],
    ["button", "btn-clear-sae-steer"],
    ["div", "pinned-expert-bar"],
    ["span", "pinned-expert-label"],
    ["button", "btn-clear-expert"],
  ];
  for (const [tag, id, extra] of ids) mkId(tag, id, extra);

  const mkSeg = (dataKey, dataVal, id = "") => {
    const el = new MockElement("button", id);
    el.className = "seg-btn";
    el.dataset[dataKey] = dataVal;
    return doc.register(el);
  };
  mkSeg("viewMode", "2d");
  mkSeg("viewMode", "3d");
  const btnExperts = mkSeg("source", "experts", "btn-source-experts");
  const btnMlp = mkSeg("source", "mlp", "btn-source-mlp");
  const btnResidual = mkSeg("source", "residual");
  const btnLens = mkSeg("source", "logit_lens", "btn-source-lens");
  const btnSae = mkSeg("source", "sae", "btn-source-sae");
  mkSeg("moeDisplay", "current");
  mkSeg("moeDisplay", "heatmap");
  const btnLensCascade = mkSeg("lensDisplay", "cascade");
  const btnLensGrid = mkSeg("lensDisplay", "grid");
  mkSeg("saeDisplay", "concepts");
  mkSeg("saeDisplay", "timeline");
  mkSeg("topology", "index");
  const btnTopoWeights = mkSeg("topology", "weights");
  const btnTopoCoact = mkSeg("topology", "coact");
  const btnNormDelta = mkSeg("norm", "delta");
  const btnNormRaw = mkSeg("norm", "raw");
  mkSeg("brushMode", "excite");
  mkSeg("brushMode", "suppress");
  mkSeg("brushMode", "ablate");
  mkSeg("brushMode", "erase");
  mkSeg("moeTab", "hot");
  const btnTabLayer = mkSeg("moeTab", "layer");
  const btnTabNeurons = mkSeg("moeTab", "neurons");

  // Mock WebSocket
  const sentMessages = [];
  let activeWs = null;
  class MockWebSocket {
    static OPEN = 1;
    constructor(url) {
      this.url = url;
      this.readyState = 1;
      this.binaryType = "";
      activeWs = this;
    }
    send(msg) {
      sentMessages.push(JSON.parse(msg));
    }
  }
  globalThis.WebSocket = MockWebSocket;

  // Map browser-style /static/*.js imports to filesystem URLs
  const hooks = module.registerHooks({
    resolve(specifier, context, nextResolve) {
      if (specifier.startsWith("/static/")) {
        return {
          url: pathToFileURL(path.join(STATIC_DIR, specifier.slice("/static/".length))).href,
          shortCircuit: true,
        };
      }
      return nextResolve(specifier, context);
    },
  });

  try {
    await import(pathToFileURL(path.join(STATIC_DIR, "app.js")).href + `?t=${Date.now()}`);
  } finally {
    hooks.deregister();
  }

  assert.ok(activeWs, "app.js should open a WebSocket connection");

  // 1. Send model_info for a 4-layer hybrid MoE (dense: 0,2; MoE: 1,3)
  activeWs.onmessage({
    data: JSON.stringify({
      type: "model_info",
      model: {
        model_id: "hybrid-moe-test",
        n_layers: 4,
        n_heads: 2,
        mlp_dim: 8,
        hidden_dim: 4,
        is_moe: true,
        n_experts: 4,
        moe_top_k: 2,
        moe_layers: [1, 3],
        has_logit_lens: true,
        device: "cpu",
      },
    }),
  });

  // 2. Send session_start with token0_is_special = false (no BOS prefix)
  activeWs.onmessage({
    data: JSON.stringify({
      type: "session_start",
      prompt_tokens: ["Hello", " world"],
      token0_is_special: false,
      token0_is_bos: false,
    }),
  });
  assert.equal(doc.getElementById("hide-sink-toggle").checked, false);
  assert.equal(doc.getElementById("hide-sink-label").textContent, "Hide Token 0");

  // 3. Send binary frame 0 (captured source="residual", norm="delta", scaled MoE weights, sampled outside Top-5)
  const makeFrameBuf = (step, tokText, src = "residual", norm = "delta") => {
    const neurons = new Uint8Array(4 * 4).fill(step === 0 ? 220 : 180);
    const attn = new Uint8Array(4 * 2 * 2);
    for (let i = 0; i < attn.length; i += 2) {
      attn[i] = 240;
      attn[i + 1] = 15;
    }
    const router = new Uint8Array(4 * 4);
    const meta = {
      step,
      is_prompt: step === 0,
      token_index: step === 0 ? 1 : 1 + step,
      token_id: 100 + step,
      token_text: tokText,
      source: src,
      neuron_source: src,
      norm_mode: norm,
      n_layers: 4,
      n_neurons: 4,
      n_heads: 2,
      attn_len: 2,
      attn_offset: 0,
      step_ms: 5.0,
      tok_per_sec: 100.0,
      layer_stats: Array.from({ length: 4 }, (_, l) => ({
        layer: l,
        l2: 1.0,
        peak: 2.0,
        active_pct: 50.0,
      })),
      top_neurons: [{ layer: 1, neuron: 2, z: 3.2, raw: 1.5 }],
      top_logits: [
        { id: 10, text: " alpha", prob: 0.45 },
        { id: 11, text: " beta", prob: 0.25 },
        { id: 12, text: " gamma", prob: 0.15 },
        { id: 13, text: " delta", prob: 0.08 },
        { id: 14, text: " eps", prob: 0.04 },
      ],
      sampled_token: { id: 99, text: " rare", prob: 0.012, sample_prob: 0.2, rank: 8 },
      moe: {
        n_experts: 4,
        top_k: 2,
        moe_layers: [1, 3],
        scoring_func: "sigmoid",
        routed_scaling_factor: 2.5,
        topk_indices: [[], [0, 1], [], [2, 3]],
        topk_weights: [[], [1.375, 1.125], [], [1.5, 1.0]],
        layer_entropy: [0.0, 0.42, 0.0, 0.35],
        layer_turnover: [0.0, 0.2, 0.0, 0.3],
        mean_entropy: 0.385,
        mean_turnover: 0.25,
        hot_experts: [{ layer: 1, expert: 0, count: 1, pct: 100.0 }],
      },
      logit_lens: {
        target_id: 10,
        target_text: " alpha",
        crystallize_layer: 2,
        topk_tokens: Array.from({ length: 4 }, () => [" alpha", " beta", " gamma", " delta"]),
        topk_ids: Array.from({ length: 4 }, () => [10, 11, 12, 13]),
        topk_probs: Array.from({ length: 4 }, () => [0.45, 0.25, 0.15, 0.08]),
        target_probs: [0.1, 0.25, 0.4, 0.45],
        target_ranks: [4, 2, 1, 1],
        entropy: [2.0, 1.6, 1.2, 1.1],
        kl_to_final: [1.5, 0.8, 0.2, 0.0],
      },
    };
    return packBinaryFrame(meta, neurons, attn, router);
  };

  activeWs.onmessage({ data: makeFrameBuf(0, " world", "residual", "delta") });

  // Issue #3: Checking hide-sink toggle displays masked sink mass inline in scope label
  const hideSinkEl = doc.getElementById("hide-sink-toggle");
  hideSinkEl.checked = true;
  hideSinkEl.dispatchEvent({ type: "change" });
  const scopeText = doc.getElementById("attn-scope-label").textContent;
  assert.ok(
    scopeText.includes("Token 0 hidden (94.1%)"),
    `Expected masked Token 0 mass in scope label, got: ${scopeText}`
  );

  // Issue #2: Hybrid rail must mark dense layer 0 with .dense-layer and width 0% (NOT 100%!)
  const railChildren = doc.getElementById("layer-rail-track").children;
  assert.equal(railChildren.length, 4);
  assert.equal(railChildren[0].classList.contains("dense-layer"), true);
  assert.equal(railChildren[0].querySelector(".layer-energy-fill").style.width, "0%");
  assert.ok(railChildren[0].title.includes("Dense MLP"));
  assert.equal(railChildren[1].classList.contains("dense-layer"), false);
  // Issue #8: Layer rail tooltip formats scaled weight 1.375 as "1.375" (NOT "137.5%")
  assert.ok(railChildren[1].title.includes("1.375"), `Got tooltip: ${railChildren[1].title}`);
  assert.ok(!railChildren[1].title.includes("137.5%"));

  // Click Layer K tab -> defaults to first MoE layer (L1), formats scaled weight numerically
  btnTabLayer.dispatchEvent({ type: "click" });
  const expertRows = doc.getElementById("spikes-list").children;
  assert.equal(expertRows.length, 2);
  assert.equal(expertRows[0].querySelector(".expert-val").textContent, "1.375");

  // Select dense layer 0 -> gauges show Dense (L0) / — and Layer K tab explains dense MLP
  railChildren[0].dispatchEvent({ type: "click" });
  assert.equal(doc.getElementById("moe-entropy-val").textContent, "Dense (L0)");
  assert.equal(doc.getElementById("moe-turnover-val").textContent, "—");
  assert.ok(doc.getElementById("spikes-list").children[0].textContent.includes("dense MLP layer"));
  // Deselect layer 0
  railChildren[0].dispatchEvent({ type: "click" });

  // Issue #4: NEXT-TOKEN PROBS appends outside-Top-5 sampled token with #8 badge + MAX badge on argmax
  assert.equal(doc.getElementById("logits-panel-title").textContent, "NEXT-TOKEN PROBS");
  const logitRows = doc.getElementById("logits-list").children;
  assert.equal(logitRows.length, 6, "Expected 5 raw Top-5 rows + 1 outside-Top-5 sampled row");
  assert.equal(logitRows[0].classList.contains("target-match"), true);
  assert.equal(logitRows[5].classList.contains("sampled-outside"), true);
  assert.ok(logitRows[5].innerHTML.includes("#8"));

  // Issue #6 & #5: Switch from Experts to MLP + Raw while viewing cached residual/delta frame
  const gl = doc.getElementById("neuron-canvas")._gl2;
  const uploadsBeforeSwitch = gl._uploads.length;
  btnMlp.dispatchEvent({ type: "click" });
  btnNormRaw.dispatchEvent({ type: "click" });
  // Same-frame guard must avoid uploading/swapping neuron textures again!
  assert.equal(gl._uploads.length, uploadsBeforeSwitch, "Switching source/norm on cached frame must not re-upload/swap textures");
  // Header honestly displays RESIDUAL (delta) + pending cue next: MLP (raw)
  const dimsText = doc.getElementById("neuron-dims-label").textContent;
  assert.ok(dimsText.includes("RESIDUAL (delta)"), `Expected captured source in header, got: ${dimsText}`);
  assert.ok(dimsText.includes("next: MLP (raw)"), `Expected pending cue in header, got: ${dimsText}`);
  // Toolbar buttons: active on captured (residual/delta), pending on queued (mlp/raw)
  assert.equal(btnResidual.classList.contains("active"), true);
  assert.equal(btnMlp.classList.contains("pending"), true);
  assert.equal(btnNormDelta.classList.contains("active"), true);
  assert.equal(btnNormRaw.classList.contains("pending"), true);

  // Next frame arrives with mlp/raw: neuronConfigChanged clears trail (u_trail = 0.0) & clears pending cue
  activeWs.onmessage({ data: makeFrameBuf(1, " rare", "mlp", "raw") });
  assert.equal(gl._draws.at(-1).uniforms.u_trail, 0.0, "Config change across frames must clear trail");
  assert.ok(doc.getElementById("neuron-dims-label").textContent.includes("MLP (raw)"));
  assert.equal(btnMlp.classList.contains("active"), true);
  assert.equal(btnMlp.classList.contains("pending"), false);

  // Sequential frame with matching mlp/raw enables trail; scrubbing backward clears trail cleanly
  activeWs.onmessage({ data: makeFrameBuf(2, " next", "mlp", "raw") });
  assert.equal(gl._draws.at(-1).uniforms.u_trail, 0.55, "Sequential matching frame should render trail");
  const scrubber = doc.getElementById("history-scrubber");
  scrubber.value = "0";
  scrubber.dispatchEvent({ type: "input" });
  assert.equal(gl._draws.at(-1).uniforms.u_trail, 0.0, "Scrubbing backward must clear trail");
  // Restore view to frame 1 (captured mlp/raw) for top-neuron click test below
  scrubber.value = "1";
  scrubber.dispatchEvent({ type: "input" });
  assert.equal(gl._draws.at(-1).uniforms.u_trail, 0.0);

  // Issue #7: Logit Lens Cascade wheel zoom syncs #layer-rail-track height/transform and .rail-zoomed
  btnLens.dispatchEvent({ type: "click" });
  const lensCanvas = doc.getElementById("lens-canvas");
  for (let i = 0; i < 4; i++) {
    lensCanvas.dispatchEvent({ type: "wheel", deltaY: -120, clientX: 200, clientY: 200 });
  }
  const rail = doc.getElementById("layer-rail");
  const track = doc.getElementById("layer-rail-track");
  assert.equal(rail.classList.contains("lens-aligned"), true);
  assert.equal(rail.classList.contains("rail-zoomed"), true);
  assert.notEqual(track.style.height, "100%");
  assert.ok(track.style.transform.startsWith("translateY("));

  // Switching to Grid mode resets rail track cleanly
  btnLensGrid.dispatchEvent({ type: "click" });
  assert.equal(track.style.height, "100%");
  assert.equal(track.style.transform, "translateY(0)");
  assert.equal(rail.classList.contains("rail-zoomed"), false);

  // Issue #6: Top-neuron click while in logit_lens switches to displayed frame's captured neuron source ("mlp")
  btnLensCascade.dispatchEvent({ type: "click" });
  btnTabNeurons.dispatchEvent({ type: "click" });
  const spikeBtn = doc.getElementById("spikes-list").children[0];
  sentMessages.length = 0;
  spikeBtn.dispatchEvent({ type: "click" });
  assert.ok(
    sentMessages.some((m) => m.type === "config" && m.source === "mlp"),
    `Expected top-neuron click to switch source to frame's captured "mlp", got ${JSON.stringify(sentMessages)}`
  );
  assert.equal(track.style.height, "100%");

  // Cortical Topology: clicking Weights sends WS topology request, applying returned perm updates header
  sentMessages.length = 0;
  btnTopoWeights.dispatchEvent({ type: "click" });
  assert.ok(
    sentMessages.some((m) => m.type === "topology" && m.mode === "weights"),
    `Expected WS topology request, got ${JSON.stringify(sentMessages)}`
  );
  const fakePerm = new Int32Array([3, 2, 1, 0]);
  const b64Perm = Buffer.from(fakePerm.buffer).toString("base64");
  activeWs.onmessage({
    data: JSON.stringify({
      type: "topology",
      mode: "weights",
      source: "mlp",
      n_layers: 4,
      n_neurons: 4,
      shared_across_layers: true,
      perm_i32_b64: b64Perm,
    }),
  });
  assert.ok(doc.getElementById("neuron-dims-label").textContent.includes("CORTICAL (WEIGHTS)"));

  // Steering Brush: toggle Brush ON, drag canvas to paint, verify WS steer paint + pill + Clear All
  const btnBrush = doc.getElementById("btn-brush-toggle");
  btnBrush.dispatchEvent({ type: "click" });
  assert.equal(doc.getElementById("brush-toolbar").classList.contains("hidden"), false);
  const neuronCanvas = doc.getElementById("neuron-canvas");
  sentMessages.length = 0;
  neuronCanvas.dispatchEvent({ type: "mousedown", clientX: 50, clientY: 50, button: 0 });
  assert.ok(
    sentMessages.some((m) => m.type === "steer" && m.op === "paint" && m.entries.length > 0),
    `Expected WS steer paint message, got ${JSON.stringify(sentMessages)}`
  );
  // With reversed cortical perm [3,2,1,0], painting slot 0 must steer canonical neuron 3!
  const paintMsg = sentMessages.find((m) => m.type === "steer" && m.op === "paint");
  assert.ok(
    paintMsg.entries.some((e) => e.neuron === 3),
    `Expected cortical brush paint at slot 0 to steer canonical neuron 3, got ${JSON.stringify(paintMsg.entries)}`
  );
  assert.equal(doc.getElementById("steer-active-pill").classList.contains("hidden"), false);

  sentMessages.length = 0;
  doc.getElementById("btn-clear-steer").dispatchEvent({ type: "click" });
  assert.ok(sentMessages.some((m) => m.type === "steer" && m.op === "clear"));
  assert.equal(doc.getElementById("steer-active-pill").classList.contains("hidden"), true);

  // Art Studio mode auto-configures 3D Hologram + Auto-Orbit + 6 scene presets
  activeWs.onmessage({
    data: JSON.stringify({
      type: "model_info",
      model: {
        mode: "art",
        model_id: "Neural Scope Art Studio",
        n_layers: 32,
        mlp_dim: 8192,
        hidden_dim: 2048,
        n_heads: 16,
        is_moe: true,
        n_experts: 128,
        moe_top_k: 8,
        moe_layers: Array.from({ length: 32 }, (_, i) => i),
        has_logit_lens: true,
        has_topology: true,
        has_steering: true,
        device: "procedural-3d-sdf",
      },
    }),
  });
  assert.equal(doc.getElementById("preset-group").children.length, 6);
  assert.equal(doc.getElementById("btn-auto-orbit").classList.contains("active"), true);
  assert.ok(doc.getElementById("primary-panel-title").textContent.includes("3D VOLUMETRIC HOLOGRAM"));
});

// =========================================================================
// Test 6: NeuronWebGLRenderer Cortical Permutation + 2D/3D Slab Raycast Brush
// =========================================================================
test("NeuronWebGLRenderer remaps cortical topology, preserves canonical IDs, and raycasts 3D slabs accurately", () => {
  installGlobalEnv();
  const canvas = new MockElement("canvas");
  const gl = createMockWebGL2Context();
  canvas._gl2 = gl;
  canvas._rect = { left: 0, top: 0, width: 600, height: 400 };
  canvas.width = 600;
  canvas.height = 400;

  let lastHover = null;
  const paintedBatches = [];
  const renderer = new NeuronWebGLRenderer(canvas, {
    onHover: (info) => {
      lastHover = info;
    },
    onBrushStroke: (entries) => {
      paintedBatches.push(entries);
    },
  });

  // 2 layers x 4 neurons: canonical values [10, 20, 30, 250] on L0, [40, 50, 60, 240] on L1
  const data = new Uint8Array([10, 20, 30, 250, 40, 50, 60, 240]);
  renderer.updateFrame(data, 2, 4);

  // Apply reversed cortical permutation [3, 2, 1, 0] (shared across layers)
  renderer.setPermutation(new Int32Array([3, 2, 1, 0]), { shared: true, nLayers: 2, nNeurons: 4 });
  const lastDraw = gl._draws.at(-1);
  // Uploaded texture must be remapped to [250, 30, 20, 10, 240, 60, 50, 40] and trail cleared!
  assert.deepEqual(Array.from(lastDraw.texCur), [250, 30, 20, 10, 240, 60, 50, 40]);
  assert.equal(lastDraw.uniforms.u_trail, 0.0);

  // Hovering at display slot 0 (left edge, layer 0) must report canonical Neuron #3 with value (250-128)/127!
  canvas.dispatchEvent({ type: "mousemove", clientX: 20, clientY: 50 });
  assert.equal(lastHover.layer, 0);
  assert.equal(lastHover.displaySlot, 0);
  assert.equal(lastHover.neuron, 3);
  assert.equal(lastHover.mapped, true);
  assert.ok(Math.abs(lastHover.signed - (250 - 128) / 127) < 1e-6);

  // focusNeuron(0, 3) must place highlight beacon at displaySlot 0 (canonicalToDisplay(0, 3) === 0)
  renderer.focusNeuron(0, 3);
  assert.equal(gl._draws.at(-1).uniforms.u_highlightNeuron, 0);

  // 3D Analytic Slab Raycast: project center of layer 1 slab (u=0.5, v=0.5) using exact VS_3D math
  // and verify raycast3DSlab inverts back to u=0.5, v=0.5!
  renderer.mode = "3d";
  renderer.nLayers = 4;
  renderer.nNeurons = 512; // 128 x 4 slab
  renderer.selectedLayer = 1;
  renderer.yaw = -0.52;
  renderer.pitch = 0.46;

  // Forward VS_3D projection of (u=0.5, v=0.5) on layer 1 (q = (0, 0), pop = 0.14)
  const tL = (1 / 3) * 2.0 - 1.0;
  const px = 0.0;
  const py = -tL * 0.88;
  const pz = 0.14;
  const cy = Math.cos(renderer.yaw), sy = Math.sin(renderer.yaw);
  const r1x = px * cy + pz * sy;
  const r1y = py;
  const r1z = -px * sy + pz * cy;
  const cp = Math.cos(renderer.pitch), sp = Math.sin(renderer.pitch);
  const r2x = r1x;
  const r2y = r1y * cp - r1z * sp;
  const r2z = r1y * sp + r1z * cp;
  const zCam = r2z + 3.15;
  const aspect = 600 / 400;
  const ndcX = (r2x * 1.65) / (zCam * aspect);
  const ndcY = (r2y * 1.65) / zCam;
  const clientX = ((ndcX + 1.0) * 0.5) * 600;
  const clientY = ((1.0 - ndcY) * 0.5) * 400;

  const hit = renderer.raycast3DSlab(clientX, clientY, 1);
  assert.ok(hit, "Expected 3D raycast to hit center of soloed layer 1 slab");
  assert.ok(Math.abs(hit.u - 0.5) < 1e-4, `Expected u≈0.5, got ${hit.u}`);
  assert.ok(Math.abs(hit.v - 0.5) < 1e-4, `Expected v≈0.5, got ${hit.v}`);

  // Painting in 3D mode at that exact slab center emits brush entries on layer 1!
  renderer.brushEnabled = true;
  renderer.brushMode = "ablate";
  renderer.brushRadius = 2;
  renderer.setPermutation(null);
  paintedBatches.length = 0;
  canvas.dispatchEvent({ type: "mousedown", clientX, clientY, button: 0 });
  assert.equal(paintedBatches.length, 1);
  assert.ok(paintedBatches[0].length >= 1);
  assert.equal(paintedBatches[0][0].layer, 1);
  assert.equal(paintedBatches[0][0].mode, "ablate");
});

// =========================================================================
// Test 7: Loop Transformer UI (Rail Brackets, Sibling Highlight, Loop Pass
// Dynamics, Coda Mode Toggle, Multi-Visit Pin Scope & Pass Boundaries)
// =========================================================================
test("app.js & renderers handle looped models: rail brackets, sibling highlights, Loop Pass Dynamics, Coda toggle, multi-visit pins, and pass switches", async () => {
  const { doc } = installGlobalEnv();

  const html = fs.readFileSync(path.join(STATIC_DIR, "index.html"), "utf-8");
  assert.ok(html.includes("panel-loop-dynamics"));
  assert.ok(html.includes("loop-passes-select"));
  assert.ok(html.includes("coda-lens-select"));
  assert.ok(html.includes("btn-pin-scope"));

  const mkId = (tag, id, extra = {}) => {
    const el = new MockElement(tag, id);
    Object.assign(el, extra);
    if (tag === "canvas") {
      el._rect = { left: 0, top: 0, width: 600, height: 480 };
      if (id === "neuron-canvas") el._gl2 = createMockWebGL2Context();
      else el._ctx2d = createMock2DContext();
    }
    return doc.register(el);
  };

  const ids = [
    ["span", "model-badge"],
    ["strong", "stat-tps"],
    ["strong", "stat-ms"],
    ["span", "stat-neurons-label"],
    ["strong", "stat-neurons"],
    ["div", "metric-moe-routing"],
    ["strong", "stat-moe"],
    ["strong", "stat-step"],
    ["div", "conn-pill"],
    ["span", "conn-label"],
    ["form", "prompt-form"],
    ["input", "prompt-input"],
    ["div", "preset-group"],
    ["button", "btn-stop"],
    ["button", "btn-pause"],
    ["button", "btn-step"],
    ["label", "loop-passes-wrap"],
    ["select", "loop-passes-select", { value: "3" }],
    ["select", "speed-select", { value: "4" }],
    ["input", "history-scrubber", { value: "0" }],
    ["button", "btn-live"],
    ["h2", "primary-panel-title"],
    ["span", "neuron-dims-label"],
    ["button", "steer-active-pill"],
    ["div", "neuron-hud"],
    ["span", "legend-bar"],
    ["span", "legend-lo"],
    ["span", "legend-hi"],
    ["div", "layer-rail"],
    ["div", "layer-rail-viewport"],
    ["div", "layer-rail-track"],
    ["canvas", "neuron-canvas"],
    ["canvas", "moe-canvas"],
    ["canvas", "lens-canvas"],
    ["canvas", "sae-canvas"],
    ["div", "view-mode-group"],
    ["button", "btn-auto-orbit"],
    ["div", "moe-display-group"],
    ["div", "lens-display-group"],
    ["div", "sae-display-group"],
    ["select", "lens-metric-select", { value: "prob" }],
    ["select", "coda-lens-select", { value: "full_coda" }],
    ["div", "topology-group"],
    ["div", "norm-group"],
    ["select", "colormap-select", { value: "cyber" }],
    ["label", "gain-slider-wrap"],
    ["label", "gate-slider-wrap"],
    ["label", "trail-slider-wrap"],
    ["input", "gain-slider", { value: "1.35" }],
    ["input", "threshold-slider", { value: "0.06" }],
    ["input", "trail-slider", { value: "0.55" }],
    ["button", "btn-brush-toggle"],
    ["button", "btn-reset-view"],
    ["div", "brush-toolbar"],
    ["input", "brush-radius-slider", { value: "4" }],
    ["span", "brush-radius-val"],
    ["label", "brush-strength-wrap"],
    ["input", "brush-strength-slider", { value: "3.0" }],
    ["span", "brush-strength-val"],
    ["span", "brush-status"],
    ["button", "btn-clear-steer"],
    ["span", "attn-scope-label"],
    ["select", "attn-layer-select", { value: "-1" }],
    ["select", "attn-head-select", { value: "mean" }],
    ["div", "head-strip-wrap"],
    ["div", "head-strip"],
    ["label", "hide-sink-wrap"],
    ["span", "hide-sink-label"],
    ["input", "hide-sink-toggle", { checked: true }],
    ["input", "attn-min-slider", { value: "0.025" }],
    ["canvas", "arc-canvas"],
    ["div", "token-rail"],
    ["aside", "inspector-column"],
    ["div", "transcript-body"],
    ["span", "transcript-hint"],
    ["h2", "logits-panel-title"],
    ["button", "logits-lens-pill"],
    ["span", "logits-hint"],
    ["div", "logits-list"],
    ["div", "lens-sparkline-wrap"],
    ["span", "lens-sparkline-meta"],
    ["canvas", "lens-sparkline"],
    ["section", "panel-loop-dynamics"],
    ["button", "btn-loop-coda-mode"],
    ["span", "loop-panel-hint"],
    ["div", "loop-passes-list"],
    ["div", "spikes-list"],
    ["h2", "inspector-panel-title"],
    ["span", "inspector-panel-hint"],
    ["div", "moe-inspector-tabs"],
    ["div", "moe-telemetry-box"],
    ["strong", "moe-entropy-val"],
    ["div", "moe-entropy-bar"],
    ["strong", "moe-turnover-val"],
    ["div", "moe-turnover-bar"],
    ["div", "sae-telemetry-box"],
    ["div", "pinned-expert-bar"],
    ["span", "pinned-expert-label"],
    ["button", "btn-pin-scope"],
    ["button", "btn-clear-expert"],
  ];
  for (const [tag, id, extra] of ids) mkId(tag, id, extra);

  const mkSeg = (dataKey, dataVal, id = "") => {
    const el = new MockElement("button", id);
    el.className = "seg-btn";
    el.dataset[dataKey] = dataVal;
    return doc.register(el);
  };
  mkSeg("viewMode", "2d");
  mkSeg("viewMode", "3d");
  mkSeg("source", "experts", "btn-source-experts");
  mkSeg("source", "mlp", "btn-source-mlp");
  mkSeg("source", "residual");
  const btnLens = mkSeg("source", "logit_lens", "btn-source-lens");
  mkSeg("source", "sae", "btn-source-sae");
  mkSeg("moeDisplay", "current");
  mkSeg("moeDisplay", "heatmap");
  mkSeg("lensDisplay", "cascade");
  mkSeg("lensDisplay", "grid");
  mkSeg("saeDisplay", "concepts");
  mkSeg("saeDisplay", "timeline");
  mkSeg("topology", "index");
  mkSeg("norm", "delta");
  mkSeg("norm", "raw");
  mkSeg("brushMode", "excite");
  mkSeg("moeTab", "hot");
  const btnTabLayer = mkSeg("moeTab", "layer");
  mkSeg("moeTab", "neurons");

  const sentMessages = [];
  let activeWs = null;
  class MockWebSocket {
    static OPEN = 1;
    constructor(url) {
      this.url = url;
      this.readyState = 1;
      activeWs = this;
    }
    send(msg) {
      sentMessages.push(JSON.parse(msg));
    }
  }
  globalThis.WebSocket = MockWebSocket;

  const hooks = module.registerHooks({
    resolve(specifier, context, nextResolve) {
      if (specifier.startsWith("/static/")) {
        return {
          url: pathToFileURL(path.join(STATIC_DIR, specifier.slice("/static/".length))).href,
          shortCircuit: true,
        };
      }
      return nextResolve(specifier, context);
    },
  });

  try {
    await import(pathToFileURL(path.join(STATIC_DIR, "app.js")).href + `?loop=${Date.now()}`);
  } finally {
    hooks.deregister();
  }

  const buildLoopScheduleObj = (passes) => {
    // 8 physical layers: L0-L1 pre, L2-L5 looped x passes, L6-L7 coda
    const visit_map = [];
    const physical_to_visits = Array.from({ length: 8 }, () => []);
    const pass_boundaries = [];
    const pass_end_visits = [];
    let v = 0;
    for (let phys = 0; phys < 2; phys++) {
      visit_map.push({ visit: v, physical_layer: phys, pass_idx: 0, phase: "pre", label: `L0${phys}`, rail_label: `L0${phys}` });
      physical_to_visits[phys].push(v++);
    }
    for (let p = 0; p < passes; p++) {
      pass_boundaries.push(v);
      for (let phys = 2; phys < 6; phys++) {
        visit_map.push({
          visit: v,
          physical_layer: phys,
          pass_idx: p,
          phase: "loop",
          label: `L0${phys}·P${p + 1}`,
          rail_label: `P${p + 1}·0${phys}`,
        });
        physical_to_visits[phys].push(v++);
      }
      pass_end_visits.push(v - 1);
    }
    pass_boundaries.push(v);
    for (let phys = 6; phys < 8; phys++) {
      visit_map.push({ visit: v, physical_layer: phys, pass_idx: 0, phase: "post", label: `L0${phys}`, rail_label: `L0${phys}` });
      physical_to_visits[phys].push(v++);
    }
    return {
      is_looped: true,
      n_physical_layers: 8,
      n_layers: v,
      loop_start: 2,
      loop_end: 6,
      loop_num_passes: passes,
      block_size: 2,
      can_change_passes: true,
      pass_boundaries,
      pass_end_visits,
      visit_map,
      physical_to_visits,
    };
  };

  // 1. Standard non-looped model hides all loop UI elements
  activeWs.onmessage({
    data: JSON.stringify({
      type: "model_info",
      model: {
        model_id: "std-dense",
        mode: "demo",
        n_layers: 6,
        n_heads: 4,
        mlp_dim: 16,
        hidden_dim: 8,
        is_moe: false,
        is_looped: false,
        device: "cpu",
      },
    }),
  });
  assert.equal(doc.getElementById("panel-loop-dynamics").classList.contains("hidden"), true);
  assert.equal(doc.getElementById("inspector-column").classList.contains("has-loop-panel"), false);
  assert.equal(doc.getElementById("loop-passes-wrap").classList.contains("hidden"), true);
  assert.equal(doc.getElementById("layer-rail").classList.contains("loop-rail"), false);

  // 2. Switch to looped MoE model (8L x 3P = 16V, 8E Top-2)
  const loop3 = buildLoopScheduleObj(3);
  const makeLoopModelInfo = (passes, sched) => ({
    model_id: "Inkling-2-Mini-Test",
    mode: "demo_loop",
    n_physical_layers: 8,
    n_layers: sched.n_layers,
    n_heads: 4,
    mlp_dim: 16,
    hidden_dim: 8,
    is_moe: true,
    n_experts: 8,
    moe_top_k: 2,
    moe_layers: Array.from({ length: sched.n_layers }, (_, i) => i),
    is_looped: true,
    has_block_attn_res: true,
    has_message_gates: true,
    has_logit_lens: true,
    loop: sched,
    device: "demo-loop",
  });
  activeWs.onmessage({ data: JSON.stringify({ type: "model_info", model: makeLoopModelInfo(3, loop3) }) });

  assert.ok(doc.getElementById("model-badge").textContent.includes("8L × 3P (16V)"));
  assert.equal(doc.getElementById("panel-loop-dynamics").classList.contains("hidden"), false);
  assert.equal(doc.getElementById("inspector-column").classList.contains("has-loop-panel"), true);
  assert.equal(doc.getElementById("loop-passes-wrap").classList.contains("hidden"), false);
  assert.equal(doc.getElementById("layer-rail").classList.contains("loop-rail"), true);

  // Verify loop-aware rail classes, labels, boundaries, and sibling hover highlight!
  const railBars = doc.getElementById("layer-rail-track").children;
  assert.equal(railBars.length, 16);
  assert.equal(railBars[0].classList.contains("loop-phase-pre"), true);
  assert.equal(railBars[2].classList.contains("loop-pass-0"), true);
  assert.equal(railBars[2].classList.contains("loop-boundary"), true);
  assert.equal(railBars[2].children[0].textContent, "P1·02");
  assert.equal(railBars[6].classList.contains("loop-pass-1"), true);
  assert.equal(railBars[6].children[0].textContent, "P2·02");
  assert.equal(railBars[10].classList.contains("loop-pass-2"), true);
  assert.equal(railBars[14].classList.contains("loop-phase-post"), true);

  // Hovering visit 6 (L02·P2) highlights sibling visits 2, 6, 10!
  railBars[6].dispatchEvent({ type: "mouseenter" });
  assert.equal(railBars[2].classList.contains("loop-sibling"), true);
  assert.equal(railBars[6].classList.contains("loop-sibling"), true);
  assert.equal(railBars[10].classList.contains("loop-sibling"), true);
  assert.equal(railBars[0].classList.contains("loop-sibling"), false);
  railBars[6].dispatchEvent({ type: "mouseleave" });
  assert.equal(railBars[2].classList.contains("loop-sibling"), false);

  // 3. Stream 2 frames where expert E3 fires on visit 6 in frame 0 and on sibling visit 10 in frame 1
  activeWs.onmessage({
    data: JSON.stringify({
      type: "session_start",
      prompt_tokens: ["Loop", " test"],
      token0_is_special: true,
      token0_is_bos: false,
      model: makeLoopModelInfo(3, loop3),
    }),
  });

  const makeLoopFrame = (step, tokText, v6Exp, v10Exp) => {
    const L = 16;
    const neurons = new Uint8Array(L * 8).fill(140);
    const attn = new Uint8Array(L * 4 * 2).fill(120);
    const router = new Uint8Array(L * 8).fill(10);
    const topk_indices = Array.from({ length: L }, (_, l) =>
      l === 6 ? v6Exp : l === 10 ? v10Exp : [0, 1]
    );
    const topk_weights = Array.from({ length: L }, () => [4.5, 3.5]);
    const meta = {
      step,
      is_prompt: step === 0,
      token_index: step === 0 ? 1 : 1 + step,
      token_id: 200 + step,
      token_text: tokText,
      source: "residual",
      neuron_source: "residual",
      norm_mode: "delta",
      n_layers: L,
      n_neurons: 8,
      n_heads: 4,
      attn_len: 2,
      attn_offset: 0,
      step_ms: 8.0,
      tok_per_sec: 125.0,
      layer_stats: Array.from({ length: L }, (_, l) => ({ layer: l, l2: 1.0, peak: 2.0, active_pct: 40.0 })),
      top_neurons: [{ layer: 6, neuron: 1, z: 2.8, raw: 1.2 }],
      top_logits: [
        { id: 77, text: " return", prob: 0.91 },
        { id: 78, text: " the", prob: 0.06 },
      ],
      sampled_token: { id: 77, text: " return", prob: 0.91, sample_prob: 0.91, rank: 1 },
      moe: {
        n_experts: 8,
        top_k: 2,
        moe_layers: Array.from({ length: L }, (_, i) => i),
        scoring_func: "sigmoid",
        routed_scaling_factor: 8.0,
        topk_indices,
        topk_weights,
        layer_entropy: Array(L).fill(0.35),
        layer_turnover: Array(L).fill(0.25),
        mean_entropy: 0.35,
        mean_turnover: 0.25,
        hot_experts: [{ layer: 6, expert: 3, count: 1, pct: 50.0 }],
      },
      logit_lens: {
        target_id: 77,
        target_text: " return",
        crystallize_layer: 9,
        lens_mode: "block_final",
        topk_tokens: Array.from({ length: L }, (_, l) => (l >= 9 ? [" return", " the"] : [" the", " return"])),
        topk_ids: Array.from({ length: L }, (_, l) => (l >= 9 ? [77, 78] : [78, 77])),
        topk_probs: Array.from({ length: L }, (_, l) => (l >= 9 ? [0.78, 0.14] : [0.48, 0.24])),
        target_probs: Array.from({ length: L }, (_, l) => (l >= 9 ? 0.78 : 0.24)),
        target_ranks: Array.from({ length: L }, (_, l) => (l >= 9 ? 1 : 2)),
        entropy: Array(L).fill(0.3),
        kl_to_final: Array(L).fill(0.4),
      },
      loop: {
        num_passes: 3,
        loop_start: 2,
        loop_end: 6,
        coda_lens_mode: "block_final",
        pass_expert_turnover: [0.0, 0.5, 0.25],
        pass_residual_cosine: [1.0, 0.76, 0.93],
        pass_gate_open: [0.0, 0.48, 0.61],
        pass_forget_mean: [0.0, 0.14, 0.18],
        visit_gate_open: Array.from({ length: L }, (_, l) => (l >= 6 && l < 14 ? 0.5 : 0.0)),
        coda_lens: [
          { pass_idx: 0, visit: 5, mode: "block_final", top_ids: [78, 77], top_tokens: [" the", " return"], top_probs: [0.48, 0.24], target_rank: 2 },
          { pass_idx: 1, visit: 9, mode: "block_final", top_ids: [77, 78], top_tokens: [" return", " the"], top_probs: [0.74, 0.15], target_rank: 1 },
          { pass_idx: 2, visit: 13, mode: "block_final", top_ids: [77, 78], top_tokens: [" return", " the"], top_probs: [0.91, 0.06], target_rank: 1 },
        ],
      },
    };
    return packBinaryFrame(meta, neurons, attn, router);
  };

  activeWs.onmessage({ data: makeLoopFrame(0, " test", [3, 1], [0, 1]) });
  activeWs.onmessage({ data: makeLoopFrame(1, " return", [0, 1], [3, 2]) });

  // Verify NeuronWebGLRenderer received pass boundary uniforms
  const gl = doc.getElementById("neuron-canvas")._gl2;
  const lastDraw = gl._draws.at(-1);
  assert.equal(lastDraw.uniforms.u_numPassBounds, 4);
  assert.deepEqual(lastDraw.uniforms.u_passBounds.slice(0, 4), [2, 6, 10, 14]);

  // Verify Loop Pass Dynamics rendered 3 cards with Pass 2 flip arrow & Pass 3 lock
  const passCards = doc.getElementById("loop-passes-list").children;
  assert.equal(passCards.length, 3);
  assert.equal(passCards[0].querySelector(".loop-coda-flip"), null);
  assert.ok(passCards[1].querySelector(".loop-coda-flip"), "Pass 2 should show flip indicator when Top-1 shifts");
  assert.equal(passCards[2].querySelector(".loop-coda-tok").classList.contains("locked"), true);

  // Clicking Pass 2 card solos visit 9 (L05·P2)
  passCards[1].dispatchEvent({ type: "click" });
  assert.equal(doc.getElementById("attn-layer-select").value, "9");
  assert.ok(doc.getElementById("attn-scope-label").textContent.includes("L05·P2"));

  // Clicking Coda Mode pill cycles full_coda -> block_final and sends WS config
  sentMessages.length = 0;
  doc.getElementById("btn-loop-coda-mode").dispatchEvent({ type: "click" });
  assert.equal(doc.getElementById("coda-lens-select").value, "block_final");
  assert.equal(doc.getElementById("btn-loop-coda-mode").textContent, "Block-Final");
  assert.ok(sentMessages.some((m) => m.type === "config" && m.coda_lens_mode === "block_final"));

  // Switching to Logit Lens reveals #coda-lens-select
  btnLens.dispatchEvent({ type: "click" });
  assert.equal(doc.getElementById("coda-lens-select").classList.contains("hidden"), false);

  // Multi-visit pin scope: pin E003 on visit 6 (1/2 tok) -> toggle "All Passes" -> hits both frame 0 (v6) & frame 1 (v10) = 2/2 tok!
  railBars[6].dispatchEvent({ type: "click" });
  btnTabLayer.dispatchEvent({ type: "click" });
  // Click hot expert (L02·P2·E003) by switching back to hot tab
  doc.querySelectorAll('[data-moe-tab="hot"]')[0].dispatchEvent({ type: "click" });
  doc.getElementById("spikes-list").children[0].dispatchEvent({ type: "click" });
  const pinScopeBtn = doc.getElementById("btn-pin-scope");
  assert.equal(pinScopeBtn.classList.contains("hidden"), false);
  assert.equal(pinScopeBtn.textContent, "This Visit");
  assert.ok(doc.getElementById("pinned-expert-label").textContent.includes("1/2 tok"));

  pinScopeBtn.dispatchEvent({ type: "click" });
  assert.equal(pinScopeBtn.textContent, "All Passes");
  assert.ok(doc.getElementById("pinned-expert-label").textContent.includes("L02·AllP·E003"));
  assert.ok(doc.getElementById("pinned-expert-label").textContent.includes("2/2 tok"));

  // Dynamic pass-count change preserves user's custom prompt and rebuilds rail cleanly on session_start
  const promptInput = doc.getElementById("prompt-input");
  promptInput.value = "My custom loop prompt";
  const passSel = doc.getElementById("loop-passes-select");
  passSel.value = "2";
  passSel.dispatchEvent({ type: "change" });
  sentMessages.length = 0;
  doc.getElementById("prompt-form").dispatchEvent({ type: "submit" });
  const genMsg = sentMessages.find((m) => m.type === "generate");
  assert.equal(genMsg.loop_passes, 2);
  assert.equal(genMsg.coda_lens_mode, "block_final");

  // Also verify visit_map-only loopInfo (without physical_to_visits) still resolves sibling hover & All Passes pin scope
  const loop2 = buildLoopScheduleObj(2);
  delete loop2.physical_to_visits;
  activeWs.onmessage({
    data: JSON.stringify({
      type: "session_start",
      prompt_tokens: ["My", " custom"],
      token0_is_special: true,
      token0_is_bos: false,
      model: makeLoopModelInfo(2, loop2),
    }),
  });
  const rail2 = doc.getElementById("layer-rail-track").children;
  assert.equal(rail2.length, 12);
  rail2[6].dispatchEvent({ type: "mouseenter" });
  assert.equal(rail2[2].classList.contains("loop-sibling"), true);
  assert.equal(rail2[6].classList.contains("loop-sibling"), true);
  rail2[6].dispatchEvent({ type: "mouseleave" });
  assert.equal(promptInput.value, "My custom loop prompt", "Changing loop_passes must not overwrite user prompt");

  // Verify <|content_thinking|> / <|content_text|> transcript token styling
  const makeLoop2Frame = (step, tokText) => {
    const L2 = 12;
    const neurons = new Uint8Array(L2 * 8).fill(140);
    const attn = new Uint8Array(L2 * 4 * 2).fill(120);
    const router = new Uint8Array(L2 * 8).fill(10);
    const meta = {
      step,
      is_prompt: step === 0,
      token_index: step === 0 ? 1 : 1 + step,
      token_id: 300 + step,
      token_text: tokText,
      source: "residual",
      neuron_source: "residual",
      norm_mode: "delta",
      n_layers: L2,
      n_neurons: 8,
      n_heads: 4,
      attn_len: 2,
      attn_offset: 0,
      step_ms: 8.0,
      tok_per_sec: 125.0,
      layer_stats: Array.from({ length: L2 }, (_, l) => ({ layer: l, l2: 1.0, peak: 2.0, active_pct: 40.0 })),
      top_neurons: [],
      top_logits: [{ id: 77, text: "408", prob: 0.9 }],
      sampled_token: { id: 77, text: "408", prob: 0.9, sample_prob: 0.9, rank: 1 },
      moe: {
        n_experts: 8,
        top_k: 2,
        moe_layers: Array.from({ length: L2 }, (_, i) => i),
        topk_indices: Array.from({ length: L2 }, () => [0, 1]),
        topk_weights: Array.from({ length: L2 }, () => [4.5, 3.5]),
        layer_entropy: Array(L2).fill(0.3),
        layer_turnover: Array(L2).fill(0.2),
        mean_entropy: 0.3,
        mean_turnover: 0.2,
        hot_experts: [],
      },
    };
    return packBinaryFrame(meta, neurons, attn, router);
  };
  activeWs.onmessage({ data: makeLoop2Frame(0, " custom") });
  activeWs.onmessage({ data: makeLoop2Frame(1, "<|content_thinking|>") });
  activeWs.onmessage({ data: makeLoop2Frame(2, "hmm") });
  activeWs.onmessage({ data: makeLoop2Frame(3, "<|content_text|>") });
  activeWs.onmessage({ data: makeLoop2Frame(4, "408") });
  const txSpans = doc.getElementById("transcript-body").children;
  assert.equal(txSpans.length, 4);
  assert.equal(txSpans[0].classList.contains("tx-special"), true);
  assert.equal(txSpans[1].classList.contains("tx-think"), true);
  assert.equal(txSpans[2].classList.contains("tx-special"), true);
  assert.equal(txSpans[2].classList.contains("tx-think"), false);
  assert.equal(txSpans[3].classList.contains("tx-think"), false);
  assert.equal(txSpans[3].classList.contains("tx-special"), false);

  // Standalone drawLensSparkline draws dashed pass-boundary ticks when loopInfo is passed
  const sparkOps = [];
  const sparkCanvas = new MockElement("canvas");
  sparkCanvas._rect = { left: 0, top: 0, width: 200, height: 48 };
  sparkCanvas._ctx2d = createMock2DContext(sparkOps);
  drawLensSparkline(
    sparkCanvas,
    { target_probs: Array(16).fill(0.5), crystallize_layer: 10 },
    6,
    loop3
  );
  const dashedStrokes = sparkOps.filter((o) => o.op === "stroke" && o.dash && o.dash.length === 2);
  assert.ok(dashedStrokes.length >= 5, "Expected 4 loop pass ticks + 1 crystallization tick in sparkline");
});

