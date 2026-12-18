"""Universal Sparse Autoencoder (SAE) loader, GPU encoder, concept steering, and label cache.

Supports open-weight SAEs without heavy external interpretability frameworks:
- JumpReLU SAEs (Google DeepMind Gemma Scope & Gemma Scope 2: `.safetensors` or `.npz`)
- Standard ReLU / TopK / BatchTopK SAEs (SAELens `sae_weights.safetensors` + `cfg.json`,
  EleutherAI `sparsify`, community Qwen / Llama / GPT-2 SAEs)
- In-memory Toy SAE (works instantly on any loaded PyTorch model & layer for zero-download testing)
- Built-in Demo SAE (coherent human-labeled concept dictionary for `--demo` / `--demo-moe`)
- Async non-blocking Neuronpedia feature explanation lookup + local JSON label maps
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import threading
from typing import Any

import httpx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VALID_SAE_SOURCES = frozenset({"hf", "local", "toy", "demo"})
VALID_SAE_TARGETS = frozenset({"residual", "mlp"})
VALID_SAE_ARCHS = frozenset({"auto", "jumprelu", "relu", "topk"})
VALID_SAE_STEER_MODES = frozenset({"boost", "suppress", "ablate"})

# Curated open-weight SAE presets (Gemma Scope 2, Gemma Scope 1, and zero-download Toy SAE).
SAE_PRESETS: list[dict[str, Any]] = [
    {
        "id": "gs2-gemma3-1b-l13",
        "label": "Gemma Scope 2 · Gemma-3-1B-IT · L13 (16k)",
        "source": "hf",
        "repo_id": "google/gemma-scope-2-1b-it",
        "filename": "resid_post/layer_13_width_16k_l0_medium/params.safetensors",
        "layer": 13,
        "hook_target": "residual",
        "architecture": "jumprelu",
        "target_models": ["google/gemma-3-1b-it", "google/gemma-3-1b-pt"],
        "d_sae": 16384,
        "neuronpedia_model": "gemma-3-1b-it",
        "neuronpedia_source": "13-gemmascope-2-res-16k",
        "size_mb": 151,
        "notes": "Mid-layer semantic concepts (Neuronpedia labels)",
    },
    {
        "id": "gs2-gemma3-1b-l7",
        "label": "Gemma Scope 2 · Gemma-3-1B-IT · L07 (16k)",
        "source": "hf",
        "repo_id": "google/gemma-scope-2-1b-it",
        "filename": "resid_post/layer_7_width_16k_l0_medium/params.safetensors",
        "layer": 7,
        "hook_target": "residual",
        "architecture": "jumprelu",
        "target_models": ["google/gemma-3-1b-it", "google/gemma-3-1b-pt"],
        "d_sae": 16384,
        "neuronpedia_model": "gemma-3-1b-it",
        "neuronpedia_source": "7-gemmascope-2-res-16k",
        "size_mb": 151,
        "notes": "Early-mid lexical & syntactic features",
    },
    {
        "id": "gs2-gemma3-1b-l22",
        "label": "Gemma Scope 2 · Gemma-3-1B-IT · L22 (16k)",
        "source": "hf",
        "repo_id": "google/gemma-scope-2-1b-it",
        "filename": "resid_post/layer_22_width_16k_l0_medium/params.safetensors",
        "layer": 22,
        "hook_target": "residual",
        "architecture": "jumprelu",
        "target_models": ["google/gemma-3-1b-it", "google/gemma-3-1b-pt"],
        "d_sae": 16384,
        "neuronpedia_model": "gemma-3-1b-it",
        "neuronpedia_source": "22-gemmascope-2-res-16k",
        "size_mb": 151,
        "notes": "Late-layer output & tone concepts",
    },
    {
        "id": "gs2-gemma3-4b-l17",
        "label": "Gemma Scope 2 · Gemma-3-4B-IT · L17 (16k)",
        "source": "hf",
        "repo_id": "google/gemma-scope-2-4b-it",
        "filename": "resid_post/layer_17_width_16k_l0_medium/params.safetensors",
        "layer": 17,
        "hook_target": "residual",
        "architecture": "jumprelu",
        "target_models": ["google/gemma-3-4b-it", "google/gemma-3-4b-pt"],
        "d_sae": 16384,
        "neuronpedia_model": "gemma-3-4b-it",
        "neuronpedia_source": "17-gemmascope-2-res-16k",
        "size_mb": 335,
        "notes": "Mid-layer concepts for Gemma-3-4B (Neuronpedia labels)",
    },
    {
        "id": "gs1-gemma2-2b-l20",
        "label": "Gemma Scope · Gemma-2-2B · L20 (16k)",
        "source": "hf",
        "repo_id": "google/gemma-scope-2b-pt-res",
        "filename": "layer_20/width_16k/average_l0_71/params.npz",
        "layer": 20,
        "hook_target": "residual",
        "architecture": "jumprelu",
        "target_models": ["google/gemma-2-2b-it", "google/gemma-2-2b"],
        "d_sae": 16384,
        "neuronpedia_model": "gemma-2-2b",
        "neuronpedia_source": "20-gemmascope-res-16k",
        "size_mb": 302,
        "notes": "Classic Gemma-2-2B L20 concepts (Neuronpedia labels)",
    },
    {
        "id": "toy-auto",
        "label": "In-Memory Toy SAE (Current Model · Mid Layer)",
        "source": "toy",
        "repo_id": "in-memory-toy-sae",
        "filename": "",
        "layer": -1,
        "hook_target": "residual",
        "architecture": "topk",
        "target_models": [],
        "d_sae": 1024,
        "neuronpedia_model": None,
        "neuronpedia_source": None,
        "size_mb": 0,
        "notes": "Zero-download orthogonal TopK SAE matching active hidden_dim",
    },
]

# Built-in curated concepts for Demo / Toy mode so zero-download mode showcases the full SAE UI.
DEMO_SAE_CONCEPTS: list[tuple[int, str, tuple[str, ...]]] = [
    (104, "Attention head routing & key-query alignment", ("attention", "head", "arc", "query", "key", "sink")),
    (217, "Sparse Mixture-of-Experts gating & routing", ("moe", "expert", "rout", "top-8", "top-k", "sparse", "gate")),
    (389, "SwiGLU MLP activation & non-linear gating", ("swiglu", "mlp", "neuron", "silu", "ffn", "activ")),
    (512, "Python code syntax & data structures", ("def", "python", "import", "return", "array", "uint8", "buffer", "code")),
    (641, "Step-by-step chain-of-thought reasoning", ("think", "step", "first", "decompose", "therefore", "reason")),
    (778, "Mathematical formulas, entropy & probabilities", ("prob", "entropy", "kl", "softmax", "sum", "log", "ratio", "flop")),
    (905, "GPU hardware, VRAM & quantization kernels", ("gpu", "cuda", "vram", "4-bit", "nf4", "quant", "tensor", "kernel")),
    (1024, "Residual stream & layer-by-layer crystallization", ("layer", "residual", "stream", "logit", "lens", "norm", "crystall")),
    (1188, "Poetic metaphor & luminous visual imagery", ("glass", "orchestra", "luminous", "glow", "symphony", "light", "poetic", "switchboard")),
    (1340, "Causal intervention & activation steering", ("steer", "ablat", "excite", "suppress", "perturb", "causal", "clamp")),
    (1492, "Markdown formatting & structural punctuation", ("**", "##", "`", ":", "(", ")", "\n", "—", "•")),
    (1615, "Tokenization, vocabulary & next-token prediction", ("token", "predict", "vocab", "next", "logit", "rank", "sample")),
    (1777, "System performance, latency & streaming throughput", ("fast", "zero-copy", "ring", "stream", "latency", "speed", "ms", "real-time")),
    (1903, "Scientific explanation & technical exposition", ("explain", "trace", "how", "collaborate", "architecture", "mechanism", "compute")),
    (2048, "3D spatial geometry & volumetric topology", ("3d", "stack", "cortical", "map", "orbit", "helix", "torus", "galaxy", "slab")),
    (2211, "High-confidence syntactic continuation", ("the", "of", "to", "in", "and", "a", "for", "with", "that")),
]


@dataclass(frozen=True)
class SAESpec:
    """Validated specification for loading or hot-plugging a Sparse Autoencoder."""

    source: str = "hf"
    repo_id: str = ""
    filename: str = ""
    layer: int = -1  # -1 means auto-infer from config/filename or pick middle layer
    hook_target: str = "residual"
    architecture: str = "auto"
    top_k: int = 0
    d_sae: int = 1024  # Used for toy SAE
    neuronpedia_model: str | None = None
    neuronpedia_source: str | None = None
    labels_path: str | None = None

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> SAESpec:
        raw_source = str(payload.get("source", "hf")).strip().lower()
        if raw_source not in VALID_SAE_SOURCES:
            raise ValueError(
                f"Invalid SAE source {raw_source!r}; expected one of {sorted(VALID_SAE_SOURCES)}."
            )

        raw_target = str(payload.get("hook_target", "residual")).strip().lower()
        if raw_target not in VALID_SAE_TARGETS:
            raise ValueError(
                f"Invalid SAE hook_target {raw_target!r}; expected one of {sorted(VALID_SAE_TARGETS)}."
            )

        raw_arch = str(payload.get("architecture", "auto")).strip().lower()
        if raw_arch not in VALID_SAE_ARCHS:
            raise ValueError(
                f"Invalid SAE architecture {raw_arch!r}; expected one of {sorted(VALID_SAE_ARCHS)}."
            )

        repo_id = str(payload.get("repo_id", "")).strip()
        filename = str(payload.get("filename", "")).strip()
        if raw_source == "hf" and not repo_id:
            raise ValueError("repo_id is required when loading a Hugging Face SAE.")
        if raw_source == "local" and not (filename or repo_id):
            raise ValueError("filename (local path to .safetensors/.npz or dir) is required for source='local'.")

        raw_layer = payload.get("layer", -1)
        layer = int(raw_layer) if raw_layer is not None and str(raw_layer).strip() != "" else -1
        top_k = max(0, int(payload.get("top_k", 0) or 0))
        d_sae = max(32, min(131072, int(payload.get("d_sae", 1024) or 1024)))

        np_model = payload.get("neuronpedia_model")
        np_source = payload.get("neuronpedia_source")
        labels_path = payload.get("labels_path")

        return cls(
            source=raw_source,
            repo_id=repo_id,
            filename=filename,
            layer=layer,
            hook_target=raw_target,
            architecture=raw_arch,
            top_k=top_k,
            d_sae=d_sae,
            neuronpedia_model=str(np_model).strip() if np_model else None,
            neuronpedia_source=str(np_source).strip() if np_source else None,
            labels_path=str(labels_path).strip() if labels_path else None,
        )

    def display_label(self) -> str:
        if self.source == "toy":
            return f"Toy SAE (L{self.layer if self.layer >= 0 else 'mid'}, {self.d_sae}F)"
        if self.source == "demo":
            return "Demo SAE (16k simulated concepts)"
        base = self.repo_id or Path(self.filename).name
        if self.filename and self.source == "hf":
            short = Path(self.filename).parent.name or Path(self.filename).name
            return f"{base} · {short}"
        return base


@dataclass(frozen=True)
class SAESteerEntry:
    """Single concept-level causal steering directive for an SAE feature."""

    feature_id: int
    mode: str  # "boost" | "suppress" | "ablate"
    strength: float = 15.0
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_id": self.feature_id,
            "mode": self.mode,
            "strength": round(self.strength, 3),
            "label": self.label,
        }


class SAESteeringManager:
    """Thread-safe manager for live SAE concept-level causal steering interventions."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[int, SAESteerEntry] = {}

    def set_feature(
        self,
        feature_id: int,
        mode: str = "boost",
        strength: float = 15.0,
        label: str = "",
    ) -> dict[str, Any]:
        eff_mode = str(mode).strip().lower()
        if eff_mode not in VALID_SAE_STEER_MODES:
            raise ValueError(f"Invalid SAE steering mode {eff_mode!r}")
        fid = int(feature_id)
        if fid < 0:
            raise ValueError("feature_id must be non-negative")
        amp = max(0.0, min(500.0, float(strength)))
        with self._lock:
            self._entries[fid] = SAESteerEntry(
                feature_id=fid,
                mode=eff_mode,
                strength=0.0 if eff_mode == "ablate" else amp,
                label=str(label or ""),
            )
            return self._summary_unlocked()

    def remove_feature(self, feature_id: int) -> dict[str, Any]:
        with self._lock:
            self._entries.pop(int(feature_id), None)
            return self._summary_unlocked()

    def clear(self) -> dict[str, Any]:
        with self._lock:
            self._entries.clear()
            return self._summary_unlocked()

    def snapshot(self) -> tuple[SAESteerEntry, ...]:
        with self._lock:
            return tuple(self._entries.values())

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return self._summary_unlocked()

    def _summary_unlocked(self) -> dict[str, Any]:
        items = [e.to_dict() for e in sorted(self._entries.values(), key=lambda x: x.feature_id)]
        return {
            "active_count": len(items),
            "entries": items,
        }


class NeuronpediaLabelCache:
    """Async cached fetcher for human-readable SAE feature explanations from Neuronpedia."""

    def __init__(self, max_concurrency: int = 6) -> None:
        self._cache: dict[tuple[str, str, int], dict[str, str]] = {}
        self._in_flight: set[tuple[str, str, int]] = set()
        self._lock = threading.Lock()
        self._sem = asyncio.Semaphore(max_concurrency)

    def get_cached(self, np_model: str, np_source: str, feature_id: int) -> dict[str, str] | None:
        with self._lock:
            return self._cache.get((np_model, np_source, int(feature_id)))

    async def fetch_missing(
        self,
        np_model: str,
        np_source: str,
        feature_ids: list[int],
    ) -> dict[int, dict[str, str]]:
        """Fetch uncached Neuronpedia explanations concurrently without blocking inference."""
        to_fetch: list[int] = []
        with self._lock:
            for fid in feature_ids:
                key = (np_model, np_source, int(fid))
                if key not in self._cache and key not in self._in_flight:
                    self._in_flight.add(key)
                    to_fetch.append(int(fid))

        if not to_fetch:
            return {}

        resolved: dict[int, dict[str, str]] = {}
        timeout = httpx.Timeout(connect=5.0, read=8.0, write=5.0, pool=5.0)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:

            async def _fetch_one(fid: int) -> None:
                key = (np_model, np_source, fid)
                url = f"https://www.neuronpedia.org/api/feature/{np_model}/{np_source}/{fid}"
                web_url = f"https://www.neuronpedia.org/{np_model}/{np_source}/{fid}"
                entry = {"label": f"Feature #{fid}", "url": web_url}
                try:
                    async with self._sem:
                        resp = await client.get(url)
                    if resp.status_code == 200:
                        data = resp.json()
                        exps = data.get("explanations") or []
                        for exp in exps:
                            desc = str(exp.get("description") or "").strip()
                            if desc:
                                entry = {"label": desc, "url": web_url}
                                break
                except Exception:  # noqa: BLE001
                    # Cache fallback so we don't hammer unreachable hosts on every token
                    pass
                finally:
                    with self._lock:
                        self._cache[key] = entry
                        self._in_flight.discard(key)
                    resolved[fid] = entry

            await asyncio.gather(*(_fetch_one(fid) for fid in to_fetch), return_exceptions=True)

        return resolved


def _infer_layer_from_strings(*candidates: str | None) -> int | None:
    patterns = (
        r"layers?\.(\d+)",
        r"layer[_-](\d+)",
        r"blocks\.(\d+)",
        r"h\.(\d+)",
    )
    for text in candidates:
        if not text:
            continue
        for pat in patterns:
            m = re.search(pat, text)
            if m:
                return int(m.group(1))
    return None


def _pick_tensor(tensors: dict[str, torch.Tensor], *names: str) -> torch.Tensor | None:
    lower_map = {k.lower(): k for k in tensors}
    for name in names:
        if name in tensors:
            return tensors[name]
        lk = lower_map.get(name.lower())
        if lk is not None:
            return tensors[lk]
    return None


def _load_raw_state_dict(path: Path) -> dict[str, torch.Tensor]:
    suffix = path.suffix.lower()
    if suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path), device="cpu")
    if suffix == ".npz":
        data = np.load(str(path))
        return {k: torch.from_numpy(np.array(data[k])) for k in data.files}
    if suffix in (".pt", ".pth", ".bin"):
        obj = torch.load(str(path), map_location="cpu", weights_only=True)
        if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
            return {k: v for k, v in obj["state_dict"].items() if isinstance(v, torch.Tensor)}
        if isinstance(obj, dict):
            return {k: v for k, v in obj.items() if isinstance(v, torch.Tensor)}
        raise ValueError(f"Unsupported checkpoint container in {path.name}")
    raise ValueError(f"Unsupported SAE weights format: {path.suffix!r} (expected .safetensors, .npz, or .pt)")


def _load_optional_labels(path: str | None) -> dict[int, str]:
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    labels: dict[int, str] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            try:
                labels[int(k)] = str(v)
            except (TypeError, ValueError):
                continue
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and "index" in item and "description" in item:
                try:
                    labels[int(item["index"])] = str(item["description"])
                except (TypeError, ValueError):
                    continue
    return labels


class SparseAutoencoder(nn.Module):
    """Lightweight PyTorch Sparse Autoencoder supporting JumpReLU, ReLU, and TopK architectures."""

    def __init__(
        self,
        w_enc: torch.Tensor,
        b_enc: torch.Tensor,
        w_dec: torch.Tensor,
        b_dec: torch.Tensor,
        *,
        threshold: torch.Tensor | None = None,
        architecture: str = "relu",
        top_k: int = 0,
        apply_b_dec_to_input: bool = False,
        layer: int = 0,
        hook_target: str = "residual",
        sae_id: str = "custom-sae",
        repo_id: str = "",
        filename: str = "",
        neuronpedia_model: str | None = None,
        neuronpedia_source: str | None = None,
        static_labels: dict[int, str] | None = None,
    ) -> None:
        super().__init__()
        self.d_model = int(w_enc.shape[0])
        self.d_sae = int(w_enc.shape[1])
        arch_norm = str(architecture).strip().lower()
        self.architecture = "jumprelu" if arch_norm in ("jump_relu", "jumprelu") else arch_norm
        self.top_k = int(top_k)
        self.apply_b_dec_to_input = bool(apply_b_dec_to_input)
        self.layer = int(layer)
        self.hook_target = hook_target
        self.sae_id = sae_id
        self.repo_id = repo_id
        self.filename = filename
        self.neuronpedia_model = neuronpedia_model
        self.neuronpedia_source = neuronpedia_source
        self.static_labels: dict[int, str] = dict(static_labels or {})

        self.register_buffer("w_enc", w_enc.detach().contiguous(), persistent=False)
        self.register_buffer("b_enc", b_enc.detach().contiguous(), persistent=False)
        self.register_buffer("w_dec", w_dec.detach().contiguous(), persistent=False)
        self.register_buffer("b_dec", b_dec.detach().contiguous(), persistent=False)
        if threshold is not None:
            self.register_buffer("threshold", threshold.detach().contiguous(), persistent=False)
        else:
            self.threshold = None

        # Running session stats (CPU dicts / tensors, tiny overhead)
        self._session_counts: dict[int, int] = {}
        self._session_peaks: dict[int, float] = {}
        self._session_steps: int = 0

    def reset_session(self) -> None:
        self._session_counts.clear()
        self._session_peaks.clear()
        self._session_steps = 0

    def info(self) -> dict[str, Any]:
        return {
            "sae_id": self.sae_id,
            "repo_id": self.repo_id,
            "filename": self.filename,
            "layer": self.layer,
            "hook_target": self.hook_target,
            "architecture": self.architecture,
            "d_model": self.d_model,
            "d_sae": self.d_sae,
            "top_k": self.top_k,
            "neuronpedia_model": self.neuronpedia_model,
            "neuronpedia_source": self.neuronpedia_source,
            "has_neuronpedia": bool(self.neuronpedia_model and self.neuronpedia_source),
        }

    def label_for(self, feature_id: int) -> str | None:
        return self.static_labels.get(int(feature_id))

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode [..., d_model] activations into [..., d_sae] sparse feature activations."""
        x_f = x.to(device=self.w_enc.device, dtype=self.w_enc.dtype)
        if self.apply_b_dec_to_input:
            x_f = x_f - self.b_dec
        pre = torch.matmul(x_f, self.w_enc) + self.b_enc

        if self.architecture == "jumprelu" and self.threshold is not None:
            return F.relu(pre) * (pre > self.threshold).to(pre.dtype)

        acts = F.relu(pre)
        if self.architecture == "topk" and self.top_k > 0 and self.top_k < self.d_sae:
            vals, idx = torch.topk(acts, k=self.top_k, dim=-1)
            out = torch.zeros_like(acts)
            out.scatter_(-1, idx, vals)
            return out
        return acts

    @torch.no_grad()
    def decode(self, acts: torch.Tensor) -> torch.Tensor:
        """Reconstruct [..., d_model] activations from [..., d_sae] sparse features."""
        return torch.matmul(acts.to(device=self.w_dec.device, dtype=self.w_dec.dtype), self.w_dec) + self.b_dec

    @torch.no_grad()
    def compute_steering_delta(
        self,
        entries: tuple[SAESteerEntry, ...],
        x_1d: torch.Tensor,
    ) -> torch.Tensor | None:
        """Compute residual-space causal steering vector [d_model] from active SAE feature directives."""
        if not entries:
            return None
        delta = torch.zeros(self.d_model, device=self.w_dec.device, dtype=torch.float32)
        acts: torch.Tensor | None = None

        for entry in entries:
            if entry.feature_id < 0 or entry.feature_id >= self.d_sae:
                continue
            dec_vec = self.w_dec[entry.feature_id].float()
            if entry.mode == "boost":
                delta.add_(dec_vec, alpha=float(entry.strength))
            elif entry.mode == "suppress":
                delta.add_(dec_vec, alpha=-float(entry.strength))
            elif entry.mode == "ablate":
                if acts is None:
                    acts = self.encode(x_1d.reshape(1, -1)).reshape(-1)
                cur_val = float(acts[entry.feature_id].item())
                if cur_val > 0.0:
                    delta.add_(dec_vec, alpha=-cur_val)

        return delta.to(device=x_1d.device, dtype=x_1d.dtype)

    @torch.no_grad()
    def analyze_token(
        self,
        x_1d: torch.Tensor,
        *,
        top_k: int = 16,
        steering_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Encode a single token vector [d_model] on-device and return compact SAE telemetry."""
        x_row = x_1d.reshape(1, -1).to(device=self.w_enc.device, dtype=self.w_enc.dtype)
        acts = self.encode(x_row).reshape(-1)
        x_hat = self.decode(acts.unsqueeze(0)).reshape(-1).float()
        x_ref = x_row.reshape(-1).float()

        # Sparsity (L0) & reconstruction quality (FVE + cosine similarity)
        nz_mask = acts > 0
        l0 = int(nz_mask.sum().item())
        err_sq = float(torch.sum((x_ref - x_hat) ** 2).item())
        tot_sq = float(torch.sum((x_ref - x_ref.mean()) ** 2).item())
        fve = max(-1.0, min(1.0, 1.0 - err_sq / max(tot_sq, 1e-8)))
        recon_cos = float(
            F.cosine_similarity(x_ref.unsqueeze(0), x_hat.unsqueeze(0), dim=-1).item()
        )
        if not math.isfinite(recon_cos):
            recon_cos = 0.0

        k_eff = min(max(1, top_k), self.d_sae)
        top_vals, top_idx = torch.topk(acts.float(), k=k_eff)
        vals_list = top_vals.cpu().tolist()
        idx_list = top_idx.cpu().tolist()

        max_act = vals_list[0] if vals_list and vals_list[0] > 0 else 1.0
        self._session_steps += 1

        top_features: list[dict[str, Any]] = []
        for fid, val in zip(idx_list, vals_list):
            if val <= 0.0:
                continue
            self._session_counts[fid] = self._session_counts.get(fid, 0) + 1
            prev_peak = self._session_peaks.get(fid, 0.0)
            if val > prev_peak:
                self._session_peaks[fid] = val
            item: dict[str, Any] = {
                "id": int(fid),
                "act": round(float(val), 3),
                "norm": round(min(1.0, float(val) / max(max_act, 1e-6)), 4),
            }
            lbl = self.label_for(fid)
            if lbl:
                item["label"] = lbl
            top_features.append(item)

        # Hot features across the current generation session
        hot_ranked = sorted(
            self._session_counts.items(),
            key=lambda kv: (kv[1], self._session_peaks.get(kv[0], 0.0)),
            reverse=True,
        )[:16]
        hot_features: list[dict[str, Any]] = []
        for fid, count in hot_ranked:
            h_item: dict[str, Any] = {
                "id": int(fid),
                "count": int(count),
                "frac": round(float(count) / max(1, self._session_steps), 4),
                "peak": round(float(self._session_peaks.get(fid, 0.0)), 3),
            }
            lbl = self.label_for(fid)
            if lbl:
                h_item["label"] = lbl
            hot_features.append(h_item)

        payload: dict[str, Any] = {
            "sae_id": self.sae_id,
            "layer": self.layer,
            "hook_target": self.hook_target,
            "architecture": self.architecture,
            "d_sae": self.d_sae,
            "l0": l0,
            "fve": round(fve, 4),
            "recon_cos": round(recon_cos, 4),
            "top_features": top_features,
            "hot_features": hot_features,
            "neuronpedia_model": self.neuronpedia_model,
            "neuronpedia_source": self.neuronpedia_source,
        }
        if steering_summary and steering_summary.get("active_count", 0) > 0:
            payload["steering"] = steering_summary
        return payload


def build_toy_sae(
    d_model: int,
    *,
    d_sae: int = 1024,
    layer: int = 0,
    hook_target: str = "residual",
    top_k: int = 12,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
) -> SparseAutoencoder:
    """Create a deterministic unit-norm overcomplete TopK SAE in memory for instant zero-download use."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Unit-norm decoder dictionary rows [d_sae, d_model] and tied transpose encoder [d_model, d_sae]
    raw_dec = torch.randn((d_sae, d_model), generator=gen, dtype=torch.float32)
    w_dec = F.normalize(raw_dec, dim=-1)
    w_enc = w_dec.T.contiguous()
    b_enc = torch.zeros(d_sae, dtype=torch.float32)
    b_dec = torch.zeros(d_model, dtype=torch.float32)

    static_labels = {
        idx % d_sae: f"[Toy] {desc}" for idx, desc, _ in DEMO_SAE_CONCEPTS
    }

    sae = SparseAutoencoder(
        w_enc=w_enc.to(device=device, dtype=dtype),
        b_enc=b_enc.to(device=device, dtype=dtype),
        w_dec=w_dec.to(device=device, dtype=dtype),
        b_dec=b_dec.to(device=device, dtype=dtype),
        architecture="topk",
        top_k=min(top_k, d_sae),
        apply_b_dec_to_input=True,
        layer=layer,
        hook_target=hook_target,
        sae_id=f"Toy-SAE-L{layer}-{d_sae}F",
        repo_id="in-memory-toy-sae",
        static_labels=static_labels,
    )
    return sae


def load_sae_from_spec(
    spec: SAESpec,
    *,
    expected_d_model: int,
    n_layers: int,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SparseAutoencoder:
    """Load an SAE from Hugging Face, local disk, or in-memory toy generator."""
    eff_layer = spec.layer if spec.layer >= 0 else max(0, n_layers // 2)

    if spec.source in ("toy", "demo"):
        return build_toy_sae(
            expected_d_model,
            d_sae=spec.d_sae,
            layer=min(eff_layer, max(0, n_layers - 1)),
            hook_target=spec.hook_target,
            device=device,
            dtype=dtype,
        )

    cfg_meta: dict[str, Any] = {}
    weights_path: Path

    if spec.source == "local":
        raw_path = Path(spec.filename or spec.repo_id).expanduser().resolve()
        if raw_path.is_dir():
            for cand in ("params.safetensors", "sae_weights.safetensors", "params.npz", "sae_weights.pt"):
                if (raw_path / cand).is_file():
                    weights_path = raw_path / cand
                    break
            else:
                raise FileNotFoundError(f"No SAE weight file found in directory {raw_path}")
            for cfg_cand in ("config.json", "cfg.json"):
                if (raw_path / cfg_cand).is_file():
                    cfg_meta = json.loads((raw_path / cfg_cand).read_text(encoding="utf-8"))
                    break
        elif raw_path.is_file():
            weights_path = raw_path
            for cfg_cand in ("config.json", "cfg.json"):
                if (raw_path.parent / cfg_cand).is_file():
                    cfg_meta = json.loads((raw_path.parent / cfg_cand).read_text(encoding="utf-8"))
                    break
        else:
            raise FileNotFoundError(f"Local SAE path does not exist: {raw_path}")
    else:
        from huggingface_hub import hf_hub_download

        target_file = spec.filename.strip()
        if not target_file:
            target_file = "sae_weights.safetensors"
        elif not Path(target_file).suffix:
            # Directory prefix inside HF repo: try Gemma Scope 2 -> SAELens -> Gemma Scope 1
            base_dir = target_file.rstrip("/")
            downloaded = None
            last_err: Exception | None = None
            for cand in ("params.safetensors", "sae_weights.safetensors", "params.npz"):
                try:
                    downloaded = hf_hub_download(repo_id=spec.repo_id, filename=f"{base_dir}/{cand}")
                    target_file = f"{base_dir}/{cand}"
                    break
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
            if downloaded is None:
                raise FileNotFoundError(
                    f"Could not find SAE weights under {spec.repo_id}/{base_dir}: {last_err}"
                )
            weights_path = Path(downloaded)
        else:
            weights_path = Path(hf_hub_download(repo_id=spec.repo_id, filename=target_file))

        # Best-effort download of sibling config.json / cfg.json
        parent_prefix = str(Path(target_file).parent)
        parent_prefix = "" if parent_prefix == "." else parent_prefix
        for cfg_name in ("config.json", "cfg.json"):
            cfg_rel = f"{parent_prefix}/{cfg_name}" if parent_prefix else cfg_name
            try:
                cfg_dl = hf_hub_download(repo_id=spec.repo_id, filename=cfg_rel)
                cfg_meta = json.loads(Path(cfg_dl).read_text(encoding="utf-8"))
                break
            except Exception:  # noqa: BLE001
                continue

    tensors = _load_raw_state_dict(weights_path)

    w_enc = _pick_tensor(tensors, "w_enc", "W_enc", "encoder.weight")
    w_dec = _pick_tensor(tensors, "w_dec", "W_dec", "decoder.weight")
    b_enc = _pick_tensor(tensors, "b_enc", "encoder.bias")
    b_dec = _pick_tensor(tensors, "b_dec", "decoder.bias")
    threshold = _pick_tensor(tensors, "threshold", "log_threshold")

    if w_enc is None or w_dec is None:
        raise ValueError(
            f"SAE weights in {weights_path.name} missing encoder/decoder matrices. "
            f"Found keys: {sorted(tensors.keys())}"
        )

    # Normalize orientation to w_enc: [d_model, d_sae], w_dec: [d_sae, d_model]
    if w_enc.ndim != 2 or w_dec.ndim != 2:
        raise ValueError(f"Expected 2D encoder/decoder weights, got {w_enc.shape} and {w_dec.shape}")

    if expected_d_model > 0:
        if w_enc.shape[0] != expected_d_model and w_enc.shape[1] == expected_d_model:
            w_enc = w_enc.T.contiguous()
        if w_dec.shape[1] != expected_d_model and w_dec.shape[0] == expected_d_model:
            w_dec = w_dec.T.contiguous()
        if w_enc.shape[0] != expected_d_model:
            raise ValueError(
                f"SAE input dimension ({w_enc.shape[0]}) does not match loaded model "
                f"{spec.hook_target} dimension ({expected_d_model}). "
                f"Make sure you load a matching base model for this SAE."
            )
    else:
        # Infer orientation assuming overcomplete dictionary (d_sae >= d_model)
        if w_enc.shape[0] > w_enc.shape[1]:
            w_enc = w_enc.T.contiguous()
        if w_dec.shape[1] > w_dec.shape[0]:
            w_dec = w_dec.T.contiguous()

    d_model, d_sae = int(w_enc.shape[0]), int(w_enc.shape[1])
    if b_enc is None:
        b_enc = torch.zeros(d_sae, dtype=w_enc.dtype)
    if b_dec is None:
        b_dec = torch.zeros(d_model, dtype=w_dec.dtype)

    if threshold is not None and "log_threshold" in tensors and "threshold" not in tensors:
        threshold = torch.exp(threshold.float())

    # Resolve architecture & top_k
    arch = spec.architecture
    cfg_arch = str(cfg_meta.get("architecture", "")).lower()
    if arch == "auto":
        if threshold is not None or "jump" in cfg_arch:
            arch = "jumprelu"
        elif "topk" in cfg_arch or spec.top_k > 0 or cfg_meta.get("k") or cfg_meta.get("top_k"):
            arch = "topk"
        else:
            arch = "relu"

    eff_top_k = spec.top_k
    if eff_top_k <= 0 and arch == "topk":
        eff_top_k = int(cfg_meta.get("k") or cfg_meta.get("top_k") or 32)

    apply_b_dec_in = bool(cfg_meta.get("apply_b_dec_to_input", False))

    # Infer layer index if not explicitly supplied
    if spec.layer >= 0:
        resolved_layer = spec.layer
    else:
        inferred = _infer_layer_from_strings(
            str(cfg_meta.get("hf_hook_point_in", "")),
            str(cfg_meta.get("hook_name", "")),
            spec.filename,
            str(weights_path),
        )
        resolved_layer = inferred if inferred is not None else eff_layer
    if n_layers > 0:
        resolved_layer = max(0, min(n_layers - 1, resolved_layer))

    # Prefer fp32 for small-ish SAEs on CPU and match model dtype (or fp32) on CUDA
    target_dtype = dtype if torch.device(device).type != "cpu" else torch.float32
    if target_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        target_dtype = torch.float32

    static_labels = _load_optional_labels(spec.labels_path)
    sae_id = spec.display_label()

    return SparseAutoencoder(
        w_enc=w_enc.to(device=device, dtype=target_dtype),
        b_enc=b_enc.to(device=device, dtype=target_dtype),
        w_dec=w_dec.to(device=device, dtype=target_dtype),
        b_dec=b_dec.to(device=device, dtype=target_dtype),
        threshold=threshold.to(device=device, dtype=target_dtype) if threshold is not None else None,
        architecture=arch,
        top_k=eff_top_k,
        apply_b_dec_to_input=apply_b_dec_in,
        layer=resolved_layer,
        hook_target=spec.hook_target,
        sae_id=sae_id,
        repo_id=spec.repo_id,
        filename=spec.filename or str(weights_path.name),
        neuronpedia_model=spec.neuronpedia_model,
        neuronpedia_source=spec.neuronpedia_source,
        static_labels=static_labels,
    )


class DemoSAEAnalyzer:
    """Coherent simulated SAE concept analyzer for zero-download Demo & Demo-MoE modes."""

    def __init__(self, layer: int = 18, d_sae: int = 16384) -> None:
        self.layer = int(layer)
        self.d_sae = int(d_sae)
        self.sae_id = f"Demo-SAE-L{self.layer}-16k"
        self.hook_target = "residual"
        self.architecture = "jumprelu"
        self._counts: dict[int, int] = {}
        self._peaks: dict[int, float] = {}
        self._steps: int = 0

    def reset_session(self) -> None:
        self._counts.clear()
        self._peaks.clear()
        self._steps = 0

    def info(self) -> dict[str, Any]:
        return {
            "sae_id": self.sae_id,
            "repo_id": "demo-sae",
            "filename": "",
            "layer": self.layer,
            "hook_target": self.hook_target,
            "architecture": self.architecture,
            "d_model": 0,
            "d_sae": self.d_sae,
            "top_k": 0,
            "neuronpedia_model": None,
            "neuronpedia_source": None,
            "has_neuronpedia": False,
        }

    def analyze_demo_token(
        self,
        token_text: str,
        step: int,
        rng: np.random.Generator,
        steering_entries: tuple[SAESteerEntry, ...] = (),
        steering_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._steps += 1
        low = token_text.lower()
        steer_map = {e.feature_id: e for e in steering_entries}

        scored: list[tuple[float, int, str]] = []
        for fid, desc, keywords in DEMO_SAE_CONCEPTS:
            base = float(rng.uniform(0.15, 2.2))
            if any(kw in low for kw in keywords):
                base += float(rng.uniform(8.0, 18.0))
            elif (fid + step) % 5 == 0:
                base += float(rng.uniform(2.5, 6.5))

            se = steer_map.get(fid)
            if se is not None:
                if se.mode == "boost":
                    base += max(4.0, se.strength * 0.6)
                elif se.mode == "suppress":
                    base = max(0.0, base - se.strength * 0.6)
                elif se.mode == "ablate":
                    base = 0.0

            if base > 1.25:
                scored.append((base, fid, desc))

        # Include any custom steered feature IDs even if outside DEMO_SAE_CONCEPTS
        known_ids = {fid for fid, _, _ in DEMO_SAE_CONCEPTS}
        for fid, se in steer_map.items():
            if fid not in known_ids and se.mode == "boost":
                scored.append((max(5.0, se.strength * 0.8), fid, se.label or f"Feature #{fid}"))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_slice = scored[:12]
        max_act = top_slice[0][0] if top_slice else 1.0

        top_features: list[dict[str, Any]] = []
        for val, fid, desc in top_slice:
            self._counts[fid] = self._counts.get(fid, 0) + 1
            if val > self._peaks.get(fid, 0.0):
                self._peaks[fid] = val
            top_features.append(
                {
                    "id": int(fid),
                    "act": round(float(val), 3),
                    "norm": round(min(1.0, float(val) / max(max_act, 1e-6)), 4),
                    "label": desc,
                }
            )

        desc_lookup = {fid: desc for fid, desc, _ in DEMO_SAE_CONCEPTS}
        hot_ranked = sorted(
            self._counts.items(),
            key=lambda kv: (kv[1], self._peaks.get(kv[0], 0.0)),
            reverse=True,
        )[:16]
        hot_features = [
            {
                "id": int(fid),
                "count": int(cnt),
                "frac": round(float(cnt) / max(1, self._steps), 4),
                "peak": round(float(self._peaks.get(fid, 0.0)), 3),
                "label": desc_lookup.get(fid, f"Feature #{fid}"),
            }
            for fid, cnt in hot_ranked
        ]

        l0 = int(len(top_features) + rng.integers(24, 58))
        fve = round(float(np.clip(0.91 + rng.normal(0.0, 0.015), 0.82, 0.98)), 4)
        recon_cos = round(float(np.clip(0.96 + rng.normal(0.0, 0.008), 0.90, 0.995)), 4)

        payload: dict[str, Any] = {
            "sae_id": self.sae_id,
            "layer": self.layer,
            "hook_target": self.hook_target,
            "architecture": self.architecture,
            "d_sae": self.d_sae,
            "l0": l0,
            "fve": fve,
            "recon_cos": recon_cos,
            "top_features": top_features,
            "hot_features": hot_features,
            "neuronpedia_model": None,
            "neuronpedia_source": None,
        }
        if steering_summary and steering_summary.get("active_count", 0) > 0:
            payload["steering"] = steering_summary
        return payload
