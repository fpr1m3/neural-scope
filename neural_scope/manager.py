"""Runtime engine lifecycle manager & CUDA VRAM-safe model hot-swapping."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import gc
from typing import Any

from neural_scope.art_engine import ART_SCENES, ArtStudioEngine
from neural_scope.engine import (
    DemoInferenceEngine,
    DemoLoopMoEInferenceEngine,
    DemoMoEInferenceEngine,
    PyTorchInferenceEngine,
    build_tiny_loop_moe_model,
    build_tiny_qwen3_moe_model,
    build_tiny_qwen_model,
)
from neural_scope.sae import (
    SAE_PRESETS,
    DemoSAEAnalyzer,
    SAESpec,
    load_sae_from_spec,
)

VALID_MODES = frozenset(
    {"hf", "demo", "demo_moe", "demo_loop", "art", "tiny_test", "tiny_moe_test", "tiny_loop_test"}
)
VALID_DEVICES = frozenset({"auto", "cuda", "mps", "cpu"})
VALID_DTYPES = frozenset({"auto", "bf16", "fp16", "fp32"})

# Curated presets spanning Colab T4 (16 GB), L4 (24 GB), A100 (40/80 GB), and zero-download modes.
MODEL_PRESETS: list[dict[str, Any]] = [
    {
        "id": "inkling2-mini-4bit",
        "label": "Inkling 2 Mini (Looped MoE 4-bit)",
        "mode": "hf",
        "model_id": "thinkingmachines/Inkling-2-Mini",
        "dtype": "auto",
        "load_in_4bit": True,
        "arch": "Loop MoE · 24L×3P (48V) · 128E Top-8",
        "vram_gb": 14.0,
        "tier": "L4 (24 GB) / A100 / 4090",
    },
    {
        "id": "inkling2-varloop-4bit",
        "label": "Inkling 2 Mini VarLoop (Looped MoE 4-bit)",
        "mode": "hf",
        "model_id": "thinkingmachines/TML-d24-varloop-research",
        "dtype": "auto",
        "load_in_4bit": True,
        "arch": "VarLoop MoE · 24L×KP · 128E Top-8",
        "vram_gb": 14.0,
        "tier": "L4 (24 GB) / A100 / 4090",
    },
    {
        "id": "gemma3-1b-it",
        "label": "Gemma 3 1B Instruct (Gemma Scope 2 SAE)",
        "mode": "hf",
        "model_id": "google/gemma-3-1b-it",
        "dtype": "auto",
        "load_in_4bit": False,
        "arch": "Dense · 26L · 1,152H · SAE Ready",
        "vram_gb": 2.2,
        "tier": "T4 / L4 / A100 (HF token)",
    },
    {
        "id": "gemma2-2b-it",
        "label": "Gemma 2 2B Instruct (Gemma Scope SAE)",
        "mode": "hf",
        "model_id": "google/gemma-2-2b-it",
        "dtype": "auto",
        "load_in_4bit": False,
        "arch": "Dense · 26L · 2,304H · SAE Ready",
        "vram_gb": 5.2,
        "tier": "T4 / L4 / A100 (HF token)",
    },
    {
        "id": "granite-1b-moe",
        "label": "Granite 3.1 1B-A400M (MoE)",
        "mode": "hf",
        "model_id": "ibm-granite/granite-3.1-1b-a400m-instruct",
        "dtype": "auto",
        "load_in_4bit": False,
        "arch": "MoE · 24L × 32E Top-8",
        "vram_gb": 2.6,
        "tier": "T4 / L4 / A100 / CPU",
    },
    {
        "id": "qwen3-4b",
        "label": "Qwen3-4B Instruct (Dense)",
        "mode": "hf",
        "model_id": "Qwen/Qwen3-4B-Instruct-2507",
        "dtype": "auto",
        "load_in_4bit": False,
        "arch": "Dense · 36L × 9,728N",
        "vram_gb": 8.1,
        "tier": "T4 / L4 / A100",
    },
    {
        "id": "olmoe-1b-7b-4bit",
        "label": "OLMoE-1B-7B Instruct (MoE 4-bit)",
        "mode": "hf",
        "model_id": "allenai/OLMoE-1B-7B-0125-Instruct",
        "dtype": "auto",
        "load_in_4bit": True,
        "arch": "MoE · 16L × 64E Top-8",
        "vram_gb": 4.8,
        "tier": "T4 / L4 / A100",
    },
    {
        "id": "qwen3-8b-4bit",
        "label": "Qwen3-8B (Dense 4-bit)",
        "mode": "hf",
        "model_id": "Qwen/Qwen3-8B",
        "dtype": "auto",
        "load_in_4bit": True,
        "arch": "Dense · 36L · 4-bit NF4",
        "vram_gb": 6.0,
        "tier": "T4 / L4 / A100",
    },
    {
        "id": "qwen3-30b-a3b-4bit",
        "label": "Qwen3-30B-A3B (MoE 4-bit)",
        "mode": "hf",
        "model_id": "Qwen/Qwen3-30B-A3B",
        "dtype": "auto",
        "load_in_4bit": True,
        "arch": "MoE · 48L × 128E Top-8",
        "vram_gb": 16.2,
        "tier": "L4 (24 GB) / A100 / 4090",
    },
    {
        "id": "tiny-loop-test",
        "label": "Tiny PyTorch Loop MoE (In-Memory)",
        "mode": "tiny_loop_test",
        "model_id": "Inkling2Loop-Tiny-InMemory",
        "dtype": "fp32",
        "load_in_4bit": False,
        "arch": "PyTorch Loop · 8L×3P (16V) · 8E Top-2",
        "vram_gb": 0.1,
        "tier": "Instant · Zero download",
    },
    {
        "id": "tiny-moe-test",
        "label": "Tiny PyTorch MoE (In-Memory)",
        "mode": "tiny_moe_test",
        "model_id": "Qwen3-MoE-Tiny-InMemory",
        "dtype": "fp32",
        "load_in_4bit": False,
        "arch": "PyTorch · 6L × 16E Top-4",
        "vram_gb": 0.1,
        "tier": "Instant · Zero download",
    },
    {
        "id": "tiny-test",
        "label": "Tiny PyTorch Dense (In-Memory)",
        "mode": "tiny_test",
        "model_id": "Qwen3-Tiny-InMemory",
        "dtype": "fp32",
        "load_in_4bit": False,
        "arch": "PyTorch · 6L × 384N",
        "vram_gb": 0.1,
        "tier": "Instant · Zero download",
    },
    {
        "id": "demo-loop",
        "label": "Demo Loop MoE (Sim Inkling 2 Mini)",
        "mode": "demo_loop",
        "model_id": "Inkling-2-Mini (Demo Loop MoE)",
        "dtype": "auto",
        "load_in_4bit": False,
        "arch": "Sim Loop · 24L×3P (48V) · 128E Top-8",
        "vram_gb": 0.0,
        "tier": "Instant · Zero download",
    },
    {
        "id": "demo-moe",
        "label": "Demo MoE (Sim Qwen3-30B-A3B)",
        "mode": "demo_moe",
        "model_id": "Qwen3-30B-A3B (Demo MoE)",
        "dtype": "auto",
        "load_in_4bit": False,
        "arch": "Sim · 48L × 128E Top-8",
        "vram_gb": 0.0,
        "tier": "Instant · Zero download",
    },
    {
        "id": "demo",
        "label": "Demo Dense (Sim Qwen3-4B)",
        "mode": "demo",
        "model_id": "Qwen3-4B (Demo)",
        "dtype": "auto",
        "load_in_4bit": False,
        "arch": "Sim · 36L × 9,728N",
        "vram_gb": 0.0,
        "tier": "Instant · Zero download",
    },
    {
        "id": "art",
        "label": "3D Art Studio (Hologram)",
        "mode": "art",
        "model_id": "Art Studio",
        "dtype": "auto",
        "load_in_4bit": False,
        "art_scene": "torus_knot",
        "arch": "3D · 32L × 128×64V",
        "vram_gb": 0.0,
        "tier": "Instant · Zero download",
    },
]


@dataclass(frozen=True)
class EngineSpec:
    """Validated specification for instantiating an inference engine."""

    mode: str = "hf"
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507"
    device: str = "auto"
    dtype: str = "auto"
    load_in_4bit: bool = False
    art_scene: str = "torus_knot"

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> EngineSpec:
        raw_mode = str(payload.get("mode", "hf")).strip().lower().replace("-", "_")
        if raw_mode not in VALID_MODES:
            raise ValueError(
                f"Invalid mode {raw_mode!r}; expected one of {sorted(VALID_MODES)}."
            )

        raw_device = str(payload.get("device", "auto")).strip().lower()
        if raw_device not in VALID_DEVICES:
            raise ValueError(
                f"Invalid device {raw_device!r}; expected one of {sorted(VALID_DEVICES)}."
            )

        raw_dtype = str(payload.get("dtype", "auto")).strip().lower()
        if raw_dtype not in VALID_DTYPES:
            raise ValueError(
                f"Invalid dtype {raw_dtype!r}; expected one of {sorted(VALID_DTYPES)}."
            )

        model_id = str(payload.get("model_id", "")).strip()
        if raw_mode == "hf" and not model_id:
            raise ValueError("model_id is required when mode='hf'.")

        art_scene = str(payload.get("art_scene", "torus_knot")).strip()
        if raw_mode == "art" and art_scene not in ART_SCENES:
            raise ValueError(
                f"Invalid art_scene {art_scene!r}; expected one of {sorted(ART_SCENES.keys())}."
            )

        return cls(
            mode=raw_mode,
            model_id=model_id or raw_mode,
            device=raw_device,
            dtype=raw_dtype,
            load_in_4bit=bool(payload.get("load_in_4bit", False)),
            art_scene=art_scene if art_scene in ART_SCENES else "torus_knot",
        )

    def display_label(self) -> str:
        if self.mode == "hf":
            suffix = " (4-bit)" if self.load_in_4bit else ""
            return f"{self.model_id}{suffix}"
        if self.mode == "art":
            return f"Art Studio ({self.art_scene})"
        return self.mode


def build_engine(spec: EngineSpec) -> Any:
    """Instantiate an inference engine from a validated EngineSpec."""
    if spec.mode == "art":
        return ArtStudioEngine(default_scene=spec.art_scene)
    if spec.mode == "demo_loop":
        return DemoLoopMoEInferenceEngine()
    if spec.mode == "demo_moe":
        return DemoMoEInferenceEngine()
    if spec.mode == "demo":
        return DemoInferenceEngine()
    if spec.mode == "tiny_loop_test":
        model, tok = build_tiny_loop_moe_model()
        return PyTorchInferenceEngine(
            model_id="Inkling2Loop-Tiny-InMemory",
            device=spec.device,
            dtype="fp32",
            model=model,
            tokenizer=tok,
        )
    if spec.mode == "tiny_moe_test":
        model, tok = build_tiny_qwen3_moe_model()
        return PyTorchInferenceEngine(
            model_id="Qwen3-MoE-Tiny-InMemory",
            device=spec.device,
            dtype="fp32",
            model=model,
            tokenizer=tok,
        )
    if spec.mode == "tiny_test":
        model, tok = build_tiny_qwen_model()
        return PyTorchInferenceEngine(
            model_id="Qwen3-Tiny-InMemory",
            device=spec.device,
            dtype="fp32",
            model=model,
            tokenizer=tok,
        )
    return PyTorchInferenceEngine(
        model_id=spec.model_id,
        device=spec.device,
        dtype=spec.dtype,
        load_in_4bit=spec.load_in_4bit,
    )


def get_hardware_info() -> dict[str, Any]:
    """Return accelerator and VRAM telemetry without failing on CPU-only hosts."""
    info: dict[str, Any] = {
        "cuda_available": False,
        "mps_available": False,
        "device_count": 0,
        "gpu_name": None,
        "bf16_supported": False,
        "vram_total_gb": None,
        "vram_allocated_gb": None,
        "vram_reserved_gb": None,
        "vram_free_gb": None,
    }
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        mps_ok = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        info["cuda_available"] = cuda_ok
        info["mps_available"] = mps_ok
        if cuda_ok:
            dev = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(dev)
            total_b = int(props.total_memory)
            alloc_b = int(torch.cuda.memory_allocated(dev))
            res_b = int(torch.cuda.memory_reserved(dev))
            try:
                free_b, _ = torch.cuda.mem_get_info(dev)
            except Exception:  # noqa: BLE001
                free_b = max(0, total_b - res_b)
            gib = 1024**3
            info.update(
                {
                    "device_count": int(torch.cuda.device_count()),
                    "gpu_name": str(props.name),
                    "bf16_supported": bool(torch.cuda.is_bf16_supported()),
                    "vram_total_gb": round(total_b / gib, 2),
                    "vram_allocated_gb": round(alloc_b / gib, 2),
                    "vram_reserved_gb": round(res_b / gib, 2),
                    "vram_free_gb": round(free_b / gib, 2),
                }
            )
    except Exception:  # noqa: BLE001
        pass
    return info


def _flush_device_cache() -> None:
    """Force garbage collection and return unused reserved blocks from CUDA/MPS allocators."""
    gc.collect()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
        elif hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def release_engine_memory(engine: Any) -> None:
    """Detach forward hooks and release model references + CUDA/MPS caches."""
    if engine is None:
        return
    hooks = getattr(engine, "hooks", None)
    if hooks is not None and callable(getattr(hooks, "remove", None)):
        try:
            hooks.remove()
        except Exception:  # noqa: BLE001
            pass
    del hooks

    model = getattr(engine, "model", None)
    if model is not None:
        try:
            from accelerate.hooks import remove_hook_from_submodules

            remove_hook_from_submodules(model)
        except Exception:  # noqa: BLE001
            pass
        try:
            for mod in model.modules():
                qstates = getattr(mod, "_qstates", None)
                if isinstance(qstates, dict):
                    qstates.clear()
        except Exception:  # noqa: BLE001
            pass
    del model

    for attr in ("sae", "_demo_sae", "model", "tokenizer", "hooks", "_topology_cache", "_tok_cache"):
        if hasattr(engine, attr):
            try:
                setattr(engine, attr, None)
            except Exception:  # noqa: BLE001
                pass
    del engine
    _flush_device_cache()


class EngineManager:
    """Coordinates active inference engine access, WS client broadcasts, and hot-swapping."""

    def __init__(
        self,
        engine: Any,
        *,
        factory: Callable[[EngineSpec], Any] = build_engine,
        allow_model_switch: bool = True,
        on_engine_change: Callable[[Any], None] | None = None,
    ) -> None:
        self._engine: Any = engine
        self._factory = factory
        self.allow_model_switch = allow_model_switch
        self._on_engine_change = on_engine_change
        self._lock = asyncio.Lock()
        self._loading = False
        self._loading_target: str | None = None
        self._last_error: str | None = None
        self._sae_loading = False
        self._sae_last_error: str | None = None
        # Map websocket -> async callback that cancels its active generation task
        self._clients: dict[Any, Callable[[], Awaitable[None]]] = {}

    @property
    def engine(self) -> Any:
        return self._engine

    @property
    def is_loading(self) -> bool:
        return self._loading

    def info(self) -> dict[str, Any]:
        if self._engine is not None:
            return self._engine.info()
        return {
            "mode": "unloaded",
            "model_id": "No model loaded",
            "device": "none",
            "dtype": "none",
            "n_layers": 0,
            "n_heads": 0,
            "mlp_dim": 0,
            "hidden_dim": 0,
            "is_moe": False,
            "n_experts": 0,
            "moe_top_k": 0,
            "has_logit_lens": False,
            "has_topology": False,
            "has_steering": False,
            "error": self._last_error,
        }

    def presets_with_fit(self, hardware: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        hw = hardware if hardware is not None else get_hardware_info()
        vram_total = hw.get("vram_total_gb")
        cuda_ok = bool(hw.get("cuda_available"))
        enriched: list[dict[str, Any]] = []
        for preset in MODEL_PRESETS:
            item = dict(preset)
            vram_req = float(item.get("vram_gb", 0.0))
            if item["mode"] != "hf":
                item["fits_vram"] = True
            elif item.get("load_in_4bit") and not cuda_ok:
                item["fits_vram"] = False
            elif vram_total is not None:
                # Leave a small headroom margin for KV cache and eager attention buffers
                item["fits_vram"] = (vram_req + 1.0) <= float(vram_total)
            else:
                item["fits_vram"] = None
            enriched.append(item)
        return enriched

    def status_payload(self) -> dict[str, Any]:
        hw = get_hardware_info()
        return {
            "allow_model_switch": self.allow_model_switch,
            "loading": self._loading,
            "loading_target": self._loading_target,
            "last_error": self._last_error,
            "model": self.info(),
            "hardware": hw,
            "presets": self.presets_with_fit(hw),
        }

    def register_client(
        self, ws: Any, stop_cb: Callable[[], Awaitable[None]]
    ) -> None:
        self._clients[ws] = stop_cb

    def unregister_client(self, ws: Any) -> None:
        self._clients.pop(ws, None)

    async def broadcast_json(self, payload: dict[str, Any]) -> None:
        import json

        if not self._clients:
            return
        text = json.dumps(payload)
        dead: list[Any] = []
        for ws in list(self._clients.keys()):
            try:
                await ws.send_text(text)
            except Exception:  # noqa: BLE001
                dead.append(ws)
        for ws in dead:
            self._clients.pop(ws, None)

    async def stop_all_generations(self) -> None:
        callbacks = list(self._clients.values())
        if not callbacks:
            return
        await asyncio.gather(*(cb() for cb in callbacks), return_exceptions=True)

    async def switch_model(self, spec: EngineSpec) -> dict[str, Any]:
        """Atomically stop active streams, free VRAM, load the new engine, and notify clients."""
        if not self.allow_model_switch:
            raise PermissionError("Runtime model switching is disabled on this server.")
        if self._lock.locked():
            raise RuntimeError("A model switch is already in progress.")

        label = spec.display_label()
        async with self._lock:
            self._loading = True
            self._loading_target = label
            self._last_error = None
            await self.stop_all_generations()
            await self.broadcast_json(
                {
                    "type": "model_loading",
                    "status": "loading",
                    "model_id": label,
                    "mode": spec.mode,
                    "load_in_4bit": spec.load_in_4bit,
                    "dtype": spec.dtype,
                }
            )

            # Release heavy GPU models *before* loading a new HF model so T4/L4 GPUs don't OOM.
            old_engine = self._engine
            should_pre_release = (
                spec.mode == "hf" or isinstance(old_engine, PyTorchInferenceEngine)
            )
            if should_pre_release and old_engine is not None:
                self._engine = None
                if self._on_engine_change is not None:
                    self._on_engine_change(None)
                await asyncio.to_thread(release_engine_memory, old_engine)
                old_engine = None
                await asyncio.to_thread(_flush_device_cache)

            try:
                new_engine = await asyncio.to_thread(self._factory, spec)
            except Exception as exc:  # noqa: BLE001
                self._loading = False
                self._loading_target = None
                self._last_error = str(exc)
                await self.broadcast_json(
                    {
                        "type": "model_loading",
                        "status": "error",
                        "model_id": label,
                        "message": str(exc),
                        "hardware": get_hardware_info(),
                    }
                )
                raise

            self._engine = new_engine
            if self._on_engine_change is not None:
                self._on_engine_change(new_engine)
            if old_engine is not None:
                await asyncio.to_thread(release_engine_memory, old_engine)
                old_engine = None
                await asyncio.to_thread(_flush_device_cache)

            self._loading = False
            self._loading_target = None
            self._last_error = None

            model_info = new_engine.info()
            hw = get_hardware_info()
            await self.broadcast_json({"type": "model_info", "model": model_info})
            await self.broadcast_json(
                {
                    "type": "model_loading",
                    "status": "ready",
                    "model_id": model_info.get("model_id", label),
                    "hardware": hw,
                }
            )
            return {"ok": True, "model": model_info, "hardware": hw}

    def sae_catalog_payload(self) -> dict[str, Any]:
        """Return active SAE info, compatibility-tagged presets, and hardware telemetry."""
        model_info = self.info()
        model_id = str(model_info.get("model_id", ""))
        mode = str(model_info.get("mode", ""))
        active_sae = model_info.get("sae")
        presets: list[dict[str, Any]] = []
        for preset in SAE_PRESETS:
            item = dict(preset)
            targets = item.get("target_models") or []
            if item["source"] == "toy":
                item["matches_model"] = True
            else:
                item["matches_model"] = any(
                    t.lower() == model_id.lower() or t.lower() in model_id.lower()
                    for t in targets
                )
            presets.append(item)

        # Put matching presets first, then Toy SAE, then other HF presets
        presets.sort(
            key=lambda p: (
                0 if (p["matches_model"] and p["source"] != "toy") else (1 if p["source"] == "toy" else 2)
            )
        )
        return {
            "allow_model_switch": self.allow_model_switch,
            "loading": self._sae_loading,
            "last_error": self._sae_last_error,
            "active_sae": active_sae,
            "model_id": model_id,
            "model_mode": mode,
            "n_layers": int(model_info.get("n_layers", 0)),
            "hidden_dim": int(model_info.get("hidden_dim", 0)),
            "mlp_dim": int(model_info.get("mlp_dim", 0)),
            "presets": presets,
        }

    async def load_sae(self, spec: SAESpec) -> dict[str, Any]:
        """Hot-plug a Sparse Autoencoder onto the currently loaded engine without reloading the LLM."""
        if not self.allow_model_switch:
            raise PermissionError("Runtime SAE/model switching is disabled on this server.")
        if self._lock.locked():
            raise RuntimeError("A model or SAE load is already in progress.")
        if self._engine is None:
            raise RuntimeError("No base model is currently loaded.")

        label = spec.display_label()
        async with self._lock:
            self._sae_loading = True
            self._sae_last_error = None
            await self.stop_all_generations()
            await self.broadcast_json(
                {
                    "type": "sae_loading",
                    "status": "loading",
                    "sae_id": label,
                }
            )

            engine = self._engine
            attach_fn = getattr(engine, "attach_sae", None)
            if not callable(attach_fn):
                self._sae_loading = False
                msg = f"Current engine mode ({self.info().get('mode')}) does not support SAE attachment."
                self._sae_last_error = msg
                await self.broadcast_json({"type": "sae_loading", "status": "error", "message": msg})
                raise ValueError(msg)

            info = engine.info()
            n_layers = int(info.get("n_layers", 0))
            expected_dim = int(
                info.get("mlp_dim" if spec.hook_target == "mlp" else "hidden_dim", 0)
            )
            mode = str(info.get("mode", ""))

            try:
                if mode in ("demo", "demo-moe", "demo-loop"):
                    eff_layer = spec.layer if spec.layer >= 0 else max(0, n_layers // 2)
                    sae_obj: Any = DemoSAEAnalyzer(layer=min(eff_layer, max(0, n_layers - 1)))
                else:
                    import torch

                    dev = getattr(engine, "device", "cpu")
                    dt = getattr(engine, "dtype", torch.float32)
                    sae_obj = await asyncio.to_thread(
                        load_sae_from_spec,
                        spec,
                        expected_d_model=expected_dim,
                        n_layers=n_layers,
                        device=dev,
                        dtype=dt,
                    )
                sae_meta = attach_fn(sae_obj)
            except Exception as exc:  # noqa: BLE001
                self._sae_loading = False
                self._sae_last_error = str(exc)
                await self.broadcast_json(
                    {
                        "type": "sae_loading",
                        "status": "error",
                        "sae_id": label,
                        "message": str(exc),
                    }
                )
                raise

            self._sae_loading = False
            self._sae_last_error = None
            model_info = engine.info()
            await self.broadcast_json({"type": "model_info", "model": model_info})
            await self.broadcast_json(
                {
                    "type": "sae_loading",
                    "status": "ready",
                    "sae": sae_meta,
                }
            )
            catalog = self.sae_catalog_payload()
            catalog["type"] = "sae_catalog"
            await self.broadcast_json(catalog)
            return {"ok": True, "sae": sae_meta, "model": model_info}

    async def unload_sae(self) -> dict[str, Any]:
        """Detach any attached SAE and free its memory."""
        if not self.allow_model_switch:
            raise PermissionError("Runtime SAE/model switching is disabled on this server.")
        if self._lock.locked():
            raise RuntimeError("A model or SAE load is already in progress.")

        async with self._lock:
            await self.stop_all_generations()
            engine = self._engine
            detach_fn = getattr(engine, "detach_sae", None) if engine is not None else None
            if callable(detach_fn):
                detach_fn()
            await asyncio.to_thread(_flush_device_cache)
            model_info = self.info()
            await self.broadcast_json({"type": "model_info", "model": model_info})
            catalog = self.sae_catalog_payload()
            catalog["type"] = "sae_catalog"
            await self.broadcast_json(catalog)
            return {"ok": True, "model": model_info}
