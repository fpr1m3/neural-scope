"""Binary WebSocket frame packing and unpacking for real-time telemetry.

Frame layout (little-endian):
    [0..4)                          uint32  magic ("NSCP" = 0x5043534E)
    [4..8)                          uint32  header_len (UTF-8 JSON byte length)
    [8..8+header_len)               bytes   UTF-8 JSON header
    [8+header_len..+neuron_bytes)   uint8[] neuron activation grid [n_layers, n_neurons]
    [..+attn_bytes)                 uint8[] attention probs [n_layers, n_heads, attn_len]
    [..+router_bytes)  (optional)   uint8[] MoE router probs [n_layers, n_experts]

Neuron values are quantized to uint8 [0..255] with 128 = 0.0 (signed diverging):
    0   -> strong negative (-1.0 normalized)
    128 -> neutral / baseline (0.0)
    255 -> strong positive (+1.0 normalized)

Attention weights and MoE router probabilities are quantized to uint8 [0..255]
linearly mapping [0.0, 1.0].
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np

MAGIC = 0x5043534E  # "NSCP" in little-endian
HEADER_PREFIX_FMT = "<II"
HEADER_PREFIX_SIZE = struct.calcsize(HEADER_PREFIX_FMT)


@dataclass
class ActivationFrame:
    """One token step's neural activation, attention, and optional MoE router telemetry."""

    meta: dict[str, Any]
    neurons_u8: np.ndarray  # shape: (n_layers, n_neurons), dtype uint8
    attention_u8: np.ndarray  # shape: (n_layers, n_heads, attn_len), dtype uint8
    router_u8: np.ndarray | None = None  # optional shape: (n_layers, n_experts), dtype uint8


def pack_frame(frame: ActivationFrame) -> bytes:
    """Serialize an ActivationFrame into a single zero-copy-friendly binary blob."""
    neurons = np.ascontiguousarray(frame.neurons_u8, dtype=np.uint8)
    attention = np.ascontiguousarray(frame.attention_u8, dtype=np.uint8)
    router = (
        np.ascontiguousarray(frame.router_u8, dtype=np.uint8)
        if frame.router_u8 is not None
        else None
    )

    meta = dict(frame.meta)
    meta["n_layers"] = int(neurons.shape[0])
    meta["n_neurons"] = int(neurons.shape[1]) if neurons.ndim == 2 else 0
    meta["n_heads"] = int(attention.shape[1]) if attention.ndim == 3 else 0
    meta["attn_len"] = int(attention.shape[2]) if attention.ndim == 3 else 0
    meta["neuron_bytes"] = int(neurons.nbytes)
    meta["attn_bytes"] = int(attention.nbytes)

    parts = [neurons.tobytes(), attention.tobytes()]
    if router is not None and router.size > 0:
        meta["n_experts"] = int(router.shape[1]) if router.ndim == 2 else 0
        meta["router_bytes"] = int(router.nbytes)
        parts.append(router.tobytes())
    else:
        meta.setdefault("n_experts", 0)
        meta["router_bytes"] = 0

    header_bytes = json.dumps(meta, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    prefix = struct.pack(HEADER_PREFIX_FMT, MAGIC, len(header_bytes))
    return b"".join((prefix, header_bytes, *parts))


def unpack_frame(payload: bytes) -> ActivationFrame:
    """Deserialize a binary frame back into an ActivationFrame (used by tests/tools)."""
    if len(payload) < HEADER_PREFIX_SIZE:
        raise ValueError("Payload shorter than frame prefix")

    magic, header_len = struct.unpack_from(HEADER_PREFIX_FMT, payload, 0)
    if magic != MAGIC:
        raise ValueError(f"Invalid frame magic: {magic:#x}")

    header_start = HEADER_PREFIX_SIZE
    header_end = header_start + header_len
    meta = json.loads(payload[header_start:header_end].decode("utf-8"))

    n_layers = int(meta["n_layers"])
    n_neurons = int(meta["n_neurons"])
    n_heads = int(meta["n_heads"])
    attn_len = int(meta["attn_len"])
    neuron_bytes = int(meta["neuron_bytes"])
    attn_bytes = int(meta["attn_bytes"])
    n_experts = int(meta.get("n_experts", 0))
    router_bytes = int(meta.get("router_bytes", 0))

    n_start = header_end
    n_end = n_start + neuron_bytes
    a_end = n_end + attn_bytes
    r_end = a_end + router_bytes

    neurons_u8 = (
        np.frombuffer(payload, dtype=np.uint8, count=neuron_bytes, offset=n_start)
        .reshape((n_layers, n_neurons))
        .copy()
    )
    attention_u8 = (
        np.frombuffer(payload, dtype=np.uint8, count=attn_bytes, offset=n_end)
        .reshape((n_layers, n_heads, attn_len))
        .copy()
    )

    router_u8: np.ndarray | None = None
    if router_bytes > 0:
        router_u8 = (
            np.frombuffer(payload, dtype=np.uint8, count=router_bytes, offset=a_end)
            .reshape((n_layers, n_experts))
            .copy()
        )

    if r_end != len(payload):
        raise ValueError(f"Unexpected trailing bytes: expected {r_end}, got {len(payload)}")

    return ActivationFrame(
        meta=meta,
        neurons_u8=neurons_u8,
        attention_u8=attention_u8,
        router_u8=router_u8,
    )
