"""Live neural activation steering state for interactive brush interventions.

Supports three causal intervention modes per `(target, layer, neuron)`:
- `excite` (+): Additive boost scaled in sigma units (`+strength * ref_scale`).
- `suppress` (-): Additive suppression scaled in sigma units (`-strength * ref_scale`).
- `ablate` (0): Exact zero-clamping knock-out (`activation = 0.0`).

Designed for thread-safe live updates from WebSocket commands while PyTorch
forward hooks execute on a worker thread / GPU: mutations rebuild an immutable
`SteeringSnapshot` so inference hooks read compiled NumPy index arrays lock-free.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np

VALID_TARGETS = ("mlp", "residual")
VALID_MODES = ("excite", "suppress", "ablate", "erase")
MAX_STRENGTH = 20.0


@dataclass(frozen=True)
class LayerSteeringSpec:
    """Compiled vectorized intervention arrays for one (target, layer)."""

    add_idx: np.ndarray       # int64 indices for additive excite/suppress
    add_sigma: np.ndarray     # float32 signed sigma deltas (+strength or -strength)
    ablate_idx: np.ndarray    # int64 indices to clamp strictly to 0.0
    all_idx: np.ndarray       # int64 union of all steered neuron indices in this layer


@dataclass(frozen=True)
class SteeringSnapshot:
    """Immutable compiled snapshot consumed lock-free by PyTorch hooks or demo engines."""

    version: int = 0
    by_target: dict[str, dict[int, LayerSteeringSpec]] = field(
        default_factory=lambda: {"mlp": {}, "residual": {}}
    )
    active_count: int = 0
    mlp_count: int = 0
    residual_count: int = 0
    layers: tuple[int, ...] = ()

    @property
    def is_empty(self) -> bool:
        return self.active_count == 0

    def summary(self) -> dict[str, Any]:
        return {
            "active_count": self.active_count,
            "mlp_count": self.mlp_count,
            "residual_count": self.residual_count,
            "layers": list(self.layers),
        }


EMPTY_STEERING = SteeringSnapshot()


class SteeringManager:
    """Thread-safe container for live neuron steering brushes per WebSocket session."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # target -> layer -> neuron -> (mode, strength)
        self._entries: dict[str, dict[int, dict[int, tuple[str, float]]]] = {
            "mlp": {},
            "residual": {},
        }
        self._version = 0
        self._snapshot: SteeringSnapshot = EMPTY_STEERING

    def snapshot(self) -> SteeringSnapshot:
        return self._snapshot

    def summary(self) -> dict[str, Any]:
        return self._snapshot.summary()

    def _rebuild_locked(self) -> SteeringSnapshot:
        self._version += 1
        by_target: dict[str, dict[int, LayerSteeringSpec]] = {"mlp": {}, "residual": {}}
        counts = {"mlp": 0, "residual": 0}
        layer_set: set[int] = set()

        for target in VALID_TARGETS:
            layers_map = self._entries[target]
            compiled_layers: dict[int, LayerSteeringSpec] = {}
            for layer_idx, neuron_map in layers_map.items():
                if not neuron_map:
                    continue
                add_i: list[int] = []
                add_s: list[float] = []
                ab_i: list[int] = []
                all_i: list[int] = []
                for n_idx, (mode, strength) in sorted(neuron_map.items()):
                    all_i.append(n_idx)
                    if mode == "ablate":
                        ab_i.append(n_idx)
                    elif mode == "excite":
                        add_i.append(n_idx)
                        add_s.append(float(strength))
                    elif mode == "suppress":
                        add_i.append(n_idx)
                        add_s.append(-float(strength))
                compiled_layers[layer_idx] = LayerSteeringSpec(
                    add_idx=np.asarray(add_i, dtype=np.int64),
                    add_sigma=np.asarray(add_s, dtype=np.float32),
                    ablate_idx=np.asarray(ab_i, dtype=np.int64),
                    all_idx=np.asarray(all_i, dtype=np.int64),
                )
                counts[target] += len(all_i)
                layer_set.add(layer_idx)
            by_target[target] = compiled_layers

        total = counts["mlp"] + counts["residual"]
        self._snapshot = SteeringSnapshot(
            version=self._version,
            by_target=by_target,
            active_count=total,
            mlp_count=counts["mlp"],
            residual_count=counts["residual"],
            layers=tuple(sorted(layer_set)),
        )
        return self._snapshot

    def _apply_entry_locked(self, target: str, entry: dict[str, Any]) -> None:
        try:
            layer = int(entry["layer"])
            neuron = int(entry["neuron"])
        except (KeyError, TypeError, ValueError):
            return
        if layer < 0 or neuron < 0:
            return
        mode = str(entry.get("mode", "excite")).lower()
        if mode not in VALID_MODES:
            return

        t_map = self._entries[target]
        if mode == "erase":
            l_map = t_map.get(layer)
            if l_map is not None:
                l_map.pop(neuron, None)
                if not l_map:
                    t_map.pop(layer, None)
            return

        raw_strength = entry.get("strength", 3.0)
        try:
            strength = float(raw_strength)
        except (TypeError, ValueError):
            strength = 3.0
        strength = max(0.0, min(MAX_STRENGTH, strength))

        l_map = t_map.setdefault(layer, {})
        l_map[neuron] = (mode, 0.0 if mode == "ablate" else strength)

    def paint(self, target: str, entries: list[dict[str, Any]]) -> SteeringSnapshot:
        """Merge a batch of brush stroke entries (excite/suppress/ablate/erase)."""
        eff_target = "mlp" if target == "mlp" else "residual"
        with self._lock:
            for entry in entries:
                if isinstance(entry, dict):
                    self._apply_entry_locked(eff_target, entry)
            return self._rebuild_locked()

    def set_entries(self, target: str, entries: list[dict[str, Any]]) -> SteeringSnapshot:
        """Replace all entries for `target` with a fresh list."""
        eff_target = "mlp" if target == "mlp" else "residual"
        with self._lock:
            self._entries[eff_target] = {}
            for entry in entries:
                if isinstance(entry, dict):
                    self._apply_entry_locked(eff_target, entry)
            return self._rebuild_locked()

    def clear(self, target: str = "all") -> SteeringSnapshot:
        """Clear all steering interventions for `mlp`, `residual`, or `all`."""
        with self._lock:
            if target == "all":
                self._entries["mlp"] = {}
                self._entries["residual"] = {}
            elif target in VALID_TARGETS:
                self._entries[target] = {}
            return self._rebuild_locked()


def apply_steering_numpy(
    grid: np.ndarray,
    snapshot: SteeringSnapshot | None,
    target: str,
    *,
    propagate_ripple: bool = True,
) -> np.ndarray:
    """Apply compiled steering entries to a float32 [n_layers, n_dim] grid (used in demo/art engines)."""
    if snapshot is None or snapshot.is_empty:
        return grid
    eff_target = "mlp" if target == "mlp" else "residual"
    layer_specs = snapshot.by_target.get(eff_target)
    if not layer_specs:
        return grid

    out = grid.copy()
    n_layers, n_dim = out.shape
    for l_idx, spec in layer_specs.items():
        if l_idx < 0 or l_idx >= n_layers:
            continue
        if spec.add_idx.size > 0:
            valid = spec.add_idx < n_dim
            idx = spec.add_idx[valid]
            sig = spec.add_sigma[valid]
            if idx.size > 0:
                out[l_idx, idx] = out[l_idx, idx] + sig
                if propagate_ripple:
                    # Simulate a downstream causal ripple cascading into deeper layers
                    for dl in range(1, min(6, n_layers - l_idx)):
                        decay = (0.46 ** dl)
                        shift = (idx + dl * 17) % n_dim
                        out[l_idx + dl, shift] += sig * decay * 0.65
                        shift2 = (idx - dl * 13) % n_dim
                        out[l_idx + dl, shift2] -= sig * decay * 0.28
        if spec.ablate_idx.size > 0:
            valid_ab = spec.ablate_idx < n_dim
            ab_idx = spec.ablate_idx[valid_ab]
            if ab_idx.size > 0:
                out[l_idx, ab_idx] = 0.0
    return out
