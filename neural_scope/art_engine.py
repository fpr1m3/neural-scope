"""Procedural 3D Volumetric Hologram & 3D MoE Particle Constellation Art Studio Engine.

Exploits Neural Scope's native WebGL2 3D Stack folding (`128 x rows x n_layers`
translucent glass slabs) and 3D MoE Expert Stack (`16 x 8 x n_layers` bloomed
constellation nodes) to stream real-time 3D math sculptures, wave interference,
double helices, spiral galaxies, gyroid coral, and neural fireworks at 24+ FPS
with zero model download.

Also supports live Interactive Brush painting directly onto the 3D hologram slabs
and custom prompt-seeded harmonic sculptures.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import time
from typing import Any, AsyncIterator

import numpy as np

from neural_scope.engine import GenerationConfig, LiveControls, _simple_tokenize
from neural_scope.protocol import ActivationFrame
from neural_scope.steering import SteeringSnapshot, apply_steering_numpy
from neural_scope.topology import SLAB_COLS, compute_2d_cortical_order

ART_SCENES: dict[str, dict[str, Any]] = {
    "torus_knot": {
        "title": "TORUS KNOT",
        "regime": "torus",
        "tokens": [
            "Sculpting", " a", " spinning", " 3D", " holographic", " torus", " knot",
            " across", " 32", " translucent", " glass", " slabs", ".", " Amber",
            " core", " energy", " braids", " with", " counter-rotating", " cyan",
            " phase", " ribbons", " while", " twin", " MoE", " helices", " orbit",
            " the", " residual", " spine", ".",
        ],
    },
    "double_helix": {
        "title": "DOUBLE HELIX",
        "regime": "helix",
        "tokens": [
            "Weaving", " a", " luminous", " 3D", " DNA", " double", " helix",
            " through", " the", " stack", ":", " amber", " and", " cyan", " backbones",
            " spiral", " upward", " linked", " by", " pulsing", " harmonic",
            " base-pair", " rungs", " and", " braided", " constellation", " nodes", ".",
        ],
    },
    "spiral_galaxy": {
        "title": "SPIRAL GALAXY",
        "regime": "galaxy",
        "tokens": [
            "Igniting", " a", " tilted", " barred", " logarithmic", " spiral",
            " galaxy", ":", " warm", " amber", " star-forming", " arms", " sweep",
            " past", " electric", " cyan", " nebula", " lanes", " while",
            " Keplerian", " MoE", " star", " clusters", " orbit", " the", " core", ".",
        ],
    },
    "quantum_ripples": {
        "title": "QUANTUM RIPPLES",
        "regime": "ripples",
        "tokens": [
            "Projecting", " coherent", " 3D", " spherical", " wave", " interference",
            " from", " twin", " orbiting", " phase-locked", " emitters", "—",
            "standing", " cyan", " and", " amber", " shells", " ripple", " smoothly",
            " through", " every", " glass", " slab", ".",
        ],
    },
    "turing_coral": {
        "title": "TURING CORAL",
        "regime": "coral",
        "tokens": [
            "Growing", " an", " undulating", " 3D", " gyroid", " Turing", " coral",
            " lattice", ":", " bioluminescent", " minimal", " surfaces", " drift",
            " and", " morph", " while", " flocking", " MoE", " swarms", " weave",
            " through", " the", " glowing", " channels", ".",
        ],
    },
    "supernova": {
        "title": "SUPERNOVA",
        "regime": "fireworks",
        "tokens": [
            "Launching", " multi-layer", " neural", " fireworks", " and", " radial",
            " supernova", " starbursts", ":", " amber", " ignition", " filaments",
            " climb", " the", " stack", " and", " bloom", " into", " glittering",
            " expanding", " cyan", " shells", ".",
        ],
    },
}


class ArtStudioEngine:
    """Real-time 3D Volumetric Hologram & 3D MoE Particle Constellation Art Engine."""

    def __init__(
        self,
        n_layers: int = 32,
        mlp_dim: int = 8192,     # 128 cols x 64 rows per 3D slab (square physical voxels!)
        hidden_dim: int = 2048,  # 128 cols x 16 rows coarse dual/contour slabs
        n_experts: int = 128,    # 16 x 8 constellation grid per 3D MoE slab
        top_k: int = 8,
        n_heads: int = 16,
        default_scene: str = "torus_knot",
    ) -> None:
        self.model_id = "Neural Scope Art Studio (3D Hologram + MoE Constellations)"
        self.n_layers = n_layers
        self.mlp_dim = mlp_dim
        self.hidden_dim = hidden_dim
        self.n_experts = n_experts
        self.moe_top_k = top_k
        self.n_heads = n_heads
        self.moe_layers = list(range(n_layers))
        self.default_scene = default_scene if default_scene in ART_SCENES else "torus_knot"

        # Precompute exact world coordinates matching VS_3D (slabW=1.15, slabD=0.62, stackH=0.88)
        self._mlp_rows = max(1, (mlp_dim + SLAB_COLS - 1) // SLAB_COLS)
        self._res_rows = max(1, (hidden_dim + SLAB_COLS - 1) // SLAB_COLS)
        self._grid_mlp = self._build_world_coords(n_layers, self._mlp_rows, SLAB_COLS)
        self._grid_res = self._build_world_coords(n_layers, self._res_rows, SLAB_COLS)

        # Precompute 16x8 MoE slab coordinates matching MoERoutingRenderer._render3D
        self._moe_cols = 16 if n_experts == 128 else max(2, int(math.ceil(math.sqrt(n_experts * 1.6))))
        self._moe_rows = max(1, int(math.ceil(n_experts / self._moe_cols)))
        e_idx = np.arange(n_experts, dtype=np.float32)
        ec = e_idx % self._moe_cols
        er = np.floor(e_idx / self._moe_cols)
        eu = (ec / max(1.0, self._moe_cols - 1.0)) * 2.0 - 1.0
        ev = (er / max(1.0, self._moe_rows - 1.0)) * 2.0 - 1.0
        self._moe_x = eu * 1.06  # (E,)
        self._moe_z = ev * 0.60  # (E,)
        self._moe_y = np.linspace(1.0, -1.0, n_layers, dtype=np.float32) * 0.92  # (L,)

        # Cached polar/radial kaleidoscopic topology permutations for Weights mode
        self._topology_cache: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _build_world_coords(
        n_layers: int, rows: int, cols: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build broadcastable (L, 1, 1), (1, R, 1), (1, 1, C) world-space axes."""
        y = np.linspace(0.88, -0.88, n_layers, dtype=np.float32)[:, None, None]
        z = (((np.arange(rows, dtype=np.float32) + 0.5) / rows) * 2.0 - 1.0)[None, :, None] * 0.62
        x = (((np.arange(cols, dtype=np.float32) + 0.5) / cols) * 2.0 - 1.0)[None, None, :] * 1.15
        return x, y, z

    def info(self) -> dict[str, Any]:
        return {
            "mode": "art",
            "model_id": self.model_id,
            "device": "procedural-3d-sdf",
            "dtype": "uint8-voxel",
            "n_layers": self.n_layers,
            "mlp_dim": self.mlp_dim,
            "hidden_dim": self.hidden_dim,
            "n_heads": self.n_heads,
            "n_kv_heads": 4,
            "total_mlp_neurons": self.n_layers * self.mlp_dim,
            "has_chat_template": False,
            "is_moe": True,
            "n_experts": self.n_experts,
            "moe_top_k": self.moe_top_k,
            "has_shared_expert": False,
            "moe_layers": self.moe_layers,
            "has_logit_lens": True,
            "has_final_norm": True,
            "has_topology": True,
            "has_steering": True,
            "art_scenes": list(ART_SCENES.keys()),
        }

    def get_topology(self, source: str = "mlp") -> dict[str, Any]:
        """Return a polar-harmonic kaleidoscopic permutation for artistic remapping."""
        eff_src = "mlp" if source == "mlp" else "residual"
        cached = self._topology_cache.get(eff_src)
        if cached is not None:
            return cached

        n_dim = self.mlp_dim if eff_src == "mlp" else self.hidden_dim
        rows = self._mlp_rows if eff_src == "mlp" else self._res_rows
        idx = np.arange(n_dim, dtype=np.float32)
        c = ((idx % SLAB_COLS) + 0.5) / SLAB_COLS * 2.0 - 1.0
        r = (np.floor(idx / SLAB_COLS) + 0.5) / max(1.0, float(rows)) * 2.0 - 1.0
        radius = np.sqrt(c * c + r * r)
        theta = np.arctan2(r, c)
        coords = np.stack([radius, theta], axis=1)
        shared_perm = compute_2d_cortical_order(coords, cols=SLAB_COLS)
        perms = np.broadcast_to(shared_perm[None, :], (self.n_layers, n_dim)).copy()
        topo = {
            "source": eff_src,
            "mode": "weights",
            "n_layers": self.n_layers,
            "n_neurons": n_dim,
            "slab_cols": SLAB_COLS,
            "shared_across_layers": True,
            "method": "Polar-radial kaleidoscope slab transform (r, θ)",
            "perm": perms,
        }
        self._topology_cache[eff_src] = topo
        return topo

    def _pick_scene(self, prompt: str) -> tuple[str, str, int]:
        low = prompt.lower().strip()
        if any(k in low for k in ("helix", "dna", "strand", "gene", "rung")):
            return "double_helix", ART_SCENES["double_helix"]["title"], 0
        if any(k in low for k in ("galaxy", "spiral", "nebula", "cosmos", "star")):
            return "spiral_galaxy", ART_SCENES["spiral_galaxy"]["title"], 0
        if any(k in low for k in ("ripple", "quantum", "interference", "wave", "sphere")):
            return "quantum_ripples", ART_SCENES["quantum_ripples"]["title"], 0
        if any(k in low for k in ("coral", "turing", "gyroid", "reaction", "diffusion", "organic")):
            return "turing_coral", ART_SCENES["turing_coral"]["title"], 0
        if any(k in low for k in ("supernova", "firework", "burst", "nova", "explosion", "spark")):
            return "supernova", ART_SCENES["supernova"]["title"], 0
        if any(k in low for k in ("torus", "knot", "donut", "ring", "hopf")):
            return "torus_knot", ART_SCENES["torus_knot"]["title"], 0

        # If prompt matches neither default empty nor known preset, seed a unique harmonic sculpture!
        if low and low != self.default_scene:
            digest = hashlib.sha256(low.encode("utf-8")).digest()
            sig = int.from_bytes(digest[:4], "little")
            return "custom", "HARMONIC SCULPTURE", sig
        return self.default_scene, ART_SCENES[self.default_scene]["title"], 0

    def _eval_hologram_volume(
        self,
        scene: str,
        t: float,
        source: str,
        custom_sig: int = 0,
    ) -> np.ndarray:
        """Evaluate a 3D signed volumetric field in true VS_3D world coordinates -> [L, N] float32."""
        is_mlp = source == "mlp"
        x, y, z = self._grid_mlp if is_mlp else self._grid_res
        n_dim = self.mlp_dim if is_mlp else self.hidden_dim

        if scene == "torus_knot":
            # Smoothly tumbling 3D torus + braided trefoil cyan energy ribbon
            ax = t * 0.55
            az = t * 0.37
            cx, sx = math.cos(ax), math.sin(ax)
            cz, sz = math.cos(az), math.sin(az)

            # Rotate (x, y, z) around Z then X
            x1 = x * cz - y * sz
            y1 = x * sz + y * cz
            z1 = z
            xr = x1
            yr = y1 * cx - z1 * sx
            zr = y1 * sx + z1 * cx

            rho = np.sqrt(xr * xr + zr * zr) + 1e-6
            big_r = 0.54 + 0.05 * math.sin(t * 1.1)
            q = rho - big_r
            d_tube = np.sqrt(q * q + yr * yr)

            phi = np.arctan2(zr, xr)
            theta = np.arctan2(yr, q)
            # Glowing amber torus shell + braided cyan 3-lobe helix winding around the torus
            core = np.exp(-((d_tube - 0.14) / 0.085) ** 2) * (1.25 + 0.45 * np.cos(3.0 * phi - t * 2.2))
            ribbon_phase = np.cos(theta - 3.0 * phi + t * 2.4)
            ribbon = np.exp(-((d_tube - 0.19) / 0.075) ** 2) * np.maximum(0.0, ribbon_phase) ** 2.2
            field = 2.6 * core - 3.2 * ribbon

        elif scene == "double_helix":
            twist = 3.9
            rad = 0.42
            angle = y * twist + t * 1.65
            sx_a = rad * np.cos(angle)
            sz_a = rad * np.sin(angle)
            sx_b = -sx_a
            sz_b = -sz_a

            da2 = (x - sx_a) ** 2 + (z - sz_a) ** 2
            db2 = (x - sx_b) ** 2 + (z - sz_b) ** 2
            strand_a = np.exp(-da2 / (0.095 ** 2))
            strand_b = np.exp(-db2 / (0.095 ** 2))

            # Base-pair rungs connecting strand A and B at periodic heights
            ux = np.cos(angle)
            uz = np.sin(angle)
            proj_along = x * ux + z * uz
            perp = -x * uz + z * ux
            in_span = np.exp(-np.maximum(0.0, np.abs(proj_along) - rad) ** 2 / 0.008)
            rung_line = np.exp(-(perp ** 2) / (0.055 ** 2)) * in_span
            rung_floors = np.maximum(0.0, np.cos((y + 0.88) * 14.0)) ** 6.0
            pulse = 0.65 + 0.55 * np.sin(y * 5.0 - t * 3.0)
            rungs = rung_line * rung_floors * np.sign(proj_along + 1e-4) * pulse

            field = 2.9 * strand_a - 2.9 * strand_b + 1.9 * rungs

        elif scene == "spiral_galaxy":
            # Tilted 3D barred spiral galaxy with amber arms + cyan nebula counter-lanes
            tilt = 0.32
            ct, st = math.cos(tilt), math.sin(tilt)
            yr = y * ct - z * st
            zr = y * st + z * ct
            xr = x * 0.88

            r_disk = np.sqrt(xr * xr + zr * zr) + 1e-5
            phi = np.arctan2(zr, xr)
            disk_h = 0.14 + 0.24 * np.exp(-(r_disk / 0.34) ** 2)
            vert = np.exp(-(yr / disk_h) ** 2)

            log_spiral = 2.0 * phi - 5.2 * np.log(r_disk + 0.18) - t * 1.45
            arm_amber = np.maximum(0.0, np.cos(log_spiral)) ** 2.4
            arm_cyan = np.maximum(0.0, -np.cos(log_spiral - 0.55)) ** 2.6
            bulge = np.exp(-(r_disk ** 2 / 0.08 + yr ** 2 / 0.055))
            radial_env = np.exp(-((r_disk / 0.92) ** 2.4))

            field = vert * radial_env * (2.6 * arm_amber - 2.35 * arm_cyan) + 3.1 * bulge

        elif scene == "quantum_ripples":
            # Twin orbiting 3D spherical emitters creating coherent interference fringes
            p1x, p1y, p1z = 0.42 * math.cos(t * 0.9), 0.28 * math.sin(t * 0.65), 0.22 * math.sin(t * 0.9)
            p2x, p2y, p2z = -p1x, -p1y, -p1z
            r1 = np.sqrt((x - p1x) ** 2 + (y - p1y) ** 2 + (z - p1z) ** 2) + 0.05
            r2 = np.sqrt((x - p2x) ** 2 + (y - p2y) ** 2 + (z - p2z) ** 2) + 0.05
            r_center = np.sqrt((x * 0.78) ** 2 + y * y + (z * 1.15) ** 2)
            env = np.exp(-((r_center / 0.88) ** 2.6))

            w1 = np.sin(r1 * 15.5 - t * 3.8) / (0.32 + r1)
            w2 = np.sin(r2 * 15.5 - t * 3.8 + 0.8) / (0.32 + r2)
            field = 2.1 * env * (w1 - w2)

        elif scene == "turing_coral":
            # Morphing 3D gyroid minimal surface inside a glowing organic envelope
            k = 4.6
            xs = x * k + t * 0.55
            ys = y * k - t * 0.42
            zs = z * k + math.sin(t * 0.5) * 0.8
            gyr = (
                np.sin(xs) * np.cos(zs)
                + np.sin(ys) * np.cos(xs)
                + np.sin(zs) * np.cos(ys)
            )
            r_env = np.sqrt((x / 1.05) ** 2 + (y / 0.82) ** 2 + (z / 0.56) ** 2)
            mask = np.clip(1.25 - r_env ** 2.2, 0.0, 1.0)
            # Crisp thin glowing coral walls with signed positive/negative sides
            shell = np.exp(-((np.abs(gyr) - 0.25) / 0.24) ** 2) * np.tanh(gyr * 2.6)
            field = 3.1 * mask * shell

        elif scene == "supernova":
            # Periodic 3D firework bursts & rising ignition trails across the 32 slabs
            field = np.zeros((self.n_layers, self._mlp_rows if is_mlp else self._res_rows, SLAB_COLS), dtype=np.float32)
            for b_idx in range(3):
                cycle = (t * 0.48 + b_idx / 3.0) % 1.0
                ang = b_idx * 2.094 + math.floor(t * 0.48 + b_idx / 3.0) * 1.37
                bx = 0.46 * math.cos(ang)
                bz = 0.24 * math.sin(ang)
                by = 0.34 * math.sin(ang * 1.7)
                if cycle < 0.28:
                    # Rising amber rocket streak climbing toward burst apex
                    prog = cycle / 0.28
                    ry = -0.85 + (by + 0.85) * prog
                    trail_d2 = (x - bx) ** 2 + (z - bz) ** 2 + ((y - ry) * 0.42) ** 2
                    field += 3.2 * np.exp(-trail_d2 / (0.075 ** 2))
                else:
                    # Expanding hollow starburst shell with radial rays
                    age = (cycle - 0.28) / 0.72
                    rad_shell = 0.08 + age * 0.72
                    fade = (1.0 - age) ** 1.2
                    dx = x - bx
                    dy = y - by
                    dz = z - bz
                    r = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-5
                    shell = np.exp(-((r - rad_shell) / (0.065 + 0.03 * age)) ** 2)
                    # Starburst angular filaments
                    az_a = np.arctan2(dz, dx)
                    el_a = np.arcsin(np.clip(dy / r, -1.0, 1.0))
                    rays = 0.45 + 0.55 * (np.cos(6.0 * az_a + b_idx) * np.cos(4.0 * el_a))
                    sign_flip = 1.0 if b_idx % 2 == 0 else -1.0
                    field += 3.4 * fade * shell * (sign_flip * (0.4 + 0.9 * rays))
                    # Glowing core flash early in burst
                    if age < 0.35:
                        field += 2.8 * (1.0 - age / 0.35) * np.exp(-(r ** 2) / (0.12 ** 2))

        else:
            # Prompt-seeded unique harmonic 3D sculpture
            sym = 2 + (custom_sig % 4)
            freq = 3.2 + ((custom_sig >> 4) % 5) * 0.75
            twist = 1.5 + ((custom_sig >> 8) % 5) * 0.55
            r_cyl = np.sqrt(x * x + z * z) + 1e-5
            phi = np.arctan2(z, x)
            r_sph = np.sqrt((x * 0.85) ** 2 + y * y + (z * 1.1) ** 2)
            env = np.exp(-((r_sph / 0.82) ** 2.4))
            petal = np.sin(sym * phi + y * twist - t * 1.5)
            wave = np.cos(r_cyl * freq * 2.1 - t * 2.2 + y * 2.0)
            field = 2.9 * env * (petal * wave)

        if not is_mlp:
            # Residual view renders a crisp energy-shell contour version of the active 3D sculpture
            field = np.tanh(field * 1.4) * np.exp(-((np.abs(field) - 1.15) / 0.55) ** 2) * 3.0

        flat = field.reshape(self.n_layers, -1)
        if flat.shape[1] > n_dim:
            flat = flat[:, :n_dim]
        elif flat.shape[1] < n_dim:
            pad = np.zeros((self.n_layers, n_dim - flat.shape[1]), dtype=np.float32)
            flat = np.concatenate([flat, pad], axis=1)
        return flat.astype(np.float32, copy=False)

    def _synth_moe_constellation(
        self,
        scene: str,
        t: float,
        step: int,
        prev_mask: np.ndarray | None,
        counts: np.ndarray,
        custom_sig: int = 0,
    ) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
        """Choreograph 3D MoE constellation nodes across all L x (16 x 8) slabs."""
        L = self.n_layers
        E = self.n_experts
        K = self.moe_top_k

        ex = self._moe_x[None, :]  # (1, E)
        ez = self._moe_z[None, :]  # (1, E)
        ey = self._moe_y[:, None]  # (L, 1)

        scores = np.full((L, E), -3.2, dtype=np.float32)

        if scene == "torus_knot":
            # Twin counter-rotating orbital helices climbing through the 32 MoE slabs
            for strand, direction, phase in ((0, 1.0, 0.0), (1, -1.0, math.pi), (2, 1.0, math.pi * 0.5)):
                ang = ey * 3.6 * direction + t * (1.8 if strand < 2 else -1.1) + phase
                r_x = 0.78 if strand < 2 else 0.42
                r_z = 0.44 if strand < 2 else 0.26
                px = r_x * np.cos(ang)
                pz = r_z * np.sin(ang)
                d2 = (ex - px) ** 2 + (ez - pz) ** 2
                scores += (4.8 if strand < 2 else 3.2) * np.exp(-d2 / 0.045)

        elif scene == "double_helix":
            ang = ey * 4.2 + t * 1.65
            px_a, pz_a = 0.68 * np.cos(ang), 0.42 * np.sin(ang)
            px_b, pz_b = -px_a, -pz_a
            scores += 5.0 * np.exp(-((ex - px_a) ** 2 + (ez - pz_a) ** 2) / 0.04)
            scores += 5.0 * np.exp(-((ex - px_b) ** 2 + (ez - pz_b) ** 2) / 0.04)
            # Traveling cross-rung sparks on selected layers
            rung_l = np.exp(-((np.sin((ey + 0.9) * 9.0)) ** 2) / 0.08)
            mid_x = 0.32 * np.cos(ang) * math.sin(t * 3.0)
            mid_z = 0.20 * np.sin(ang) * math.sin(t * 3.0)
            scores += 3.5 * rung_l * np.exp(-((ex - mid_x) ** 2 + (ez - mid_z) ** 2) / 0.05)

        elif scene == "spiral_galaxy":
            # Keplerian orbiting star clusters along tilted spiral arms
            for arm in range(2):
                for ring_i, (rad_x, rad_z, spd) in enumerate(((0.32, 0.20, 2.4), (0.64, 0.36, 1.5), (0.94, 0.52, 0.95))):
                    ang = arm * math.pi + ring_i * 0.85 + t * spd + ey * 1.4
                    px = rad_x * np.cos(ang)
                    pz = rad_z * np.sin(ang)
                    layer_w = np.exp(-((ey - 0.25 * np.sin(ang)) ** 2) / 0.26)
                    scores += 4.6 * layer_w * np.exp(-((ex - px) ** 2 + (ez - pz) ** 2) / 0.055)

        elif scene == "quantum_ripples":
            # Expanding spherical constellation shells radiating outward from the center
            r_3d = np.sqrt((ex * 0.72) ** 2 + ey ** 2 + (ez * 1.2) ** 2)
            shell1 = np.exp(-(((r_3d - ((t * 0.55) % 1.15)) / 0.11) ** 2))
            shell2 = np.exp(-(((r_3d - (((t * 0.55) + 0.58) % 1.15)) / 0.11) ** 2))
            scores += 5.2 * np.maximum(shell1, shell2)

        elif scene == "turing_coral":
            # Flocking orbital swarms weaving along 3D Lissajous gyroid curves
            for s_idx in range(4):
                ph = s_idx * 1.57
                px = 0.82 * np.sin(ey * 2.6 + t * 1.3 + ph)
                pz = 0.48 * np.cos(ey * 3.3 - t * 1.05 + ph * 1.3)
                scores += 4.2 * np.exp(-((ex - px) ** 2 + (ez - pz) ** 2) / 0.05)

        elif scene == "supernova":
            # Multi-layer firework bursts synchronized with voxel supernova shells
            for b_idx in range(3):
                cycle = (t * 0.48 + b_idx / 3.0) % 1.0
                ang = b_idx * 2.094 + math.floor(t * 0.48 + b_idx / 3.0) * 1.37
                bx, bz, by = 0.54 * math.cos(ang), 0.30 * math.sin(ang), 0.38 * math.sin(ang * 1.7)
                if cycle < 0.28:
                    prog = cycle / 0.28
                    ry = -0.90 + (by + 0.90) * prog
                    d2 = (ex - bx) ** 2 + (ez - bz) ** 2 + ((ey - ry) * 0.65) ** 2
                    scores += 5.8 * np.exp(-d2 / 0.05)
                else:
                    age = (cycle - 0.28) / 0.72
                    rad_s = 0.10 + age * 0.88
                    r = np.sqrt((ex - bx) ** 2 + (ey - by) ** 2 + ((ez - bz) * 1.35) ** 2)
                    scores += 5.4 * (1.0 - 0.55 * age) * np.exp(-((r - rad_s) / 0.11) ** 2)

        else:
            sym = 2 + (custom_sig % 4)
            for s_idx in range(sym):
                ang = ey * 3.0 + t * 1.5 + (2.0 * math.pi * s_idx / sym)
                px = 0.76 * np.cos(ang)
                pz = 0.44 * np.sin(ang)
                scores += 4.6 * np.exp(-((ex - px) ** 2 + (ez - pz) ** 2) / 0.05)

        # Tiny deterministic shimmer so ties break smoothly across the 16x8 grid
        scores += 0.12 * np.sin(ex * 7.0 + ez * 9.0 + ey * 5.0 + t * 2.0)

        scaled = scores - np.max(scores, axis=-1, keepdims=True)
        exps = np.exp(scaled)
        probs = exps / np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-9)
        router_u8 = np.clip(np.round(probs * 255.0), 0, 255).astype(np.uint8)

        part_idx = np.argpartition(probs, -K, axis=-1)[:, -K:]
        part_w = np.take_along_axis(probs, part_idx, axis=-1)
        order = np.argsort(-part_w, axis=-1)
        topk_idx = np.take_along_axis(part_idx, order, axis=-1)
        topk_w = np.take_along_axis(part_w, order, axis=-1)
        topk_w = topk_w / np.maximum(topk_w.sum(axis=-1, keepdims=True), 1e-9)

        max_ent = math.log(max(2, E))
        ent = np.clip(-np.sum(probs * np.log(np.maximum(probs, 1e-9)), axis=-1) / max_ent, 0.0, 1.0)

        row_idx = np.arange(L)[:, None]
        cur_mask = np.zeros((L, E), dtype=bool)
        cur_mask[row_idx, topk_idx] = True
        if prev_mask is None:
            turnover = np.zeros(L, dtype=np.float32)
        else:
            inter = np.sum(cur_mask & prev_mask, axis=-1).astype(np.float32)
            union = np.maximum(np.sum(cur_mask | prev_mask, axis=-1).astype(np.float32), 1.0)
            turnover = 1.0 - inter / union

        counts += cur_mask.astype(np.int32)
        total_steps = step + 1

        flat_c = counts.ravel()
        hot_k = min(16, flat_c.size)
        hot_idx = np.argpartition(flat_c, -hot_k)[-hot_k:]
        hot_idx = hot_idx[np.argsort(-flat_c[hot_idx])]
        hot_experts = []
        for fi in hot_idx:
            cnt = int(flat_c[fi])
            if cnt <= 0:
                continue
            hot_experts.append(
                {
                    "layer": int(fi // E),
                    "expert": int(fi % E),
                    "count": cnt,
                    "pct": round(100.0 * cnt / max(1, total_steps), 1),
                }
            )

        regime_tag = ART_SCENES.get(scene, {}).get("regime", "harmonic")
        moe_meta: dict[str, Any] = {
            "n_experts": E,
            "top_k": K,
            "topk_indices": [[int(e) for e in row] for row in topk_idx.tolist()],
            "topk_weights": [[round(float(w), 4) for w in row] for row in topk_w.tolist()],
            "layer_entropy": [round(float(x), 4) for x in ent.tolist()],
            "layer_turnover": [round(float(x), 4) for x in turnover.tolist()],
            "mean_entropy": round(float(np.mean(ent)), 4),
            "mean_turnover": round(float(np.mean(turnover)), 4),
            "hot_experts": hot_experts,
            "session_tokens": total_steps,
            "has_shared_expert": False,
            "moe_layers": self.moe_layers,
            "scoring_func": "softmax",
            "routed_scaling_factor": 1.0,
            "regime": regime_tag,
        }
        return router_u8, moe_meta, cur_mask

    def _synth_harmonic_attention(self, seq_len: int, t: float) -> np.ndarray:
        """Generate graceful rhythmic harmonic Bézier arcs synced to the active sculpture."""
        L = self.n_layers
        H = self.n_heads
        attn = np.zeros((L, H, seq_len), dtype=np.float32)
        pos = np.arange(seq_len, dtype=np.float32)
        l_idx = np.arange(L, dtype=np.float32)[:, None, None]
        h_idx = np.arange(H, dtype=np.float32)[None, :, None]
        # Harmonic waves sweeping smoothly across token positions
        center = (seq_len - 1) * (0.5 + 0.42 * np.sin(t * 0.9 + l_idx * 0.18 + h_idx * 0.45))
        width = max(1.2, seq_len * 0.08)
        logits = -((pos[None, None, :] - center) / width) ** 2
        logits += 0.35 * np.cos(pos[None, None, :] * 0.4 - t * 2.0 + h_idx * 0.6)
        logits -= np.max(logits, axis=-1, keepdims=True)
        exps = np.exp(logits * 3.0)
        probs = exps / np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-9)
        return np.clip(np.round(probs * 255.0), 0, 255).astype(np.uint8)

    def _build_frame_stats(
        self,
        grid: np.ndarray,
        norm_mode: str,
    ) -> tuple[np.ndarray, list[dict[str, float]], list[dict[str, Any]]]:
        scale = 2.6 if norm_mode == "delta" else 3.2
        normed = np.tanh(grid / scale)
        u8 = np.clip(np.round(normed * 127.0 + 128.0), 0, 255).astype(np.uint8)

        l2s = np.linalg.norm(grid, axis=1)
        mean_abs = np.mean(np.abs(grid), axis=1)
        peaks = np.max(np.abs(grid), axis=1)
        active_pct = np.mean(np.abs(grid) > 1.1, axis=1) * 100.0
        layer_stats = [
            {
                "layer": i,
                "l2": round(float(l2s[i]), 3),
                "mean_abs": round(float(mean_abs[i]), 4),
                "peak": round(float(peaks[i]), 3),
                "active_pct": round(float(active_pct[i]), 2),
            }
            for i in range(self.n_layers)
        ]

        n_dim = int(grid.shape[1])
        flat = np.abs(grid).ravel()
        top_k = min(12, flat.size)
        top_idx = np.argpartition(flat, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(flat[top_idx])[::-1]]
        top_neurons = [
            {
                "layer": int(fi // n_dim),
                "neuron": int(fi % n_dim),
                "raw": round(float(grid[int(fi // n_dim), int(fi % n_dim)]), 3),
                "z": round(float(grid[int(fi // n_dim), int(fi % n_dim)]), 2),
            }
            for fi in top_idx
        ]
        return u8, layer_stats, top_neurons

    def _synth_art_logit_lens(self, step: int, next_tok: str, next_id: int) -> dict[str, Any]:
        """Minimal harmonic Logit Lens trajectory so switching to Logit Lens stays valid."""
        L = self.n_layers
        c_layer = max(1, min(L - 1, int(L * (0.55 + 0.2 * math.sin(step * 0.25)))))
        pool = [" light", " wave", " pulse", " phase", " glass", " orbit"]
        topk_ids, topk_tokens, topk_probs, target_probs, target_ranks, ent, kl = (
            [], [], [], [], [], [], []
        )
        for l in range(L):
            depth = l / max(1, L - 1)
            tp = round(float(0.06 + 0.72 * (1.0 / (1.0 + math.exp(-(l - c_layer) / 3.0)))), 4)
            if l >= c_layer:
                toks = [next_tok, pool[l % 6], pool[(l + 1) % 6], pool[(l + 2) % 6], pool[(l + 3) % 6]]
                ids = [next_id, 60001, 60002, 60003, 60004]
                ps = [tp, round((1 - tp) * 0.4, 4), round((1 - tp) * 0.25, 4), round((1 - tp) * 0.2, 4), round((1 - tp) * 0.15, 4)]
                rank = 1
            else:
                lead = pool[(l + step) % 6]
                toks = [lead, next_tok, pool[(l + 2) % 6], pool[(l + 3) % 6], pool[(l + 4) % 6]]
                ids = [60010 + (l % 6), next_id, 60002, 60003, 60004]
                ps = [round(max(tp + 0.05, 0.28), 4), tp, 0.14, 0.10, 0.08]
                rank = 2
            topk_ids.append(ids)
            topk_tokens.append(toks)
            topk_probs.append(ps)
            target_probs.append(tp)
            target_ranks.append(rank)
            ent.append(round(float(max(0.12, 0.88 - 0.65 * depth)), 4))
            kl.append(0.0 if l == L - 1 else round(float(5.5 * (1.0 - depth) ** 1.5), 3))
        return {
            "target_id": next_id,
            "target_text": next_tok,
            "crystallize_layer": c_layer,
            "has_final_norm": True,
            "topk_ids": topk_ids,
            "topk_tokens": topk_tokens,
            "topk_probs": topk_probs,
            "target_probs": target_probs,
            "target_ranks": target_ranks,
            "entropy": ent,
            "kl_to_final": kl,
        }

    async def stream_generate(
        self,
        cfg: GenerationConfig,
        controls: LiveControls,
    ) -> AsyncIterator[dict[str, Any] | ActivationFrame]:
        scene_key, scene_title, custom_sig = self._pick_scene(cfg.prompt)
        prompt_tokens = _simple_tokenize(cfg.prompt)
        base_tokens = ART_SCENES.get(scene_key, ART_SCENES["torus_knot"])["tokens"]
        tokens = list(prompt_tokens)

        yield {
            "type": "session_start",
            "prompt": cfg.prompt,
            "prompt_tokens": prompt_tokens,
            "prompt_len": len(prompt_tokens),
            "token0_is_special": True,
            "token0_is_bos": False,
            "model": self.info(),
        }

        counts = np.zeros((self.n_layers, self.n_experts), dtype=np.int32)
        prev_mask: np.ndarray | None = None
        default_tps = 20.0
        dt_phase = 0.11

        total_frames = max(1, min(512, cfg.max_new_tokens))
        for step in range(0, total_frames + 1):
            if controls.stop_requested:
                break
            if step > 0:
                while controls.paused and not controls.step_once and not controls.stop_requested:
                    await asyncio.sleep(0.03)
                if controls.stop_requested:
                    break
                if controls.step_once:
                    controls.step_once = False

            t0 = time.perf_counter()
            is_prompt = step == 0
            if is_prompt:
                tok_text = tokens[-1]
                tok_id = 151645
            else:
                tok_text = base_tokens[(step - 1) % len(base_tokens)]
                tok_id = 3000 + step
                tokens.append(tok_text)

            next_tok = base_tokens[step % len(base_tokens)] if step < total_frames else "<|im_end|>"
            next_id = (3000 + step + 1) if step < total_frames else 151645

            eff_src = "mlp" if controls.source == "mlp" else "residual"
            norm_mode = "raw" if controls.norm_mode == "raw" else "delta"
            want_lens = controls.logit_lens
            t_anim = step * dt_phase

            grid = self._eval_hologram_volume(scene_key, t_anim, eff_src, custom_sig=custom_sig)
            steer_snap: SteeringSnapshot = controls.steering.snapshot()
            if not steer_snap.is_empty:
                grid = apply_steering_numpy(grid, steer_snap, eff_src, propagate_ripple=True)

            u8, layer_stats, top_neurons = self._build_frame_stats(grid, norm_mode)
            router_u8, moe_meta, prev_mask = self._synth_moe_constellation(
                scene_key, t_anim, step, prev_mask, counts, custom_sig=custom_sig
            )
            attn_len = min(len(tokens), cfg.max_attn_tokens)
            attn_offset = max(0, len(tokens) - attn_len)
            attn_u8 = self._synth_harmonic_attention(attn_len, t_anim)

            top_logits = [
                {"id": next_id, "text": next_tok, "prob": 0.68},
                {"id": 60001, "text": " light", "prob": 0.12},
                {"id": 60002, "text": " wave", "prob": 0.09},
                {"id": 60003, "text": " orbit", "prob": 0.06},
                {"id": 60004, "text": " phase", "prob": 0.05},
            ]
            lens_meta = (
                self._synth_art_logit_lens(step, next_tok, next_id) if want_lens else None
            )
            compute_ms = (time.perf_counter() - t0) * 1000.0

            if step > 0:
                target_tps = controls.max_tps if controls.max_tps > 0 else default_tps
                target_dt = 1.0 / target_tps
                remaining = target_dt - (time.perf_counter() - t0)
                if remaining > 0.002:
                    await asyncio.sleep(remaining)

            total_ms = (time.perf_counter() - t0) * 1000.0
            meta: dict[str, Any] = {
                "type": "frame",
                "step": step,
                "token_index": len(tokens) - 1,
                "token_id": tok_id,
                "token_text": tok_text,
                "is_prompt": is_prompt,
                "seq_len": len(tokens),
                "attn_offset": attn_offset,
                "step_ms": round(compute_ms, 2),
                "tok_per_sec": round(1000.0 / max(total_ms, 0.5), 1),
                "source": eff_src,
                "neuron_source": eff_src,
                "norm_mode": norm_mode,
                "art_scene": scene_title,
                "layer_stats": layer_stats,
                "top_neurons": top_neurons,
                "moe": moe_meta,
                "top_logits": top_logits,
                "sampled_token": {
                    "id": next_id,
                    "text": next_tok,
                    "prob": top_logits[0]["prob"],
                    "sample_prob": top_logits[0]["prob"],
                    "rank": 1,
                },
            }
            if lens_meta is not None:
                meta["logit_lens"] = lens_meta
            if not steer_snap.is_empty:
                meta["steering"] = steer_snap.summary()

            yield ActivationFrame(
                meta=meta,
                neurons_u8=u8,
                attention_u8=attn_u8,
                router_u8=router_u8,
            )

        yield {"type": "session_end", "total_tokens": len(tokens)}
