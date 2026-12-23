"""Cortical / topographic neuron sorting for 2D Matrix and 3D Slab visualizations.

Transformer MLP neurons and residual channels exhibit permutation symmetry:
reordering indices never alters model behavior, yet raw index order scatters
functionally related neurons into salt-and-pepper static.

This module computes bijective, locality-preserving per-layer permutations
(`display_slot -> canonical_neuron_idx`) so that:
- In 3D Stack mode (`128 x ceil(N / 128)` horizontal slabs), adjacent pixels in
  both X and Y represent neurons with similar weight geometry (or co-activation
  profiles), organizing activations into coherent 2D cortical islands.
- In 2D Matrix mode (`n_layers x N`), the outer sort axis (PC1) sweeps smoothly
  left-to-right across each layer strip.
- Adjacent layers are orthogonally aligned (2x2 Procrustes in shared residual
  space) so related features line up vertically across depth.

All permutations are purely visual/index-remapping: canonical neuron indices and
activation values remain completely untouched.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

SLAB_COLS = 128


def _fast_top2_svd(
    mat: np.ndarray,
    seed: int = 42,
    n_iter: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute approximate top-2 left and right singular vectors via randomized power iteration.

    Args:
        mat: Float32 matrix of shape (D, N), where each column is a neuron's feature vector.
        seed: Deterministic RNG seed.
        n_iter: Power iteration rounds (4 gives very accurate top-2 subspace).

    Returns:
        (U2, V2) where U2 has shape (D, 2) and V2 has shape (N, 2) scaled by singular values
        (i.e. 2D coordinates of the N columns in the top-2 subspace).
    """
    x = np.asarray(mat, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {x.shape}")
    d, n = x.shape
    if n == 0 or d == 0:
        return np.zeros((d, 2), dtype=np.float32), np.zeros((n, 2), dtype=np.float32)

    # Center columns across neurons so constant offset doesn't consume PC1
    x = x - np.mean(x, axis=1, keepdims=True)
    # Guard degenerate all-zero input
    if float(np.max(np.abs(x))) < 1e-8:
        coords = np.zeros((n, 2), dtype=np.float32)
        coords[:, 0] = np.linspace(-1.0, 1.0, n, dtype=np.float32)
        return np.zeros((d, 2), dtype=np.float32), coords

    k = min(6, d, n)
    rng = np.random.default_rng(seed)

    # Use direct small-dimension eigendecomposition when either dimension is tiny
    if min(d, n) <= 12:
        u_full, s_full, vt_full = np.linalg.svd(x, full_matrices=False)
        u2 = np.zeros((d, 2), dtype=np.float32)
        v2 = np.zeros((n, 2), dtype=np.float32)
        take = min(2, s_full.shape[0])
        u2[:, :take] = u_full[:, :take]
        v2[:, :take] = (vt_full[:take, :].T * s_full[:take][None, :]).astype(np.float32)
        return u2, v2

    omega = rng.standard_normal((n, k), dtype=np.float32)
    y = x @ omega  # (D, k)
    q, _ = np.linalg.qr(y, mode="reduced")

    for _ in range(n_iter):
        z = x.T @ q  # (N, k)
        qz, _ = np.linalg.qr(z, mode="reduced")
        y = x @ qz  # (D, k)
        q, _ = np.linalg.qr(y, mode="reduced")

    # Small projected matrix B = Q^T X of shape (k, N)
    b = q.T @ x
    ub, s, vt = np.linalg.svd(b, full_matrices=False)

    u2 = np.zeros((d, 2), dtype=np.float32)
    v2 = np.zeros((n, 2), dtype=np.float32)
    take = min(2, s.shape[0])
    u2[:, :take] = (q @ ub[:, :take]).astype(np.float32)
    v2[:, :take] = (vt[:take, :].T * s[:take][None, :]).astype(np.float32)
    return u2, v2


def _align_subspace_2d(
    u_cur: np.ndarray,
    v_cur: np.ndarray,
    u_ref: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Align layer's 2D basis (u_cur, v_cur) to u_ref via 2x2 orthogonal Procrustes."""
    if u_ref is None or u_cur.shape != u_ref.shape:
        # Canonical deterministic sign orientation (largest-abs entry positive)
        u_out = u_cur.copy()
        v_out = v_cur.copy()
        for col in range(2):
            if v_out.shape[0] > 0:
                idx = int(np.argmax(np.abs(v_out[:, col])))
                if v_out[idx, col] < 0:
                    u_out[:, col] *= -1.0
                    v_out[:, col] *= -1.0
        return u_out, v_out

    # Solve min_{Q in O(2)} ||u_cur Q - u_ref||_F via SVD of u_cur^T u_ref
    cross = u_cur.T @ u_ref  # (2, 2)
    if float(np.linalg.norm(cross)) < 1e-6:
        return u_cur, v_cur
    a, _, bt = np.linalg.svd(cross)
    q_rot = (a @ bt).astype(np.float32)
    return (u_cur @ q_rot).astype(np.float32), (v_cur @ q_rot).astype(np.float32)


def compute_2d_cortical_order(coords_2d: np.ndarray, cols: int = SLAB_COLS) -> np.ndarray:
    """Map N 2D neuron coordinates bijectively onto a (rows x cols) cortical slab order.

    When folded by FS_3D (`slot = row * cols + col`):
    - Outer axis (`row`, and macro left-to-right axis in 2D Matrix) sweeps PC1.
    - Inner axis (`col`, left-to-right on each 3D slab) sweeps PC2.

    Returns:
        perm: int32 array of shape (N,) where `perm[display_slot] = canonical_neuron_idx`.
    """
    coords = np.asarray(coords_2d, dtype=np.float32)
    n = int(coords.shape[0])
    if n <= 0:
        return np.zeros((0,), dtype=np.int32)
    if coords.ndim != 2 or coords.shape[1] < 2:
        return np.arange(n, dtype=np.int32)

    # Sort globally by PC1 (with deterministic index tiebreak)
    order_pc1 = np.argsort(coords[:, 0], kind="stable").astype(np.int32)
    if n <= cols:
        return order_pc1

    perm = np.empty(n, dtype=np.int32)
    for start in range(0, n, cols):
        end = min(n, start + cols)
        band = order_pc1[start:end]
        sub_order = np.argsort(coords[band, 1], kind="stable")
        perm[start:end] = band[sub_order]
    return perm


def _extract_linear_weight_fp32(module: Any) -> np.ndarray | None:
    """Safely extract a float32 weight matrix from standard, Conv1D, or 4-bit bnb linear layers."""
    import torch

    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor):
        return None

    # Handle bitsandbytes 4-bit Params4bit if present
    quant_state = getattr(weight, "quant_state", None)
    if quant_state is not None:
        try:
            import bitsandbytes.functional as bnb_F  # type: ignore[import-untyped]

            with torch.no_grad():
                deq = bnb_F.dequantize_4bit(weight.data, quant_state)
                return deq.detach().float().cpu().numpy()
        except Exception:  # noqa: BLE001
            return None

    if weight.ndim != 2:
        return None
    with torch.no_grad():
        return weight.detach().float().cpu().numpy()


def _find_up_proj(layer: Any) -> Any | None:
    """Locate optional MLP up-projection matching down_proj for richer input+output geometry."""
    for ffn_attr in ("mlp", "block_sparse_moe", "feed_forward", "moe"):
        mlp = getattr(layer, ffn_attr, None)
        if mlp is None:
            continue
        for attr in ("up_proj", "w3", "fc1", "c_fc", "dense_h_to_4h"):
            proj = getattr(mlp, attr, None)
            if proj is not None:
                return proj
    return None


def _normalize_columns(mat: np.ndarray) -> np.ndarray:
    """L2-normalize each column so geometry reflects cosine similarity (invariant to outliers)."""
    norms = np.linalg.norm(mat, axis=0, keepdims=True)
    return mat / np.maximum(norms, 1e-6)


def compute_model_weight_topology(
    model: Any,
    hook_bank: Any,
    source: str = "mlp",
    cols: int = SLAB_COLS,
) -> dict[str, Any]:
    """Compute a deterministic cortical permutation from real PyTorch model weights.

    - Dense `mlp`: Uses each layer's `down_proj` columns (output directions in the
      residual stream, optionally concatenated with `up_proj` input directions),
      aligned across layers via 2x2 orthogonal Procrustes in residual space.
    - `residual` (and MoE `mlp`, which lives in residual `hidden_dim` space):
      Computes a shared topographic map of residual channels from the model's
      embedding / `lm_head` vocabulary geometry so channels remain vertically
      aligned across all layers while clustering semantically related channels.
    """
    from neural_scope.hooks import find_mlp_down_proj

    eff_source = "mlp" if source == "mlp" else "residual"
    n_layers = int(hook_bank.n_layers)
    n_phys = len(hook_bank.layers)
    loop_schedule = getattr(hook_bank, "loop_schedule", None)

    if eff_source == "mlp" and not hook_bank.is_moe:
        n_dim = int(hook_bank.mlp_dim)
        hidden_dim = int(hook_bank.hidden_dim)
        phys_perms = np.empty((n_phys, n_dim), dtype=np.int32)
        u_prev: np.ndarray | None = None
        used_weights = 0

        for l_idx, layer in enumerate(hook_bank.layers):
            down_w: np.ndarray | None = None
            try:
                down_proj = find_mlp_down_proj(layer)
                raw_w = _extract_linear_weight_fp32(down_proj)
                if raw_w is not None:
                    if raw_w.shape == (hidden_dim, n_dim):
                        down_w = raw_w
                    elif raw_w.shape == (n_dim, hidden_dim):
                        down_w = raw_w.T
            except Exception as exc:  # noqa: BLE001
                logger.debug("Topology down_proj extraction skipped on L%d: %s", l_idx, exc)

            if down_w is None:
                phys_perms[l_idx] = np.arange(n_dim, dtype=np.int32)
                continue

            used_weights += 1
            feat = _normalize_columns(down_w)

            # Optionally pair with up_proj input direction (also in residual space)
            up_proj = _find_up_proj(layer)
            if up_proj is not None:
                up_raw = _extract_linear_weight_fp32(up_proj)
                up_w: np.ndarray | None = None
                if up_raw is not None:
                    if up_raw.shape == (n_dim, hidden_dim):
                        up_w = up_raw.T  # (hidden_dim, n_dim)
                    elif up_raw.shape == (hidden_dim, n_dim):
                        up_w = up_raw
                if up_w is not None:
                    feat = np.concatenate([feat, _normalize_columns(up_w)], axis=0)

            u2, v2 = _fast_top2_svd(feat, seed=1000 + l_idx, n_iter=4)
            u_aligned, v_aligned = _align_subspace_2d(u2, v2, u_prev)
            u_prev = u_aligned
            phys_perms[l_idx] = compute_2d_cortical_order(v_aligned, cols=cols)

        if loop_schedule is not None and loop_schedule.is_looped:
            perms = np.empty((n_layers, n_dim), dtype=np.int32)
            for v in range(n_layers):
                p_idx = int(loop_schedule.visit_map[v]["physical_layer"])
                perms[v] = phys_perms[p_idx]
        else:
            perms = phys_perms

        return {
            "source": eff_source,
            "mode": "weights",
            "n_layers": n_layers,
            "n_neurons": n_dim,
            "slab_cols": cols,
            "shared_across_layers": False,
            "method": (
                "MLP down_proj + up_proj residual-space cosine PCA (Procrustes-aligned)"
                if used_weights > 0
                else "Identity fallback (quantized weights unavailable)"
            ),
            "perm": perms,
        }

    # Shared residual-space geometry for `residual` and MoE `mlp` (hidden_dim channels)
    n_dim = int(hook_bank.hidden_dim)
    sample_rows: list[np.ndarray] = []

    # 1. Input embeddings / lm_head vocabulary directions (subsampled <= 4096 rows for speed)
    emb_module = None
    get_in = getattr(model, "get_input_embeddings", None)
    if callable(get_in):
        emb_module = get_in()
    if emb_module is None:
        emb_module = getattr(hook_bank, "lm_head", None)

    if emb_module is not None:
        emb_w = _extract_linear_weight_fp32(emb_module)
        if emb_w is not None and emb_w.ndim == 2:
            if emb_w.shape[1] == n_dim:
                vocab_w = emb_w
            elif emb_w.shape[0] == n_dim:
                vocab_w = emb_w.T
            else:
                vocab_w = None
            if vocab_w is not None and vocab_w.shape[0] > 0:
                max_rows = 4096
                if vocab_w.shape[0] > max_rows:
                    rng = np.random.default_rng(2026)
                    sel = rng.choice(vocab_w.shape[0], size=max_rows, replace=False)
                    sel.sort()
                    vocab_w = vocab_w[sel]
                sample_rows.append(vocab_w)

    # 2. Fallback: gather first few attention q_proj / o_proj matrices if embeddings unavailable
    if not sample_rows:
        for l_idx in range(min(n_phys, 4)):
            attn = getattr(hook_bank.layers[l_idx], "self_attn", None) or getattr(
                hook_bank.layers[l_idx], "attn", None
            )
            if attn is None:
                continue
            for attr in ("q_proj", "o_proj", "c_attn", "c_proj"):
                proj = getattr(attn, attr, None)
                if proj is None:
                    continue
                w = _extract_linear_weight_fp32(proj)
                if w is None or w.ndim != 2:
                    continue
                if w.shape[1] == n_dim:
                    sample_rows.append(w[: min(512, w.shape[0]), :])
                    break
                if w.shape[0] == n_dim:
                    sample_rows.append(w[:, : min(512, w.shape[1])].T)
                    break

    if sample_rows:
        feat = _normalize_columns(np.concatenate(sample_rows, axis=0))
        _, v2 = _fast_top2_svd(feat, seed=2026, n_iter=4)
        shared_perm = compute_2d_cortical_order(v2, cols=cols)
        method = "Residual-stream embedding vocabulary geometry (vertically aligned across layers)"
    else:
        shared_perm = np.arange(n_dim, dtype=np.int32)
        method = "Identity fallback"

    perms = np.broadcast_to(shared_perm[None, :], (n_layers, n_dim)).copy()
    return {
        "source": eff_source,
        "mode": "weights",
        "n_layers": n_layers,
        "n_neurons": n_dim,
        "slab_cols": cols,
        "shared_across_layers": True,
        "method": method,
        "perm": perms,
    }


def compute_coactivation_topology(
    frames_u8: np.ndarray,
    cols: int = SLAB_COLS,
) -> dict[str, Any]:
    """Compute a live cortical permutation from captured session activation frames.

    Args:
        frames_u8: uint8 array of shape (T, L, N) with 128 = 0.0 signed activations.
        cols: Slab width for 2D folding (128).
    """
    arr = np.asarray(frames_u8, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected (T, L, N) frames array, got shape {arr.shape}")
    t_steps, n_layers, n_dim = arr.shape
    signed = (arr - 128.0) / 127.0  # (T, L, N)

    perms = np.empty((n_layers, n_dim), dtype=np.int32)
    u_prev: np.ndarray | None = None
    for l_idx in range(n_layers):
        mat = signed[:, l_idx, :]  # (T, N)
        if t_steps < 2:
            perms[l_idx] = np.arange(n_dim, dtype=np.int32)
            continue
        # Temporal-signature cosine normalization for active neurons
        col_norms = np.linalg.norm(mat, axis=0, keepdims=True)
        normed = mat / np.maximum(col_norms, 0.15)
        u2, v2 = _fast_top2_svd(normed, seed=3000 + l_idx, n_iter=4)
        u_aligned, v_aligned = _align_subspace_2d(u2, v2, u_prev)
        u_prev = u_aligned
        perms[l_idx] = compute_2d_cortical_order(v_aligned, cols=cols)

    return {
        "mode": "coact",
        "n_layers": n_layers,
        "n_neurons": n_dim,
        "n_frames": t_steps,
        "slab_cols": cols,
        "shared_across_layers": False,
        "method": f"Live session co-activation PCA across {t_steps} tokens (Procrustes-aligned)",
        "perm": perms,
    }


def serialize_topology_payload(topo: dict[str, Any]) -> dict[str, Any]:
    """Convert a topology result dict into a compact JSON-serializable payload.

    When `shared_across_layers` is True, sends a single 1D `perm_shared` list
    (L times smaller over the wire!). Otherwise sends compact base64-encoded
    little-endian int32 bytes in `perm_i32_b64` (fast to decode zero-copy in JS).
    """
    import base64

    perm: np.ndarray = np.ascontiguousarray(topo["perm"], dtype="<i4")
    payload: dict[str, Any] = {
        "source": topo.get("source", "mlp"),
        "mode": topo.get("mode", "weights"),
        "n_layers": int(topo["n_layers"]),
        "n_neurons": int(topo["n_neurons"]),
        "slab_cols": int(topo.get("slab_cols", SLAB_COLS)),
        "shared_across_layers": bool(topo.get("shared_across_layers", False)),
        "method": str(topo.get("method", "")),
    }
    if payload["shared_across_layers"] and perm.shape[0] > 0:
        row0 = np.ascontiguousarray(perm[0], dtype="<i4")
        payload["perm_i32_b64"] = base64.b64encode(row0.tobytes()).decode("ascii")
    else:
        payload["perm_i32_b64"] = base64.b64encode(perm.tobytes()).decode("ascii")
    return payload
