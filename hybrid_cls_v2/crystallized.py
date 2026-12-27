# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Crystallized Attention: Fixed-State Carriers and Pinned-Sink Ward Archives.

Inspired by Foss (2026), *"Crystallized Attention: Fixed-State Carriers and Exact
Index Correction for the Full-Attention Heads of a 27B Hybrid Language Model"*.

Provides strictly O(1) constant-memory, zero-gradient streaming compression for
the full-attention heads of hybrid recurrent + attention language models (such as
Qwen4-MoE / `Qwen4HybridMiniModel`):

  1. `CrystallizedConfig`: Hyperparameters controlling frontier size `F`, Ward
     atom capacity `R`, pinned sink tokens `S`, head sharpness threshold, carrier
     decay, exact `log(count)` logit bias, and index correction.
  2. `classify_head_sharpness` / `HeadSharpnessReport`: Per-head normalized
     causal attention entropy and top-1 mass classifier separating sharp recall
     heads from diffuse heads.
  3. `FixedStateCarrier`: O(1) positive-feature associative state carrier for
     diffuse heads, paired with exact pinned sink + recent frontier.
  4. `PinnedSinkWardArchive`: O(1) pinned-sink + recent frontier + vectorized
     Ward minimum-variance hierarchical merging archive with exact `log(count)`
     logit bias and count-weighted mean position tracking for sharp recall heads.
  5. `CrystallizedAttentionLayerState`, `CrystallizedModelState`, and
     `crystallize_model_prefill`: End-to-end hybrid model streaming prefill with
     zero gradient steps and strictly O(1) physical tensor memory.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hippocampus import QuantizedKVTensor, dequantize_tensor_kv, quantize_tensor_kv
from .model_compat import _apply_rope


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _apply_rope_at_positions(
    x: torch.Tensor,
    positions: torch.Tensor,
    theta: float = 10000.0,
) -> torch.Tensor:
    """Apply rotary position embeddings to `x` (`[..., T, D]`) at arbitrary float `positions` (`[..., T]`)."""
    d_head = x.shape[-1]
    half = d_head // 2
    inv_freq = 1.0 / (float(theta) ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / float(half)))
    pos = positions.to(device=x.device, dtype=torch.float32)
    freqs = pos.unsqueeze(-1) * inv_freq
    cos = freqs.cos().to(dtype=x.dtype)
    sin = freqs.sin().to(dtype=x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def _deduplicated_tensor_bytes(tensors: Iterable[Optional[torch.Tensor]]) -> int:
    """Return exact deduplicated physical byte footprint across tensors."""
    seen_ptrs: set[int] = set()
    total = 0
    for t in tensors:
        if t is None:
            continue
        storage = t.untyped_storage()
        ptr = int(storage.data_ptr())
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        total += int(storage.nbytes())
    return total


def _normalize_kv_input(
    k: torch.Tensor, v: torch.Tensor, expected_heads: int, expected_k_dim: int, expected_v_dim: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalize streaming KV inputs from [H, T, D] or [1, H, T, D] to [H, T, D]."""
    if k.ndim == 4:
        if k.shape[0] != 1 or v.shape[0] != 1:
            raise ValueError(
                f"Streaming crystallized state supports batch size 1, got k={tuple(k.shape)}, v={tuple(v.shape)}"
            )
        k = k.squeeze(0)
        v = v.squeeze(0)
    if k.ndim != 3 or v.ndim != 3:
        raise ValueError(f"Expected 3D [H, T, D] or 4D [1, H, T, D] tensors, got k={tuple(k.shape)}, v={tuple(v.shape)}")
    if k.shape[0] != expected_heads or v.shape[0] != expected_heads:
        raise ValueError(f"Expected {expected_heads} heads, got k={k.shape[0]}, v={v.shape[0]}")
    if k.shape[1] != v.shape[1]:
        raise ValueError(f"Key/value sequence length mismatch: k={k.shape[1]}, v={v.shape[1]}")
    if k.shape[2] != expected_k_dim or v.shape[2] != expected_v_dim:
        raise ValueError(
            f"Head dim mismatch: expected ({expected_k_dim}, {expected_v_dim}), got ({k.shape[2]}, {v.shape[2]})"
        )
    return k, v


_DTYPE_TO_CODE: Dict[torch.dtype, int] = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
    torch.float64: 3,
    torch.int64: 4,
    torch.int32: 5,
}
_CODE_TO_DTYPE: Dict[int, torch.dtype] = {v: k for k, v in _DTYPE_TO_CODE.items()}


def _tensor_to_raw_bytes(t: torch.Tensor) -> bytes:
    """Serialize tensor payload as raw little-endian bytes (pickle-free, bf16-safe)."""
    cpu_t = t.detach().cpu().contiguous()
    if cpu_t.numel() == 0:
        return b""
    return cpu_t.view(torch.uint8).reshape(-1).numpy().tobytes()


def _raw_bytes_to_tensor(
    buf: memoryview, offset: int, shape: Tuple[int, ...], dtype: torch.dtype
) -> Tuple[torch.Tensor, int]:
    """Deserialize tensor payload from raw bytes buffer."""
    numel = 1
    for s in shape:
        numel *= s
    elem_size = torch.empty((), dtype=dtype).element_size()
    nbytes = numel * elem_size
    if nbytes == 0:
        return torch.empty(shape, dtype=dtype), offset
    chunk = bytes(buf[offset : offset + nbytes])
    t = torch.frombuffer(bytearray(chunk), dtype=torch.uint8).view(dtype).reshape(shape).contiguous().clone()
    return t, offset + nbytes


def _compute_cumulant_delta(
    q_f: torch.Tensor,
    var_k: torch.Tensor,
    atom_pos: torch.Tensor,
    rope_theta: Optional[float],
    use_pre_rope_ward: bool,
    n_rep: int,
) -> torch.Tensor:
    """Compute 2nd-order cumulant variance correction Delta_b (`[B, H_q, T_q, M_a]`).

    For pre-RoPE Ward keys rotated at `atom_pos`, rotates the diagonal covariance
    `diag(var_k)` by `R(atom_pos)` in O(H * M_a * D) with zero 5D intermediates:
      q^T R(p) diag(v1, v2) R(p)^T q
      = q1^2 (v1 cos^2 + v2 sin^2) + q2^2 (v1 sin^2 + v2 cos^2)
        + 2 q1 q2 (v1 - v2) cos sin
    """
    d_k = q_f.shape[-1]
    if use_pre_rope_ward and rope_theta is not None:
        half = d_k // 2
        inv_freq = 1.0 / (
            float(rope_theta) ** (torch.arange(0, half, device=var_k.device, dtype=torch.float32) / float(half))
        )
        freqs = atom_pos.to(device=var_k.device, dtype=torch.float32).unsqueeze(-1) * inv_freq
        cos = freqs.cos()
        sin = freqs.sin()
        cos2 = cos * cos
        sin2 = sin * sin
        cossin = cos * sin

        v1, v2 = var_k[..., :half], var_k[..., half:]
        var_rot = torch.cat([v1 * cos2 + v2 * sin2, v1 * sin2 + v2 * cos2], dim=-1)
        var_cross = (v1 - v2) * cossin
        if n_rep > 1:
            var_rot = var_rot.repeat_interleave(n_rep, dim=0)
            var_cross = var_cross.repeat_interleave(n_rep, dim=0)

        q_sq = q_f.pow(2)
        q_cross = 2.0 * q_f[..., :half] * q_f[..., half:]
        quad = (
            torch.einsum("bhtd,hmd->bhtm", q_sq, var_rot)
            + torch.einsum("bhtd,hmd->bhtm", q_cross, var_cross)
        ).clamp(min=0.0)
        return quad / (2.0 * float(d_k))

    if n_rep > 1:
        var_k = var_k.repeat_interleave(n_rep, dim=0)
    return torch.einsum("bhtd,hmd->bhtm", q_f.pow(2), var_k) / (2.0 * float(d_k))


# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------


@dataclass
class CrystallizedConfig:
    """Configuration for Crystallized Attention (O(1) per-head compression)."""

    frontier_tokens: int = 128
    ward_atoms: int = 128
    pin_sink_tokens: int = 1
    sharpness_threshold: float = 0.35
    carrier_decay: float = 1.0
    use_log_count_bias: bool = True
    use_index_correction: bool = True
    top1_mass_threshold: float = 0.60
    use_pre_rope_ward: bool = True
    use_cumulant_delta: bool = True

    def __post_init__(self) -> None:
        if self.frontier_tokens < 0:
            raise ValueError(f"frontier_tokens must be >= 0, got {self.frontier_tokens}")
        if self.ward_atoms < 0:
            raise ValueError(f"ward_atoms must be >= 0, got {self.ward_atoms}")
        if self.pin_sink_tokens < 0:
            raise ValueError(f"pin_sink_tokens must be >= 0, got {self.pin_sink_tokens}")
        if not (0.0 <= self.sharpness_threshold <= 1.0):
            raise ValueError(f"sharpness_threshold must be in [0, 1], got {self.sharpness_threshold}")
        if not (0.0 < self.carrier_decay <= 1.0):
            raise ValueError(f"carrier_decay must be in (0, 1], got {self.carrier_decay}")
        if not (0.0 <= self.top1_mass_threshold <= 1.0):
            raise ValueError(f"top1_mass_threshold must be in [0, 1], got {self.top1_mass_threshold}")


# ---------------------------------------------------------------------------
# 2. Per-Head Sharpness Classifier
# ---------------------------------------------------------------------------


@dataclass
class HeadSharpnessReport:
    """Per-head causal attention sharpness classification report."""

    sharp_head_indices: List[int]
    diffuse_head_indices: List[int]
    mean_norm_entropy: torch.Tensor  # [H] float32
    mean_top1_mass: torch.Tensor     # [H] float32
    sharpness_threshold: float
    top1_mass_threshold: float


@torch.no_grad()
def classify_head_sharpness(
    q: torch.Tensor,
    k: torch.Tensor,
    sharpness_threshold: float = 0.35,
    top1_mass_threshold: float = 0.60,
) -> HeadSharpnessReport:
    """Classify attention heads into sharp recall vs diffuse heads.

    Given causal `(q, k)` of shape `[B, H, T, D]` (supports GQA where `k` has
    `H_kv` dividing `H`), computes per-head:
      - `mean_norm_entropy`: mean normalized causal attention entropy `H_h(t) / log(t + 1)`
        for `t >= 1` (bounded in `[0, 1]`; `0` for one-hot copy, `1` for uniform).
      - `mean_top1_mass`: mean maximum attention weight `max_j p(t, j)` for `t >= 1`.

    Heads with `mean_norm_entropy <= sharpness_threshold` or
    `mean_top1_mass >= top1_mass_threshold` are classified as **sharp**
    (`PinnedSinkWardArchive`); the rest are **diffuse** (`FixedStateCarrier`).
    """
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"Expected 4D [B, H, T, D] tensors, got q={tuple(q.shape)}, k={tuple(k.shape)}")
    bsz, n_heads, seq_len, head_dim = q.shape
    if k.shape[0] != bsz or k.shape[2] != seq_len or k.shape[3] != head_dim:
        raise ValueError(f"Incompatible shapes: q={tuple(q.shape)}, k={tuple(k.shape)}")

    if k.shape[1] != n_heads:
        if n_heads % k.shape[1] != 0:
            raise ValueError(f"q heads ({n_heads}) must be divisible by k heads ({k.shape[1]})")
        k_exp = k.repeat_interleave(n_heads // k.shape[1], dim=1)
    else:
        k_exp = k

    if seq_len <= 1:
        mean_norm_entropy = torch.zeros(n_heads, dtype=torch.float32, device=q.device)
        mean_top1_mass = torch.ones(n_heads, dtype=torch.float32, device=q.device)
        return HeadSharpnessReport(
            sharp_head_indices=list(range(n_heads)),
            diffuse_head_indices=[],
            mean_norm_entropy=mean_norm_entropy,
            mean_top1_mass=mean_top1_mass,
            sharpness_threshold=float(sharpness_threshold),
            top1_mass_threshold=float(top1_mass_threshold),
        )

    qf = q.detach().float()
    kf = k_exp.detach().float()
    scale = 1.0 / math.sqrt(float(head_dim))
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale  # [B, H, T, T]

    causal_mask = torch.triu(
        torch.ones((seq_len, seq_len), device=q.device, dtype=torch.bool),
        diagonal=1,
    )
    scores = scores.masked_fill(causal_mask.view(1, 1, seq_len, seq_len), float("-inf"))
    probs = F.softmax(scores, dim=-1)  # [B, H, T, T]

    # Exclude position t=0 because a 1-element distribution always has H=0 and top1=1.
    probs_valid = probs[:, :, 1:, :]  # [B, H, T-1, T]
    log_probs = torch.log(probs_valid.clamp(min=1e-12))
    entropy = -(probs_valid * log_probs).sum(dim=-1)  # [B, H, T-1]

    # Normalize each row t >= 1 by log(t + 1) so uniform attention has norm entropy == 1.0
    pos_counts = torch.arange(2, seq_len + 1, device=q.device, dtype=torch.float32)  # [T-1]
    max_entropy = torch.log(pos_counts).view(1, 1, seq_len - 1)
    norm_entropy = (entropy / max_entropy).clamp(0.0, 1.0)

    top1_mass = probs_valid.amax(dim=-1)  # [B, H, T-1]

    mean_norm_entropy = norm_entropy.mean(dim=(0, 2)).cpu()  # [H]
    mean_top1_mass = top1_mass.mean(dim=(0, 2)).cpu()        # [H]

    sharp_indices: List[int] = []
    diffuse_indices: List[int] = []
    for h in range(n_heads):
        h_ent = float(mean_norm_entropy[h].item())
        h_top1 = float(mean_top1_mass[h].item())
        if h_ent <= sharpness_threshold or h_top1 >= top1_mass_threshold:
            sharp_indices.append(h)
        else:
            diffuse_indices.append(h)

    return HeadSharpnessReport(
        sharp_head_indices=sharp_indices,
        diffuse_head_indices=diffuse_indices,
        mean_norm_entropy=mean_norm_entropy,
        mean_top1_mass=mean_top1_mass,
        sharpness_threshold=float(sharpness_threshold),
        top1_mass_threshold=float(top1_mass_threshold),
    )


# ---------------------------------------------------------------------------
# 3. Fixed-State Carrier (Diffuse Heads, Strictly O(1))
# ---------------------------------------------------------------------------


def _positive_feature_map(x: torch.Tensor) -> torch.Tensor:
    """Normalized positive feature map phi(x) = normalize(elu(x) + 1)."""
    phi = F.elu(x.float()) + 1.0
    return phi / phi.norm(dim=-1, keepdim=True).clamp(min=1e-6)


_FSCA_MAGIC = b"FSCA"
_FSCA_VERSION = 2
_FSCA_HEADER_V1_FMT = "<4sBBIIIIIIIIIIdddBB"
_FSCA_HEADER_FMT = "<4sBBIIIIIIIIIIdddBBB"


class FixedStateCarrier:
    """Strictly O(1) fixed-state associative carrier for diffuse attention heads.

    Maintains:
      - Pinned initial sink: `sink_k [H_d, S, D_k]`, `sink_v [H_d, S, D_v]`
      - Exact recent frontier: `frontier_k [H_d, F, D_k]`, `frontier_v [H_d, F, D_v]`
      - Decayed associative state: `kv_state [H_d, D_k, D_v]`, `k_norm_state [H_d, D_k]`

    All buffers are preallocated once at fixed shapes and mutated in-place,
    guaranteeing constant physical memory (`exact_bytes()`) independent of sequence
    length `L` and zero gradient steps.
    """

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        value_dim: Optional[int] = None,
        config: Optional[CrystallizedConfig] = None,
        dtype: torch.dtype = torch.float32,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.value_dim = int(head_dim if value_dim is None else value_dim)
        self.config = config or CrystallizedConfig()
        self.dtype = dtype
        self.device = torch.device(device)

        s_cap = self.config.pin_sink_tokens
        f_cap = self.config.frontier_tokens

        self.sink_k = torch.zeros((self.num_heads, s_cap, self.head_dim), dtype=dtype, device=self.device)
        self.sink_v = torch.zeros((self.num_heads, s_cap, self.value_dim), dtype=dtype, device=self.device)
        self.frontier_k = torch.zeros((self.num_heads, f_cap, self.head_dim), dtype=dtype, device=self.device)
        self.frontier_v = torch.zeros((self.num_heads, f_cap, self.value_dim), dtype=dtype, device=self.device)
        self.kv_state = torch.zeros(
            (self.num_heads, self.head_dim, self.value_dim), dtype=torch.float32, device=self.device
        )
        self.k_norm_state = torch.zeros((self.num_heads, self.head_dim), dtype=torch.float32, device=self.device)

        self.active_sink: int = 0
        self.active_frontier: int = 0
        self.carrier_tokens: int = 0
        self.total_tokens_seen: int = 0

    @torch.no_grad()
    def _absorb_into_carrier(self, k_ev: torch.Tensor, v_ev: torch.Tensor) -> None:
        """Absorb evicted tokens [H_d, E, D] into decayed associative carrier state."""
        e_len = int(k_ev.shape[1])
        if e_len == 0:
            return
        gamma = float(self.config.carrier_decay)
        phi_k = _positive_feature_map(k_ev)  # [H_d, E, D_k] float32
        vf = v_ev.detach().float()           # [H_d, E, D_v] float32

        # Decay existing state by gamma^E when gamma < 1.0; exact undiscounted sum when gamma == 1.0
        if gamma < 1.0:
            self.kv_state.mul_(gamma ** e_len)
            self.k_norm_state.mul_(gamma ** e_len)

            # Weight newest evicted token by gamma^0, oldest by gamma^(E-1)
            exponents = torch.arange(e_len - 1, -1, -1, device=phi_k.device, dtype=torch.float32)
            weights = (gamma ** exponents).view(1, e_len, 1)
            phi_k_w = phi_k * weights
        else:
            phi_k_w = phi_k

        self.kv_state.add_(torch.einsum("htd,htv->hdv", phi_k_w, vf))
        self.k_norm_state.add_(phi_k_w.sum(dim=1))
        self.carrier_tokens += e_len

    @torch.no_grad()
    def update(self, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        """Stream new KV tokens [H_d, T, D] or [1, H_d, T, D] into the carrier (zero gradients)."""
        k_in, v_in = _normalize_kv_input(k_new, v_new, self.num_heads, self.head_dim, self.value_dim)
        t_len = int(k_in.shape[1])
        if t_len == 0:
            return

        k_in = k_in.detach().to(device=self.device, dtype=self.dtype)
        v_in = v_in.detach().to(device=self.device, dtype=self.dtype)

        s_cap = self.config.pin_sink_tokens
        f_cap = self.config.frontier_tokens

        offset = 0
        # 1. Fill pinned sink (immutable once filled)
        if self.active_sink < s_cap:
            take = min(s_cap - self.active_sink, t_len)
            self.sink_k[:, self.active_sink : self.active_sink + take].copy_(k_in[:, :take])
            self.sink_v[:, self.active_sink : self.active_sink + take].copy_(v_in[:, :take])
            self.active_sink += take
            offset += take

        # 2. Push remaining tokens into frontier, spilling oldest into carrier
        if offset < t_len:
            k_rem = k_in[:, offset:]
            v_rem = v_in[:, offset:]
            if f_cap == 0:
                self._absorb_into_carrier(k_rem, v_rem)
            else:
                if self.active_frontier > 0:
                    k_comb = torch.cat([self.frontier_k[:, : self.active_frontier], k_rem], dim=1)
                    v_comb = torch.cat([self.frontier_v[:, : self.active_frontier], v_rem], dim=1)
                else:
                    k_comb = k_rem
                    v_comb = v_rem

                total_f = int(k_comb.shape[1])
                if total_f <= f_cap:
                    self.frontier_k[:, :total_f].copy_(k_comb)
                    self.frontier_v[:, :total_f].copy_(v_comb)
                    self.active_frontier = total_f
                else:
                    ov = total_f - f_cap
                    self._absorb_into_carrier(k_comb[:, :ov], v_comb[:, :ov])
                    self.frontier_k.copy_(k_comb[:, ov:])
                    self.frontier_v.copy_(v_comb[:, ov:])
                    self.active_frontier = f_cap

        self.total_tokens_seen += t_len

    def attend(
        self,
        q: torch.Tensor,
        query_pos: Optional[Union[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Attend queries `[H_q, T_q, D_k]` or `[B, H_q, T_q, D_k]` over sink + frontier + carrier."""
        squeeze_batch = False
        if q.ndim == 3:
            q_4d = q.unsqueeze(0)
            squeeze_batch = True
        elif q.ndim == 4:
            q_4d = q
        else:
            raise ValueError(f"Expected 3D or 4D query tensor, got shape {tuple(q.shape)}")

        bsz, q_heads, t_q, d_k = q_4d.shape
        if d_k != self.head_dim:
            raise ValueError(f"Query head_dim {d_k} != carrier head_dim {self.head_dim}")
        if q_heads % self.num_heads != 0:
            raise ValueError(f"Query heads ({q_heads}) must be a multiple of carrier KV heads ({self.num_heads})")
        n_rep = q_heads // self.num_heads

        if self.total_tokens_seen == 0:
            out = torch.zeros((bsz, q_heads, t_q, self.value_dim), dtype=q.dtype, device=q.device)
            return out.squeeze(0) if squeeze_batch else out

        q_f = q_4d.to(device=self.device, dtype=torch.float32)

        # Assemble exact sink + frontier KV
        k_parts: List[torch.Tensor] = []
        v_parts: List[torch.Tensor] = []
        pos_parts: List[torch.Tensor] = []
        if self.active_sink > 0:
            k_parts.append(self.sink_k[:, : self.active_sink])
            v_parts.append(self.sink_v[:, : self.active_sink])
            pos_parts.append(torch.arange(0, self.active_sink, device=self.device, dtype=torch.float32))
        if self.active_frontier > 0:
            k_parts.append(self.frontier_k[:, : self.active_frontier])
            v_parts.append(self.frontier_v[:, : self.active_frontier])
            f_start = self.total_tokens_seen - self.active_frontier
            pos_parts.append(
                torch.arange(f_start, self.total_tokens_seen, device=self.device, dtype=torch.float32)
            )

        m_exact = self.active_sink + self.active_frontier
        out_exact: Optional[torch.Tensor] = None
        if m_exact > 0:
            k_ex = torch.cat(k_parts, dim=1).float()  # [H_d, M, D_k]
            v_ex = torch.cat(v_parts, dim=1).float()  # [H_d, M, D_v]
            if n_rep > 1:
                k_ex = k_ex.repeat_interleave(n_rep, dim=0)
                v_ex = v_ex.repeat_interleave(n_rep, dim=0)
            scores = torch.matmul(q_f, k_ex.unsqueeze(0).transpose(-2, -1)) / math.sqrt(float(d_k))

            if query_pos is not None and self.config.use_index_correction:
                pos_ex = torch.cat(pos_parts, dim=0)  # [M]
                if isinstance(query_pos, int):
                    q_p = torch.arange(query_pos, query_pos + t_q, device=self.device, dtype=torch.float32)
                else:
                    q_p = query_pos.to(device=self.device, dtype=torch.float32).reshape(t_q)
                mask = pos_ex.view(1, 1, 1, m_exact) > q_p.view(1, 1, t_q, 1)
                scores = scores.masked_fill(mask, float("-inf"))

            weights = F.softmax(scores, dim=-1)
            weights = torch.nan_to_num(weights, nan=0.0)
            out_exact = torch.matmul(weights, v_ex.unsqueeze(0))

        if self.carrier_tokens == 0:
            assert out_exact is not None
            out = out_exact.to(device=q.device, dtype=q.dtype)
            return out.squeeze(0) if squeeze_batch else out

        # Carrier readout
        phi_q = _positive_feature_map(q_f)  # [B, H_q, T_q, D_k]
        kv_st = self.kv_state.repeat_interleave(n_rep, dim=0) if n_rep > 1 else self.kv_state
        kn_st = self.k_norm_state.repeat_interleave(n_rep, dim=0) if n_rep > 1 else self.k_norm_state

        num = torch.einsum("bhtd,hdv->bhtv", phi_q, kv_st)
        den = torch.einsum("bhtd,hd->bht", phi_q, kn_st).clamp(min=1e-6)
        out_carrier = num / den.unsqueeze(-1)

        if out_exact is None:
            out = out_carrier.to(device=q.device, dtype=q.dtype)
            return out.squeeze(0) if squeeze_batch else out

        # Smooth, bounded combination between exact sink+frontier and carrier readout
        w_carrier = (den / (den + float(m_exact))).unsqueeze(-1)
        out = ((1.0 - w_carrier) * out_exact + w_carrier * out_carrier).to(device=q.device, dtype=q.dtype)
        return out.squeeze(0) if squeeze_batch else out

    def attend_with_query_kv(
        self,
        q: torch.Tensor,
        k_q: torch.Tensor,
        v_q: torch.Tensor,
        query_pos: Optional[Union[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Attend causally over `[past_carrier_state | current_query_kv]` WITHOUT mutating state."""
        squeeze_batch = False
        if q.ndim == 3:
            q_4d = q.unsqueeze(0)
            squeeze_batch = True
        elif q.ndim == 4:
            q_4d = q
        else:
            raise ValueError(f"Expected 3D or 4D query tensor, got shape {tuple(q.shape)}")

        k_4d = k_q.unsqueeze(0) if k_q.ndim == 3 else k_q
        v_4d = v_q.unsqueeze(0) if v_q.ndim == 3 else v_q
        if k_4d.ndim != 4 or v_4d.ndim != 4:
            raise ValueError(
                f"Expected 3D or 4D query KV tensors, got k_q={tuple(k_q.shape)}, v_q={tuple(v_q.shape)}"
            )

        bsz, q_heads, t_q, d_k = q_4d.shape
        if d_k != self.head_dim:
            raise ValueError(f"Query head_dim {d_k} != carrier head_dim {self.head_dim}")
        if q_heads % self.num_heads != 0:
            raise ValueError(f"Query heads ({q_heads}) must be a multiple of carrier KV heads ({self.num_heads})")
        if k_4d.shape != (bsz, self.num_heads, t_q, self.head_dim):
            raise ValueError(
                f"Expected k_q shape {(bsz, self.num_heads, t_q, self.head_dim)}, got {tuple(k_4d.shape)}"
            )
        if v_4d.shape != (bsz, self.num_heads, t_q, self.value_dim):
            raise ValueError(
                f"Expected v_q shape {(bsz, self.num_heads, t_q, self.value_dim)}, got {tuple(v_4d.shape)}"
            )

        if t_q == 0:
            out = torch.zeros((bsz, q_heads, 0, self.value_dim), dtype=q.dtype, device=q.device)
            return out.squeeze(0) if squeeze_batch else out

        n_rep = q_heads // self.num_heads
        q_f = q_4d.to(device=self.device, dtype=torch.float32)
        k_qf = k_4d.to(device=self.device, dtype=torch.float32)
        v_qf = v_4d.to(device=self.device, dtype=torch.float32)

        # Assemble exact [sink | frontier | k_q] without mutating carrier buffers
        k_parts: List[torch.Tensor] = []
        v_parts: List[torch.Tensor] = []
        pos_parts: List[torch.Tensor] = []

        if self.active_sink > 0:
            k_parts.append(self.sink_k[:, : self.active_sink].float().unsqueeze(0).expand(bsz, -1, -1, -1))
            v_parts.append(self.sink_v[:, : self.active_sink].float().unsqueeze(0).expand(bsz, -1, -1, -1))
            pos_parts.append(torch.arange(0, self.active_sink, device=self.device, dtype=torch.float32))
        if self.active_frontier > 0:
            k_parts.append(self.frontier_k[:, : self.active_frontier].float().unsqueeze(0).expand(bsz, -1, -1, -1))
            v_parts.append(self.frontier_v[:, : self.active_frontier].float().unsqueeze(0).expand(bsz, -1, -1, -1))
            f_start = self.total_tokens_seen - self.active_frontier
            pos_parts.append(
                torch.arange(f_start, self.total_tokens_seen, device=self.device, dtype=torch.float32)
            )

        k_parts.append(k_qf)
        v_parts.append(v_qf)
        pos_parts.append(
            torch.arange(
                self.total_tokens_seen,
                self.total_tokens_seen + t_q,
                device=self.device,
                dtype=torch.float32,
            )
        )

        m_exact = self.active_sink + self.active_frontier + t_q
        k_ex = torch.cat(k_parts, dim=2)   # [B, H_d, M_exact, D_k]
        v_ex = torch.cat(v_parts, dim=2)   # [B, H_d, M_exact, D_v]
        pos_ex = torch.cat(pos_parts, dim=0)  # [M_exact]

        if n_rep > 1:
            k_ex = k_ex.repeat_interleave(n_rep, dim=1)
            v_ex = v_ex.repeat_interleave(n_rep, dim=1)

        scores = torch.matmul(q_f, k_ex.transpose(-2, -1)) / math.sqrt(float(d_k))

        if query_pos is None:
            q_p = torch.arange(
                self.total_tokens_seen,
                self.total_tokens_seen + t_q,
                device=self.device,
                dtype=torch.float32,
            )
        elif isinstance(query_pos, int):
            q_p = torch.arange(query_pos, query_pos + t_q, device=self.device, dtype=torch.float32)
        else:
            q_p = query_pos.to(device=self.device, dtype=torch.float32).reshape(t_q)

        mask = pos_ex.view(1, 1, 1, m_exact) > q_p.view(1, 1, t_q, 1)
        scores = scores.masked_fill(mask, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)
        out_exact = torch.matmul(weights, v_ex)

        if self.carrier_tokens == 0:
            out = out_exact.to(device=q.device, dtype=q.dtype)
            return out.squeeze(0) if squeeze_batch else out

        # Immutable past carrier readout
        phi_q = _positive_feature_map(q_f)  # [B, H_q, T_q, D_k]
        kv_st = self.kv_state.repeat_interleave(n_rep, dim=0) if n_rep > 1 else self.kv_state
        kn_st = self.k_norm_state.repeat_interleave(n_rep, dim=0) if n_rep > 1 else self.k_norm_state

        num = torch.einsum("bhtd,hdv->bhtv", phi_q, kv_st)
        den = torch.einsum("bhtd,hd->bht", phi_q, kn_st).clamp(min=1e-6)
        out_carrier = num / den.unsqueeze(-1)

        w_carrier = (den / (den + float(m_exact))).unsqueeze(-1)
        out = ((1.0 - w_carrier) * out_exact + w_carrier * out_carrier).to(device=q.device, dtype=q.dtype)
        return out.squeeze(0) if squeeze_batch else out

    def exact_bytes(self) -> int:
        """Deduplicated physical byte footprint of all carrier tensors (strictly O(1))."""
        return _deduplicated_tensor_bytes(
            (
                self.sink_k,
                self.sink_v,
                self.frontier_k,
                self.frontier_v,
                self.kv_state,
                self.k_norm_state,
            )
        )

    def clone(self) -> "FixedStateCarrier":
        """Return a deep copy of this carrier with cloned tensor buffers."""
        cfg = CrystallizedConfig(
            frontier_tokens=self.config.frontier_tokens,
            ward_atoms=self.config.ward_atoms,
            pin_sink_tokens=self.config.pin_sink_tokens,
            sharpness_threshold=self.config.sharpness_threshold,
            carrier_decay=self.config.carrier_decay,
            use_log_count_bias=self.config.use_log_count_bias,
            use_index_correction=self.config.use_index_correction,
            top1_mass_threshold=self.config.top1_mass_threshold,
            use_pre_rope_ward=self.config.use_pre_rope_ward,
            use_cumulant_delta=self.config.use_cumulant_delta,
        )
        copy = FixedStateCarrier(
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            value_dim=self.value_dim,
            config=cfg,
            dtype=self.dtype,
            device=self.device,
        )
        copy.sink_k.copy_(self.sink_k)
        copy.sink_v.copy_(self.sink_v)
        copy.frontier_k.copy_(self.frontier_k)
        copy.frontier_v.copy_(self.frontier_v)
        copy.kv_state.copy_(self.kv_state)
        copy.k_norm_state.copy_(self.k_norm_state)
        copy.active_sink = int(self.active_sink)
        copy.active_frontier = int(self.active_frontier)
        copy.carrier_tokens = int(self.carrier_tokens)
        copy.total_tokens_seen = int(self.total_tokens_seen)
        return copy

    def to_bytes(self) -> bytes:
        """Serialize carrier to a compact, pickle-free binary payload."""
        if self.dtype not in _DTYPE_TO_CODE:
            raise ValueError(f"Unsupported dtype for serialization: {self.dtype}")
        dtype_code = _DTYPE_TO_CODE[self.dtype]
        header = struct.pack(
            _FSCA_HEADER_FMT,
            _FSCA_MAGIC,
            _FSCA_VERSION,
            dtype_code,
            self.num_heads,
            self.head_dim,
            self.value_dim,
            self.config.pin_sink_tokens,
            self.config.ward_atoms,
            self.config.frontier_tokens,
            self.active_sink,
            self.active_frontier,
            self.carrier_tokens,
            self.total_tokens_seen,
            float(self.config.sharpness_threshold),
            float(self.config.carrier_decay),
            float(self.config.top1_mass_threshold),
            1 if self.config.use_log_count_bias else 0,
            1 if self.config.use_index_correction else 0,
            1 if self.config.use_pre_rope_ward else 0,
        )
        parts = [
            header,
            _tensor_to_raw_bytes(self.sink_k),
            _tensor_to_raw_bytes(self.sink_v),
            _tensor_to_raw_bytes(self.frontier_k),
            _tensor_to_raw_bytes(self.frontier_v),
            _tensor_to_raw_bytes(self.kv_state),
            _tensor_to_raw_bytes(self.k_norm_state),
        ]
        return b"".join(parts)

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        device: Union[str, torch.device] = "cpu",
    ) -> "FixedStateCarrier":
        """Deserialize carrier from bytes produced by `to_bytes()`."""
        if len(data) < 6:
            raise ValueError("Truncated FixedStateCarrier payload")
        magic, version = struct.unpack("<4sB", data[:5])
        if magic != _FSCA_MAGIC:
            raise ValueError(f"Invalid FixedStateCarrier magic: {magic!r}")
        if version == 1:
            header_size = struct.calcsize(_FSCA_HEADER_V1_FMT)
            if len(data) < header_size:
                raise ValueError("Truncated FixedStateCarrier payload")
            (
                _,
                _,
                dtype_code,
                num_heads,
                head_dim,
                value_dim,
                s_cap,
                r_cap,
                f_cap,
                active_sink,
                active_frontier,
                carrier_tokens,
                total_tokens_seen,
                sharpness_threshold,
                carrier_decay,
                top1_mass_threshold,
                use_log_count_bias,
                use_index_correction,
            ) = struct.unpack(_FSCA_HEADER_V1_FMT, data[:header_size])
            use_pre_rope_ward = True
        elif version == _FSCA_VERSION:
            header_size = struct.calcsize(_FSCA_HEADER_FMT)
            if len(data) < header_size:
                raise ValueError("Truncated FixedStateCarrier payload")
            (
                _,
                _,
                dtype_code,
                num_heads,
                head_dim,
                value_dim,
                s_cap,
                r_cap,
                f_cap,
                active_sink,
                active_frontier,
                carrier_tokens,
                total_tokens_seen,
                sharpness_threshold,
                carrier_decay,
                top1_mass_threshold,
                use_log_count_bias,
                use_index_correction,
                use_pre_rope_ward,
            ) = struct.unpack(_FSCA_HEADER_FMT, data[:header_size])
        else:
            raise ValueError(f"Unsupported FixedStateCarrier version: {version}")

        if dtype_code not in _CODE_TO_DTYPE:
            raise ValueError(f"Unknown dtype code: {dtype_code}")

        dtype = _CODE_TO_DTYPE[dtype_code]
        cfg = CrystallizedConfig(
            frontier_tokens=f_cap,
            ward_atoms=r_cap,
            pin_sink_tokens=s_cap,
            sharpness_threshold=sharpness_threshold,
            carrier_decay=carrier_decay,
            use_log_count_bias=bool(use_log_count_bias),
            use_index_correction=bool(use_index_correction),
            top1_mass_threshold=top1_mass_threshold,
            use_pre_rope_ward=bool(use_pre_rope_ward),
        )
        carrier = cls(
            num_heads=num_heads,
            head_dim=head_dim,
            value_dim=value_dim,
            config=cfg,
            dtype=dtype,
            device=device,
        )
        dev = torch.device(device)
        view = memoryview(data)
        off = header_size

        t, off = _raw_bytes_to_tensor(view, off, (num_heads, s_cap, head_dim), dtype)
        carrier.sink_k.copy_(t.to(device=dev))
        t, off = _raw_bytes_to_tensor(view, off, (num_heads, s_cap, value_dim), dtype)
        carrier.sink_v.copy_(t.to(device=dev))

        t, off = _raw_bytes_to_tensor(view, off, (num_heads, f_cap, head_dim), dtype)
        carrier.frontier_k.copy_(t.to(device=dev))
        t, off = _raw_bytes_to_tensor(view, off, (num_heads, f_cap, value_dim), dtype)
        carrier.frontier_v.copy_(t.to(device=dev))

        t, off = _raw_bytes_to_tensor(view, off, (num_heads, head_dim, value_dim), torch.float32)
        carrier.kv_state.copy_(t.to(device=dev))
        t, off = _raw_bytes_to_tensor(view, off, (num_heads, head_dim), torch.float32)
        carrier.k_norm_state.copy_(t.to(device=dev))

        carrier.active_sink = int(active_sink)
        carrier.active_frontier = int(active_frontier)
        carrier.carrier_tokens = int(carrier_tokens)
        carrier.total_tokens_seen = int(total_tokens_seen)
        return carrier


# ---------------------------------------------------------------------------
# 4. Pinned-Sink Ward Archive (Sharp Recall Heads, Strictly O(1))
# ---------------------------------------------------------------------------


_PSWA_MAGIC = b"PSWA"
_PSWA_VERSION = 3
_PSWA_HEADER_V1_FMT = "<4sBBIIIIIIIIIddBB"
_PSWA_HEADER_V2_FMT = "<4sBBIIIIIIIIIddddBBBBB"
_PSWA_HEADER_FMT = "<4sBBIIIIIIIIIddddBBBBBB"


class PinnedSinkWardArchive:
    """Strictly O(1) pinned-sink + recent frontier + Ward-merged KV archive.

    Per KV-head fixed-capacity tensors (allocated once, mutated in-place):
      - `sink_k, sink_v`: `[H, S, D]` (pinned first `S` tokens, immutable once filled)
      - `atom_k, atom_v`: `[H, R, D]`, `atom_k2`: `[H, R, D]` (fp32 mean squared keys),
        `atom_counts`: `[H, R]` (fp32), `atom_pos`: `[H, R]` (fp32)
      - `frontier_k, frontier_v`: `[H, F, D]`, `frontier_pos`: `[H, F]` (fp32)

    When `frontier` overflows, oldest tokens move into the Ward archive. When
    archive entries exceed `R`, pairs minimizing Ward's minimum-variance criterion
      Delta_E(i, j) = (c_i * c_j / (c_i + c_j)) * (||k_i - k_j||^2 + ||v_i - v_j||^2)
    are merged (vectorized across heads), updating `c_new`, `k_new`, `v_new`,
    count-weighted mean squared key `k2_new`, and count-weighted mean position `pos_new`.
    """

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        config: Optional[CrystallizedConfig] = None,
        dtype: torch.dtype = torch.float32,
        device: Union[str, torch.device] = "cpu",
        rope_theta: Optional[float] = None,
    ) -> None:
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.config = config or CrystallizedConfig()
        self.dtype = dtype
        self.device = torch.device(device)
        self.rope_theta: Optional[float] = float(rope_theta) if rope_theta is not None else None

        s_cap = self.config.pin_sink_tokens
        r_cap = self.config.ward_atoms
        f_cap = self.config.frontier_tokens

        self.sink_k = torch.zeros((self.num_heads, s_cap, self.head_dim), dtype=dtype, device=self.device)
        self.sink_v = torch.zeros((self.num_heads, s_cap, self.head_dim), dtype=dtype, device=self.device)

        self.atom_k = torch.zeros((self.num_heads, r_cap, self.head_dim), dtype=dtype, device=self.device)
        self.atom_v = torch.zeros((self.num_heads, r_cap, self.head_dim), dtype=dtype, device=self.device)
        self.atom_k2 = torch.zeros((self.num_heads, r_cap, self.head_dim), dtype=torch.float32, device=self.device)
        self.atom_counts = torch.zeros((self.num_heads, r_cap), dtype=torch.float32, device=self.device)
        self.atom_pos = torch.zeros((self.num_heads, r_cap), dtype=torch.float32, device=self.device)

        self.frontier_k = torch.zeros((self.num_heads, f_cap, self.head_dim), dtype=dtype, device=self.device)
        self.frontier_v = torch.zeros((self.num_heads, f_cap, self.head_dim), dtype=dtype, device=self.device)
        self.frontier_pos = torch.zeros((self.num_heads, f_cap), dtype=torch.float32, device=self.device)

        self.total_tokens_seen: int = 0
        self.active_atoms: int = 0
        self.active_frontier: int = 0
        self.active_sink: int = 0

    @torch.no_grad()
    def _ward_compress_pool(
        self,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        k2_pool: torch.Tensor,
        c_pool: torch.Tensor,
        p_pool: torch.Tensor,
        target_r: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized Ward minimum-variance merging reducing `M` atoms down to `target_r`."""
        h_dim, m_len, d_dim = k_pool.shape
        if m_len <= target_r:
            return k_pool, v_pool, k2_pool, c_pool, p_pool

        kf = k_pool.float().clone()
        vf = v_pool.float().clone()
        k2f = k2_pool.float().clone()
        cf = c_pool.float().clone()
        pf = p_pool.float().clone()

        # Pairwise squared Euclidean distance ||k_i - k_j||^2 + ||v_i - v_j||^2: [H, M, M]
        k_norm2 = kf.pow(2).sum(dim=-1, keepdim=True)  # [H, M, 1]
        v_norm2 = vf.pow(2).sum(dim=-1, keepdim=True)
        kv_norm_sq = (k_norm2 + v_norm2).squeeze(-1)   # [H, M]
        dist_sq = (
            (k_norm2 + k_norm2.transpose(-2, -1) - 2.0 * torch.matmul(kf, kf.transpose(-2, -1))).clamp(min=0.0)
            + (v_norm2 + v_norm2.transpose(-2, -1) - 2.0 * torch.matmul(vf, vf.transpose(-2, -1))).clamp(min=0.0)
        )

        # Ward cost matrix: [H, M, M]
        ci = cf.unsqueeze(2)  # [H, M, 1]
        cj = cf.unsqueeze(1)  # [H, 1, M]
        cost = (ci * cj / (ci + cj).clamp(min=1e-12)) * dist_sq

        # Mask lower triangle + diagonal to +inf so every pair (i < j) is unique
        tri_mask = torch.tril(torch.ones((m_len, m_len), device=kf.device, dtype=torch.bool), diagonal=0)
        cost.masked_fill_(tri_mask.unsqueeze(0), float("inf"))

        alive = torch.ones((h_dim, m_len), device=kf.device, dtype=torch.bool)
        head_idx = torch.arange(h_dim, device=kf.device)
        m_arange = torch.arange(m_len, device=kf.device).unsqueeze(0)  # [1, M]
        inf_row = torch.full((h_dim, m_len), float("inf"), device=kf.device, dtype=torch.float32)
        cost_flat = cost.view(h_dim, m_len * m_len)
        n_merges = m_len - target_r

        for _ in range(n_merges):
            flat_idx = cost_flat.argmin(dim=-1)                        # [H]
            idx_i = torch.div(flat_idx, m_len, rounding_mode="floor")  # [H]
            idx_j = flat_idx % m_len                                   # [H]

            c_i = cf[head_idx, idx_i]  # [H]
            c_j = cf[head_idx, idx_j]  # [H]
            c_new = c_i + c_j          # [H]
            inv_c = 1.0 / c_new.clamp(min=1e-12)

            w_i = (c_i * inv_c).unsqueeze(-1)  # [H, 1]
            w_j = (c_j * inv_c).unsqueeze(-1)

            k_new = w_i * kf[head_idx, idx_i] + w_j * kf[head_idx, idx_j]      # [H, D]
            v_new = w_i * vf[head_idx, idx_i] + w_j * vf[head_idx, idx_j]      # [H, D]
            k2_new = w_i * k2f[head_idx, idx_i] + w_j * k2f[head_idx, idx_j]   # [H, D]
            p_new = (c_i * pf[head_idx, idx_i] + c_j * pf[head_idx, idx_j]) * inv_c

            # Write merged atom into slot idx_i, retire slot idx_j
            kf[head_idx, idx_i] = k_new
            vf[head_idx, idx_i] = v_new
            k2f[head_idx, idx_i] = k2_new
            cf[head_idx, idx_i] = c_new
            pf[head_idx, idx_i] = p_new
            new_norm = k_new.pow(2).sum(dim=-1) + v_new.pow(2).sum(dim=-1)  # [H]
            kv_norm_sq[head_idx, idx_i] = new_norm
            alive[head_idx, idx_j] = False

            # Invalidate retired slot idx_j in cost matrix
            cost[head_idx, idx_j, :] = float("inf")
            cost[head_idx, :, idx_j] = float("inf")

            # Recompute exact Ward costs between updated slot idx_i and all alive slots
            # using cached per-slot squared norms (no [H, M, D] difference allocations)
            dist_sq_row = (
                kv_norm_sq
                + new_norm.unsqueeze(1)
                - 2.0 * (torch.einsum("hmd,hd->hm", kf, k_new) + torch.einsum("hmd,hd->hm", vf, v_new))
            ).clamp(min=0.0)
            c_new_col = c_new.unsqueeze(1)
            new_row = (c_new_col * cf / (c_new_col + cf).clamp(min=1e-12)) * dist_sq_row
            new_row.masked_fill_(~alive, float("inf"))
            new_row[head_idx, idx_i] = float("inf")

            # Maintain strict upper-triangular storage: (a < b) stored at cost[h, a, b]
            idx_i_col = idx_i.unsqueeze(1)
            cost[head_idx, idx_i, :] = torch.where(m_arange > idx_i_col, new_row, inf_row)
            cost[head_idx, :, idx_i] = torch.where(m_arange < idx_i_col, new_row, inf_row)

        # Compact the exactly `target_r` surviving atoms per head
        # Sorting alive descending or using nonzero preserves deterministic order
        out_k = kf[alive].view(h_dim, target_r, d_dim)
        out_v = vf[alive].view(h_dim, target_r, d_dim)
        out_k2 = k2f[alive].view(h_dim, target_r, d_dim)
        out_c = cf[alive].view(h_dim, target_r)
        out_p = pf[alive].view(h_dim, target_r)
        return out_k, out_v, out_k2, out_c, out_p

    @torch.no_grad()
    def _push_to_ward(self, k_ov: torch.Tensor, v_ov: torch.Tensor, pos_ov: torch.Tensor) -> None:
        """Push overflow tokens `[H, E, D]` into the Ward archive in O(R^2) sub-batches."""
        r_cap = self.config.ward_atoms
        if r_cap == 0 or k_ov.shape[1] == 0:
            return

        ov_len = int(k_ov.shape[1])
        # Process in bounded sub-batches of size <= max(R, 32) so peak temp memory is O(R^2)
        step = max(r_cap, 32)
        for start in range(0, ov_len, step):
            end = min(start + step, ov_len)
            kb = k_ov[:, start:end]
            vb = v_ov[:, start:end]
            k2b = kb.float().pow(2)
            pb = pos_ov[:, start:end]
            cb = torch.ones((self.num_heads, end - start), dtype=torch.float32, device=self.device)

            if self.active_atoms > 0:
                k_pool = torch.cat([self.atom_k[:, : self.active_atoms], kb], dim=1)
                v_pool = torch.cat([self.atom_v[:, : self.active_atoms], vb], dim=1)
                k2_pool = torch.cat([self.atom_k2[:, : self.active_atoms], k2b], dim=1)
                c_pool = torch.cat([self.atom_counts[:, : self.active_atoms], cb], dim=1)
                p_pool = torch.cat([self.atom_pos[:, : self.active_atoms], pb], dim=1)
            else:
                k_pool, v_pool, k2_pool, c_pool, p_pool = kb, vb, k2b, cb, pb

            m_len = int(k_pool.shape[1])
            if m_len <= r_cap:
                self.atom_k[:, :m_len].copy_(k_pool.to(dtype=self.dtype))
                self.atom_v[:, :m_len].copy_(v_pool.to(dtype=self.dtype))
                self.atom_k2[:, :m_len].copy_(k2_pool)
                self.atom_counts[:, :m_len].copy_(c_pool)
                self.atom_pos[:, :m_len].copy_(p_pool)
                self.active_atoms = m_len
            else:
                out_k, out_v, out_k2, out_c, out_p = self._ward_compress_pool(
                    k_pool, v_pool, k2_pool, c_pool, p_pool, r_cap
                )
                self.atom_k.copy_(out_k.to(dtype=self.dtype))
                self.atom_v.copy_(out_v.to(dtype=self.dtype))
                self.atom_k2.copy_(out_k2)
                self.atom_counts.copy_(out_c)
                self.atom_pos.copy_(out_p)
                self.active_atoms = r_cap

    @torch.no_grad()
    def update(self, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        """Stream new KV tokens `[H, T, D]` or `[1, H, T, D]` into the archive (zero gradients)."""
        k_in, v_in = _normalize_kv_input(k_new, v_new, self.num_heads, self.head_dim, self.head_dim)
        t_len = int(k_in.shape[1])
        if t_len == 0:
            return

        k_in = k_in.detach().to(device=self.device, dtype=self.dtype)
        v_in = v_in.detach().to(device=self.device, dtype=self.dtype)
        pos_in = torch.arange(
            self.total_tokens_seen,
            self.total_tokens_seen + t_len,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0).expand(self.num_heads, t_len)

        s_cap = self.config.pin_sink_tokens
        f_cap = self.config.frontier_tokens

        offset = 0
        # 1. Fill pinned sink (immutable once filled)
        if self.active_sink < s_cap:
            take = min(s_cap - self.active_sink, t_len)
            self.sink_k[:, self.active_sink : self.active_sink + take].copy_(k_in[:, :take])
            self.sink_v[:, self.active_sink : self.active_sink + take].copy_(v_in[:, :take])
            self.active_sink += take
            offset += take

        # 2. Push remaining tokens into frontier; overflow goes to Ward archive
        if offset < t_len:
            k_rem = k_in[:, offset:]
            v_rem = v_in[:, offset:]
            pos_rem = pos_in[:, offset:]

            if f_cap == 0:
                self._push_to_ward(k_rem, v_rem, pos_rem)
            else:
                if self.active_frontier > 0:
                    k_comb = torch.cat([self.frontier_k[:, : self.active_frontier], k_rem], dim=1)
                    v_comb = torch.cat([self.frontier_v[:, : self.active_frontier], v_rem], dim=1)
                    p_comb = torch.cat([self.frontier_pos[:, : self.active_frontier], pos_rem], dim=1)
                else:
                    k_comb, v_comb, p_comb = k_rem, v_rem, pos_rem

                total_f = int(k_comb.shape[1])
                if total_f <= f_cap:
                    self.frontier_k[:, :total_f].copy_(k_comb)
                    self.frontier_v[:, :total_f].copy_(v_comb)
                    self.frontier_pos[:, :total_f].copy_(p_comb)
                    self.active_frontier = total_f
                else:
                    ov = total_f - f_cap
                    self._push_to_ward(k_comb[:, :ov], v_comb[:, :ov], p_comb[:, :ov])
                    self.frontier_k.copy_(k_comb[:, ov:])
                    self.frontier_v.copy_(v_comb[:, ov:])
                    self.frontier_pos.copy_(p_comb[:, ov:])
                    self.active_frontier = f_cap

        self.total_tokens_seen += t_len

    def attend(
        self,
        q: torch.Tensor,
        query_pos: Optional[Union[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Attend queries `[H_q, T_q, D]` or `[B, H_q, T_q, D]` over `[sink | atoms | frontier]`.

        Applies exact `log(count)` logit bias to Ward-merged atoms when
        `config.use_log_count_bias=True`, and exact causal position masking using
        tracked atom mean positions when `query_pos` is supplied and
        `config.use_index_correction=True`.
        """
        squeeze_batch = False
        if q.ndim == 3:
            q_4d = q.unsqueeze(0)
            squeeze_batch = True
        elif q.ndim == 4:
            q_4d = q
        else:
            raise ValueError(f"Expected 3D or 4D query tensor, got shape {tuple(q.shape)}")

        bsz, q_heads, t_q, d_k = q_4d.shape
        if d_k != self.head_dim:
            raise ValueError(f"Query head_dim {d_k} != archive head_dim {self.head_dim}")
        if q_heads % self.num_heads != 0:
            raise ValueError(f"Query heads ({q_heads}) must be a multiple of archive KV heads ({self.num_heads})")
        n_rep = q_heads // self.num_heads

        m_total = self.active_sink + self.active_atoms + self.active_frontier
        if m_total == 0:
            out = torch.zeros((bsz, q_heads, t_q, self.head_dim), dtype=q.dtype, device=q.device)
            return out.squeeze(0) if squeeze_batch else out

        k_parts: List[torch.Tensor] = []
        v_parts: List[torch.Tensor] = []
        bias_parts: List[torch.Tensor] = []
        pos_parts: List[torch.Tensor] = []

        if self.active_sink > 0:
            k_parts.append(self.sink_k[:, : self.active_sink])
            v_parts.append(self.sink_v[:, : self.active_sink])
            bias_parts.append(torch.zeros((self.num_heads, self.active_sink), dtype=torch.float32, device=self.device))
            pos_parts.append(
                torch.arange(0, self.active_sink, dtype=torch.float32, device=self.device)
                .unsqueeze(0)
                .expand(self.num_heads, self.active_sink)
            )

        if self.active_atoms > 0:
            k_parts.append(self.atom_k[:, : self.active_atoms])
            v_parts.append(self.atom_v[:, : self.active_atoms])
            if self.config.use_log_count_bias:
                bias_parts.append(torch.log(self.atom_counts[:, : self.active_atoms].clamp(min=1.0)))
            else:
                bias_parts.append(
                    torch.zeros((self.num_heads, self.active_atoms), dtype=torch.float32, device=self.device)
                )
            pos_parts.append(self.atom_pos[:, : self.active_atoms])

        if self.active_frontier > 0:
            k_parts.append(self.frontier_k[:, : self.active_frontier])
            v_parts.append(self.frontier_v[:, : self.active_frontier])
            bias_parts.append(
                torch.zeros((self.num_heads, self.active_frontier), dtype=torch.float32, device=self.device)
            )
            pos_parts.append(self.frontier_pos[:, : self.active_frontier])

        k_all = torch.cat(k_parts, dim=1).float()      # [H, M, D]
        v_all = torch.cat(v_parts, dim=1).float()      # [H, M, D]
        log_bias = torch.cat(bias_parts, dim=1)        # [H, M]
        pos_all = torch.cat(pos_parts, dim=1)          # [H, M]

        if self.config.use_pre_rope_ward and self.rope_theta is not None:
            k_all = _apply_rope_at_positions(k_all, pos_all, self.rope_theta)

        if n_rep > 1:
            k_all = k_all.repeat_interleave(n_rep, dim=0)
            v_all = v_all.repeat_interleave(n_rep, dim=0)
            log_bias = log_bias.repeat_interleave(n_rep, dim=0)
            pos_all = pos_all.repeat_interleave(n_rep, dim=0)

        q_f = q_4d.to(device=self.device, dtype=torch.float32)
        logits = torch.matmul(q_f, k_all.unsqueeze(0).transpose(-2, -1)) / math.sqrt(float(d_k))
        logits = logits + log_bias.view(1, q_heads, 1, m_total)

        if self.config.use_cumulant_delta and self.active_atoms > 0:
            var_k = (
                self.atom_k2[:, : self.active_atoms]
                - self.atom_k[:, : self.active_atoms].float().pow(2)
            ).clamp(min=0.0)
            delta_b = _compute_cumulant_delta(
                q_f,
                var_k,
                self.atom_pos[:, : self.active_atoms],
                self.rope_theta,
                self.config.use_pre_rope_ward,
                n_rep,
            )
            atom_start = self.active_sink
            atom_end = atom_start + self.active_atoms
            logits[:, :, :, atom_start:atom_end] = logits[:, :, :, atom_start:atom_end] + delta_b

        if query_pos is not None and self.config.use_index_correction:
            if isinstance(query_pos, int):
                q_p = torch.arange(query_pos, query_pos + t_q, device=self.device, dtype=torch.float32)
            else:
                q_p = query_pos.to(device=self.device, dtype=torch.float32).reshape(t_q)
            causal_mask = pos_all.view(1, q_heads, 1, m_total) > q_p.view(1, 1, t_q, 1)
            logits = logits.masked_fill(causal_mask, float("-inf"))

        attn_weights = F.softmax(logits, dim=-1)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
        out = torch.matmul(attn_weights, v_all.unsqueeze(0)).to(device=q.device, dtype=q.dtype)
        return out.squeeze(0) if squeeze_batch else out

    def attend_with_query_kv(
        self,
        q: torch.Tensor,
        k_q: torch.Tensor,
        v_q: torch.Tensor,
        query_pos: Optional[Union[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Attend causally over `[sink | active_atoms | active_frontier | k_q]` WITHOUT mutating archive state."""
        squeeze_batch = False
        if q.ndim == 3:
            q_4d = q.unsqueeze(0)
            squeeze_batch = True
        elif q.ndim == 4:
            q_4d = q
        else:
            raise ValueError(f"Expected 3D or 4D query tensor, got shape {tuple(q.shape)}")

        k_4d = k_q.unsqueeze(0) if k_q.ndim == 3 else k_q
        v_4d = v_q.unsqueeze(0) if v_q.ndim == 3 else v_q
        if k_4d.ndim != 4 or v_4d.ndim != 4:
            raise ValueError(
                f"Expected 3D or 4D query KV tensors, got k_q={tuple(k_q.shape)}, v_q={tuple(v_q.shape)}"
            )

        bsz, q_heads, t_q, d_k = q_4d.shape
        if d_k != self.head_dim:
            raise ValueError(f"Query head_dim {d_k} != archive head_dim {self.head_dim}")
        if q_heads % self.num_heads != 0:
            raise ValueError(f"Query heads ({q_heads}) must be a multiple of archive KV heads ({self.num_heads})")
        if k_4d.shape != (bsz, self.num_heads, t_q, self.head_dim):
            raise ValueError(
                f"Expected k_q shape {(bsz, self.num_heads, t_q, self.head_dim)}, got {tuple(k_4d.shape)}"
            )
        if v_4d.shape != (bsz, self.num_heads, t_q, self.head_dim):
            raise ValueError(
                f"Expected v_q shape {(bsz, self.num_heads, t_q, self.head_dim)}, got {tuple(v_4d.shape)}"
            )

        if t_q == 0:
            out = torch.zeros((bsz, q_heads, 0, self.head_dim), dtype=q.dtype, device=q.device)
            return out.squeeze(0) if squeeze_batch else out

        n_rep = q_heads // self.num_heads
        m_total = self.active_sink + self.active_atoms + self.active_frontier + t_q

        k_parts: List[torch.Tensor] = []
        v_parts: List[torch.Tensor] = []
        bias_parts: List[torch.Tensor] = []
        pos_parts: List[torch.Tensor] = []

        if self.active_sink > 0:
            k_parts.append(self.sink_k[:, : self.active_sink].float().unsqueeze(0).expand(bsz, -1, -1, -1))
            v_parts.append(self.sink_v[:, : self.active_sink].float().unsqueeze(0).expand(bsz, -1, -1, -1))
            bias_parts.append(torch.zeros((self.num_heads, self.active_sink), dtype=torch.float32, device=self.device))
            pos_parts.append(
                torch.arange(0, self.active_sink, dtype=torch.float32, device=self.device)
                .unsqueeze(0)
                .expand(self.num_heads, self.active_sink)
            )

        if self.active_atoms > 0:
            k_parts.append(self.atom_k[:, : self.active_atoms].float().unsqueeze(0).expand(bsz, -1, -1, -1))
            v_parts.append(self.atom_v[:, : self.active_atoms].float().unsqueeze(0).expand(bsz, -1, -1, -1))
            if self.config.use_log_count_bias:
                bias_parts.append(torch.log(self.atom_counts[:, : self.active_atoms].clamp(min=1.0)))
            else:
                bias_parts.append(
                    torch.zeros((self.num_heads, self.active_atoms), dtype=torch.float32, device=self.device)
                )
            pos_parts.append(self.atom_pos[:, : self.active_atoms])

        if self.active_frontier > 0:
            k_parts.append(self.frontier_k[:, : self.active_frontier].float().unsqueeze(0).expand(bsz, -1, -1, -1))
            v_parts.append(self.frontier_v[:, : self.active_frontier].float().unsqueeze(0).expand(bsz, -1, -1, -1))
            bias_parts.append(
                torch.zeros((self.num_heads, self.active_frontier), dtype=torch.float32, device=self.device)
            )
            pos_parts.append(self.frontier_pos[:, : self.active_frontier])

        k_parts.append(k_4d.to(device=self.device, dtype=torch.float32))
        v_parts.append(v_4d.to(device=self.device, dtype=torch.float32))
        bias_parts.append(torch.zeros((self.num_heads, t_q), dtype=torch.float32, device=self.device))
        pos_parts.append(
            torch.arange(
                self.total_tokens_seen,
                self.total_tokens_seen + t_q,
                dtype=torch.float32,
                device=self.device,
            )
            .unsqueeze(0)
            .expand(self.num_heads, t_q)
        )

        k_all = torch.cat(k_parts, dim=2)        # [B, H, M_total, D]
        v_all = torch.cat(v_parts, dim=2)        # [B, H, M_total, D]
        log_bias = torch.cat(bias_parts, dim=1)  # [H, M_total]
        pos_all = torch.cat(pos_parts, dim=1)    # [H, M_total]

        if self.config.use_pre_rope_ward and self.rope_theta is not None:
            k_all = _apply_rope_at_positions(k_all, pos_all, self.rope_theta)

        if n_rep > 1:
            k_all = k_all.repeat_interleave(n_rep, dim=1)
            v_all = v_all.repeat_interleave(n_rep, dim=1)
            log_bias = log_bias.repeat_interleave(n_rep, dim=0)
            pos_all = pos_all.repeat_interleave(n_rep, dim=0)

        q_f = q_4d.to(device=self.device, dtype=torch.float32)
        logits = torch.matmul(q_f, k_all.transpose(-2, -1)) / math.sqrt(float(d_k))
        logits = logits + log_bias.view(1, q_heads, 1, m_total)

        if self.config.use_cumulant_delta and self.active_atoms > 0:
            var_k = (
                self.atom_k2[:, : self.active_atoms]
                - self.atom_k[:, : self.active_atoms].float().pow(2)
            ).clamp(min=0.0)
            delta_b = _compute_cumulant_delta(
                q_f,
                var_k,
                self.atom_pos[:, : self.active_atoms],
                self.rope_theta,
                self.config.use_pre_rope_ward,
                n_rep,
            )
            atom_start = self.active_sink
            atom_end = atom_start + self.active_atoms
            logits[:, :, :, atom_start:atom_end] = logits[:, :, :, atom_start:atom_end] + delta_b

        if query_pos is None:
            q_p = torch.arange(
                self.total_tokens_seen,
                self.total_tokens_seen + t_q,
                device=self.device,
                dtype=torch.float32,
            )
        elif isinstance(query_pos, int):
            q_p = torch.arange(query_pos, query_pos + t_q, device=self.device, dtype=torch.float32)
        else:
            q_p = query_pos.to(device=self.device, dtype=torch.float32).reshape(t_q)

        causal_mask = pos_all.view(1, q_heads, 1, m_total) > q_p.view(1, 1, t_q, 1)
        logits = logits.masked_fill(causal_mask, float("-inf"))

        attn_weights = F.softmax(logits, dim=-1)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
        out = torch.matmul(attn_weights, v_all).to(device=q.device, dtype=q.dtype)
        return out.squeeze(0) if squeeze_batch else out

    def exact_bytes(self) -> int:
        """Deduplicated physical byte footprint of all archive tensors (strictly O(1))."""
        return _deduplicated_tensor_bytes(
            (
                self.sink_k,
                self.sink_v,
                self.atom_k,
                self.atom_v,
                self.atom_k2,
                self.atom_counts,
                self.atom_pos,
                self.frontier_k,
                self.frontier_v,
                self.frontier_pos,
            )
        )

    def clone(self) -> "PinnedSinkWardArchive":
        """Return a deep copy of this archive with cloned tensor buffers."""
        cfg = CrystallizedConfig(
            frontier_tokens=self.config.frontier_tokens,
            ward_atoms=self.config.ward_atoms,
            pin_sink_tokens=self.config.pin_sink_tokens,
            sharpness_threshold=self.config.sharpness_threshold,
            carrier_decay=self.config.carrier_decay,
            use_log_count_bias=self.config.use_log_count_bias,
            use_index_correction=self.config.use_index_correction,
            top1_mass_threshold=self.config.top1_mass_threshold,
            use_pre_rope_ward=self.config.use_pre_rope_ward,
            use_cumulant_delta=self.config.use_cumulant_delta,
        )
        copy = PinnedSinkWardArchive(
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            config=cfg,
            dtype=self.dtype,
            device=self.device,
            rope_theta=self.rope_theta,
        )
        copy.sink_k.copy_(self.sink_k)
        copy.sink_v.copy_(self.sink_v)
        copy.atom_k.copy_(self.atom_k)
        copy.atom_v.copy_(self.atom_v)
        copy.atom_k2.copy_(self.atom_k2)
        copy.atom_counts.copy_(self.atom_counts)
        copy.atom_pos.copy_(self.atom_pos)
        copy.frontier_k.copy_(self.frontier_k)
        copy.frontier_v.copy_(self.frontier_v)
        copy.frontier_pos.copy_(self.frontier_pos)
        copy.total_tokens_seen = int(self.total_tokens_seen)
        copy.active_sink = int(self.active_sink)
        copy.active_atoms = int(self.active_atoms)
        copy.active_frontier = int(self.active_frontier)
        return copy

    def to_bytes(self, quantize_atoms_bits: Optional[int] = None) -> bytes:
        """Serialize archive to a compact, pickle-free binary payload.

        When `quantize_atoms_bits` is `4` or `8`, cold Ward `atom_k` and `atom_v`
        are quantized symmetrically per-row (INT4/INT8) while pinned `sink_k/v`
        and recent `frontier_k/v` remain exact.
        """
        if self.dtype not in _DTYPE_TO_CODE:
            raise ValueError(f"Unsupported dtype for serialization: {self.dtype}")
        if quantize_atoms_bits is not None and quantize_atoms_bits not in (4, 8):
            raise ValueError(f"quantize_atoms_bits must be None, 4, or 8, got {quantize_atoms_bits}")
        quant_bits = 0 if quantize_atoms_bits is None else int(quantize_atoms_bits)
        dtype_code = _DTYPE_TO_CODE[self.dtype]
        has_rope_theta = 1 if self.rope_theta is not None else 0
        rope_theta_val = float(self.rope_theta) if self.rope_theta is not None else 0.0
        header = struct.pack(
            _PSWA_HEADER_FMT,
            _PSWA_MAGIC,
            _PSWA_VERSION,
            dtype_code,
            self.num_heads,
            self.head_dim,
            self.config.pin_sink_tokens,
            self.config.ward_atoms,
            self.config.frontier_tokens,
            self.total_tokens_seen,
            self.active_sink,
            self.active_atoms,
            self.active_frontier,
            float(self.config.sharpness_threshold),
            float(self.config.carrier_decay),
            float(self.config.top1_mass_threshold),
            rope_theta_val,
            1 if self.config.use_log_count_bias else 0,
            1 if self.config.use_index_correction else 0,
            1 if self.config.use_pre_rope_ward else 0,
            has_rope_theta,
            quant_bits,
            1 if self.config.use_cumulant_delta else 0,
        )
        parts: List[bytes] = [
            header,
            _tensor_to_raw_bytes(self.sink_k),
            _tensor_to_raw_bytes(self.sink_v),
        ]
        if quant_bits in (4, 8) and self.atom_k.numel() > 0:
            qk = quantize_tensor_kv(self.atom_k, bits=quant_bits)
            qv = quantize_tensor_kv(self.atom_v, bits=quant_bits)
            qk_packed = _tensor_to_raw_bytes(qk.packed)
            qv_packed = _tensor_to_raw_bytes(qv.packed)
            parts.extend(
                [
                    struct.pack("<I", len(qk_packed)),
                    qk_packed,
                    _tensor_to_raw_bytes(qk.scales),
                    struct.pack("<I", len(qv_packed)),
                    qv_packed,
                    _tensor_to_raw_bytes(qv.scales),
                ]
            )
        else:
            parts.append(_tensor_to_raw_bytes(self.atom_k))
            parts.append(_tensor_to_raw_bytes(self.atom_v))

        parts.extend(
            [
                _tensor_to_raw_bytes(self.atom_counts),
                _tensor_to_raw_bytes(self.atom_pos),
                _tensor_to_raw_bytes(self.frontier_k),
                _tensor_to_raw_bytes(self.frontier_v),
                _tensor_to_raw_bytes(self.frontier_pos),
                _tensor_to_raw_bytes(self.atom_k2),
            ]
        )
        return b"".join(parts)

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        device: Union[str, torch.device] = "cpu",
    ) -> "PinnedSinkWardArchive":
        """Deserialize archive from bytes produced by `to_bytes()` (v1, v2, and v3)."""
        if len(data) < 6:
            raise ValueError("Truncated PinnedSinkWardArchive payload")
        magic, version = struct.unpack("<4sB", data[:5])
        if magic != _PSWA_MAGIC:
            raise ValueError(f"Invalid PinnedSinkWardArchive magic: {magic!r}")
        if version == 1:
            header_size = struct.calcsize(_PSWA_HEADER_V1_FMT)
            if len(data) < header_size:
                raise ValueError("Truncated PinnedSinkWardArchive payload")
            (
                _,
                _,
                dtype_code,
                num_heads,
                head_dim,
                s_cap,
                r_cap,
                f_cap,
                total_tokens_seen,
                active_sink,
                active_atoms,
                active_frontier,
                sharpness_threshold,
                carrier_decay,
                use_log_count_bias,
                use_index_correction,
            ) = struct.unpack(_PSWA_HEADER_V1_FMT, data[:header_size])
            top1_mass_threshold = 0.60
            rope_theta: Optional[float] = None
            use_pre_rope_ward = True
            quant_bits = 0
            use_cumulant_delta = True
        elif version == 2:
            header_size = struct.calcsize(_PSWA_HEADER_V2_FMT)
            if len(data) < header_size:
                raise ValueError("Truncated PinnedSinkWardArchive payload")
            (
                _,
                _,
                dtype_code,
                num_heads,
                head_dim,
                s_cap,
                r_cap,
                f_cap,
                total_tokens_seen,
                active_sink,
                active_atoms,
                active_frontier,
                sharpness_threshold,
                carrier_decay,
                top1_mass_threshold,
                rope_theta_val,
                use_log_count_bias,
                use_index_correction,
                use_pre_rope_ward,
                has_rope_theta,
                quant_bits,
            ) = struct.unpack(_PSWA_HEADER_V2_FMT, data[:header_size])
            rope_theta = float(rope_theta_val) if has_rope_theta else None
            if quant_bits not in (0, 4, 8):
                raise ValueError(f"Unsupported PinnedSinkWardArchive quant_bits: {quant_bits}")
            use_cumulant_delta = True
        elif version == _PSWA_VERSION:
            header_size = struct.calcsize(_PSWA_HEADER_FMT)
            if len(data) < header_size:
                raise ValueError("Truncated PinnedSinkWardArchive payload")
            (
                _,
                _,
                dtype_code,
                num_heads,
                head_dim,
                s_cap,
                r_cap,
                f_cap,
                total_tokens_seen,
                active_sink,
                active_atoms,
                active_frontier,
                sharpness_threshold,
                carrier_decay,
                top1_mass_threshold,
                rope_theta_val,
                use_log_count_bias,
                use_index_correction,
                use_pre_rope_ward,
                has_rope_theta,
                quant_bits,
                use_cumulant_delta,
            ) = struct.unpack(_PSWA_HEADER_FMT, data[:header_size])
            rope_theta = float(rope_theta_val) if has_rope_theta else None
            if quant_bits not in (0, 4, 8):
                raise ValueError(f"Unsupported PinnedSinkWardArchive quant_bits: {quant_bits}")
        else:
            raise ValueError(f"Unsupported PinnedSinkWardArchive version: {version}")

        if dtype_code not in _CODE_TO_DTYPE:
            raise ValueError(f"Unknown dtype code: {dtype_code}")

        dtype = _CODE_TO_DTYPE[dtype_code]
        cfg = CrystallizedConfig(
            frontier_tokens=f_cap,
            ward_atoms=r_cap,
            pin_sink_tokens=s_cap,
            sharpness_threshold=sharpness_threshold,
            carrier_decay=carrier_decay,
            use_log_count_bias=bool(use_log_count_bias),
            use_index_correction=bool(use_index_correction),
            top1_mass_threshold=top1_mass_threshold,
            use_pre_rope_ward=bool(use_pre_rope_ward),
            use_cumulant_delta=bool(use_cumulant_delta),
        )
        archive = cls(
            num_heads=num_heads,
            head_dim=head_dim,
            config=cfg,
            dtype=dtype,
            device=device,
            rope_theta=rope_theta,
        )
        dev = torch.device(device)
        view = memoryview(data)
        off = header_size

        t, off = _raw_bytes_to_tensor(view, off, (num_heads, s_cap, head_dim), dtype)
        archive.sink_k.copy_(t.to(device=dev))
        t, off = _raw_bytes_to_tensor(view, off, (num_heads, s_cap, head_dim), dtype)
        archive.sink_v.copy_(t.to(device=dev))

        if quant_bits in (4, 8) and (num_heads * r_cap * head_dim) > 0:
            packed_dtype = torch.uint8 if quant_bits == 4 else torch.int8
            orig_shape = (num_heads, r_cap, head_dim)

            (qk_len,) = struct.unpack("<I", view[off : off + 4])
            off += 4
            qk_packed_bytes = bytes(view[off : off + qk_len])
            off += qk_len
            qk_packed = torch.frombuffer(bytearray(qk_packed_bytes), dtype=packed_dtype).contiguous().clone()
            qk_scales, off = _raw_bytes_to_tensor(view, off, (num_heads, r_cap, 1), torch.float32)
            qk_tensor = dequantize_tensor_kv(
                QuantizedKVTensor(packed=qk_packed, scales=qk_scales, orig_shape=orig_shape, bits=quant_bits),
                device=dev,
                dtype=dtype,
            )
            archive.atom_k.copy_(qk_tensor)

            (qv_len,) = struct.unpack("<I", view[off : off + 4])
            off += 4
            qv_packed_bytes = bytes(view[off : off + qv_len])
            off += qv_len
            qv_packed = torch.frombuffer(bytearray(qv_packed_bytes), dtype=packed_dtype).contiguous().clone()
            qv_scales, off = _raw_bytes_to_tensor(view, off, (num_heads, r_cap, 1), torch.float32)
            qv_tensor = dequantize_tensor_kv(
                QuantizedKVTensor(packed=qv_packed, scales=qv_scales, orig_shape=orig_shape, bits=quant_bits),
                device=dev,
                dtype=dtype,
            )
            archive.atom_v.copy_(qv_tensor)
        else:
            t, off = _raw_bytes_to_tensor(view, off, (num_heads, r_cap, head_dim), dtype)
            archive.atom_k.copy_(t.to(device=dev))
            t, off = _raw_bytes_to_tensor(view, off, (num_heads, r_cap, head_dim), dtype)
            archive.atom_v.copy_(t.to(device=dev))

        t, off = _raw_bytes_to_tensor(view, off, (num_heads, r_cap), torch.float32)
        archive.atom_counts.copy_(t.to(device=dev))
        t, off = _raw_bytes_to_tensor(view, off, (num_heads, r_cap), torch.float32)
        archive.atom_pos.copy_(t.to(device=dev))

        t, off = _raw_bytes_to_tensor(view, off, (num_heads, f_cap, head_dim), dtype)
        archive.frontier_k.copy_(t.to(device=dev))
        t, off = _raw_bytes_to_tensor(view, off, (num_heads, f_cap, head_dim), dtype)
        archive.frontier_v.copy_(t.to(device=dev))
        t, off = _raw_bytes_to_tensor(view, off, (num_heads, f_cap), torch.float32)
        archive.frontier_pos.copy_(t.to(device=dev))

        if version >= 3:
            t, off = _raw_bytes_to_tensor(view, off, (num_heads, r_cap, head_dim), torch.float32)
            archive.atom_k2.copy_(t.to(device=dev))
        else:
            archive.atom_k2.copy_(archive.atom_k.float().pow(2))

        archive.total_tokens_seen = int(total_tokens_seen)
        archive.active_sink = int(active_sink)
        archive.active_atoms = int(active_atoms)
        archive.active_frontier = int(active_frontier)
        return archive


# ---------------------------------------------------------------------------
# 5. Layer & Model State + Hybrid Model Prefill Helper
# ---------------------------------------------------------------------------


class CrystallizedAttentionLayerState:
    """Combines `PinnedSinkWardArchive` (sharp heads) and `FixedStateCarrier` (diffuse heads)
    for a single full-attention layer (supports both MHA and GQA).
    """

    def __init__(
        self,
        layer_idx: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        sharp_kv_heads: Sequence[int],
        diffuse_kv_heads: Sequence[int],
        config: Optional[CrystallizedConfig] = None,
        dtype: torch.dtype = torch.float32,
        device: Union[str, torch.device] = "cpu",
        rope_theta: Optional[float] = None,
    ) -> None:
        if num_heads % num_kv_heads != 0:
            raise ValueError(f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
        self.layer_idx = int(layer_idx)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.n_rep = self.num_heads // self.num_kv_heads
        self.head_dim = int(head_dim)
        self.config = config or CrystallizedConfig()
        self.dtype = dtype
        self.device = torch.device(device)
        self.rope_theta: Optional[float] = float(rope_theta) if rope_theta is not None else None

        self.sharp_kv_heads: List[int] = sorted(int(h) for h in sharp_kv_heads)
        self.diffuse_kv_heads: List[int] = sorted(int(h) for h in diffuse_kv_heads)
        if sorted(self.sharp_kv_heads + self.diffuse_kv_heads) != list(range(self.num_kv_heads)):
            raise ValueError(
                f"sharp_kv_heads ({self.sharp_kv_heads}) and diffuse_kv_heads ({self.diffuse_kv_heads}) "
                f"must partition range({self.num_kv_heads})"
            )

        self.sharp_q_heads: List[int] = [
            kv_h * self.n_rep + r for kv_h in self.sharp_kv_heads for r in range(self.n_rep)
        ]
        self.diffuse_q_heads: List[int] = [
            kv_h * self.n_rep + r for kv_h in self.diffuse_kv_heads for r in range(self.n_rep)
        ]

        self.ward_archive: Optional[PinnedSinkWardArchive] = (
            PinnedSinkWardArchive(
                num_heads=len(self.sharp_kv_heads),
                head_dim=self.head_dim,
                config=self.config,
                dtype=dtype,
                device=self.device,
                rope_theta=self.rope_theta,
            )
            if len(self.sharp_kv_heads) > 0
            else None
        )
        self.carrier: Optional[FixedStateCarrier] = (
            FixedStateCarrier(
                num_heads=len(self.diffuse_kv_heads),
                head_dim=self.head_dim,
                value_dim=self.head_dim,
                config=self.config,
                dtype=dtype,
                device=self.device,
            )
            if len(self.diffuse_kv_heads) > 0
            else None
        )

    @property
    def total_tokens_seen(self) -> int:
        if self.ward_archive is not None:
            return self.ward_archive.total_tokens_seen
        if self.carrier is not None:
            return self.carrier.total_tokens_seen
        return 0

    @torch.no_grad()
    def update(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        k_pre_rope: Optional[torch.Tensor] = None,
    ) -> None:
        """Stream new KV chunk `[H_kv, T, D]` or `[1, H_kv, T, D]` into sharp & diffuse states.

        When `k_pre_rope` is provided and `config.use_pre_rope_ward` is enabled with a
        configured `rope_theta`, sharp heads receive pre-RoPE `k_pre_rope` while diffuse
        carrier heads receive RoPE-rotated `k_new`.
        """
        k_in, v_in = _normalize_kv_input(k_new, v_new, self.num_kv_heads, self.head_dim, self.head_dim)
        if self.ward_archive is not None:
            if (
                k_pre_rope is not None
                and self.config.use_pre_rope_ward
                and self.ward_archive.rope_theta is not None
            ):
                k_ward_in, _ = _normalize_kv_input(
                    k_pre_rope, v_new, self.num_kv_heads, self.head_dim, self.head_dim
                )
            else:
                k_ward_in = k_in
            idx = torch.tensor(self.sharp_kv_heads, dtype=torch.long, device=k_ward_in.device)
            self.ward_archive.update(k_ward_in.index_select(0, idx), v_in.index_select(0, idx))
        if self.carrier is not None:
            idx = torch.tensor(self.diffuse_kv_heads, dtype=torch.long, device=k_in.device)
            self.carrier.update(k_in.index_select(0, idx), v_in.index_select(0, idx))

    def attend(
        self,
        q: torch.Tensor,
        query_pos: Optional[Union[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Attend queries `[H_q, T_q, D]` or `[B, H_q, T_q, D]` using partitioned head states."""
        squeeze_batch = False
        if q.ndim == 3:
            q_4d = q.unsqueeze(0)
            squeeze_batch = True
        elif q.ndim == 4:
            q_4d = q
        else:
            raise ValueError(f"Expected 3D or 4D query tensor, got shape {tuple(q.shape)}")

        bsz, q_heads, t_q, d_k = q_4d.shape
        if q_heads != self.num_heads or d_k != self.head_dim:
            raise ValueError(
                f"Expected query shape [B, {self.num_heads}, T, {self.head_dim}], got {tuple(q_4d.shape)}"
            )

        out = torch.empty_like(q_4d)
        if self.ward_archive is not None:
            s_idx = torch.tensor(self.sharp_q_heads, dtype=torch.long, device=q_4d.device)
            s_out = self.ward_archive.attend(q_4d.index_select(1, s_idx), query_pos=query_pos)
            out[:, self.sharp_q_heads, :, :] = s_out
        if self.carrier is not None:
            d_idx = torch.tensor(self.diffuse_q_heads, dtype=torch.long, device=q_4d.device)
            d_out = self.carrier.attend(q_4d.index_select(1, d_idx), query_pos=query_pos)
            out[:, self.diffuse_q_heads, :, :] = d_out

        return out.squeeze(0) if squeeze_batch else out

    def attend_with_query_kv(
        self,
        q: torch.Tensor,
        k_q: torch.Tensor,
        v_q: torch.Tensor,
        query_pos: Optional[Union[int, torch.Tensor]] = None,
        k_q_pre_rope: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Attend queries causally over `[past_layer_state | current_query_kv]` WITHOUT mutating state."""
        squeeze_batch = False
        if q.ndim == 3:
            q_4d = q.unsqueeze(0)
            squeeze_batch = True
        elif q.ndim == 4:
            q_4d = q
        else:
            raise ValueError(f"Expected 3D or 4D query tensor, got shape {tuple(q.shape)}")

        k_4d = k_q.unsqueeze(0) if k_q.ndim == 3 else k_q
        v_4d = v_q.unsqueeze(0) if v_q.ndim == 3 else v_q
        if k_4d.ndim != 4 or v_4d.ndim != 4:
            raise ValueError(
                f"Expected 3D or 4D query KV tensors, got k_q={tuple(k_q.shape)}, v_q={tuple(v_q.shape)}"
            )

        bsz, q_heads, t_q, d_k = q_4d.shape
        if q_heads != self.num_heads or d_k != self.head_dim:
            raise ValueError(
                f"Expected query shape [B, {self.num_heads}, T, {self.head_dim}], got {tuple(q_4d.shape)}"
            )
        if k_4d.shape != (bsz, self.num_kv_heads, t_q, self.head_dim):
            raise ValueError(
                f"Expected k_q shape {(bsz, self.num_kv_heads, t_q, self.head_dim)}, got {tuple(k_4d.shape)}"
            )
        if v_4d.shape != (bsz, self.num_kv_heads, t_q, self.head_dim):
            raise ValueError(
                f"Expected v_q shape {(bsz, self.num_kv_heads, t_q, self.head_dim)}, got {tuple(v_4d.shape)}"
            )

        out = torch.empty_like(q_4d)
        if self.ward_archive is not None:
            if (
                k_q_pre_rope is not None
                and self.config.use_pre_rope_ward
                and self.ward_archive.rope_theta is not None
            ):
                k_ward_4d = k_q_pre_rope.unsqueeze(0) if k_q_pre_rope.ndim == 3 else k_q_pre_rope
                if k_ward_4d.shape != k_4d.shape:
                    raise ValueError(
                        f"Expected k_q_pre_rope shape {tuple(k_4d.shape)}, got {tuple(k_ward_4d.shape)}"
                    )
            else:
                k_ward_4d = k_4d
            s_q_idx = torch.tensor(self.sharp_q_heads, dtype=torch.long, device=q_4d.device)
            s_kv_idx = torch.tensor(self.sharp_kv_heads, dtype=torch.long, device=k_ward_4d.device)
            s_out = self.ward_archive.attend_with_query_kv(
                q_4d.index_select(1, s_q_idx),
                k_ward_4d.index_select(1, s_kv_idx),
                v_4d.index_select(1, s_kv_idx),
                query_pos=query_pos,
            )
            out[:, self.sharp_q_heads, :, :] = s_out
        if self.carrier is not None:
            d_q_idx = torch.tensor(self.diffuse_q_heads, dtype=torch.long, device=q_4d.device)
            d_kv_idx = torch.tensor(self.diffuse_kv_heads, dtype=torch.long, device=k_4d.device)
            d_out = self.carrier.attend_with_query_kv(
                q_4d.index_select(1, d_q_idx),
                k_4d.index_select(1, d_kv_idx),
                v_4d.index_select(1, d_kv_idx),
                query_pos=query_pos,
            )
            out[:, self.diffuse_q_heads, :, :] = d_out

        return out.squeeze(0) if squeeze_batch else out

    def exact_bytes(self) -> int:
        """Deduplicated physical bytes for this layer's crystallized state (strictly O(1))."""
        total = 0
        if self.ward_archive is not None:
            total += self.ward_archive.exact_bytes()
        if self.carrier is not None:
            total += self.carrier.exact_bytes()
        return total

    def clone(self) -> "CrystallizedAttentionLayerState":
        """Return a deep copy of this layer state with cloned archive/carrier buffers."""
        cfg = CrystallizedConfig(
            frontier_tokens=self.config.frontier_tokens,
            ward_atoms=self.config.ward_atoms,
            pin_sink_tokens=self.config.pin_sink_tokens,
            sharpness_threshold=self.config.sharpness_threshold,
            carrier_decay=self.config.carrier_decay,
            use_log_count_bias=self.config.use_log_count_bias,
            use_index_correction=self.config.use_index_correction,
            top1_mass_threshold=self.config.top1_mass_threshold,
            use_pre_rope_ward=self.config.use_pre_rope_ward,
            use_cumulant_delta=self.config.use_cumulant_delta,
        )
        copy = CrystallizedAttentionLayerState(
            layer_idx=self.layer_idx,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            sharp_kv_heads=list(self.sharp_kv_heads),
            diffuse_kv_heads=list(self.diffuse_kv_heads),
            config=cfg,
            dtype=self.dtype,
            device=self.device,
            rope_theta=self.rope_theta,
        )
        copy.ward_archive = self.ward_archive.clone() if self.ward_archive is not None else None
        copy.carrier = self.carrier.clone() if self.carrier is not None else None
        return copy

    def to_bytes(self, quantize_atoms_bits: Optional[int] = None) -> bytes:
        """Serialize layer state to a compact, pickle-free binary payload."""
        if self.dtype not in _DTYPE_TO_CODE:
            raise ValueError(f"Unsupported dtype for serialization: {self.dtype}")
        dtype_code = _DTYPE_TO_CODE[self.dtype]
        ward_bytes = (
            self.ward_archive.to_bytes(quantize_atoms_bits=quantize_atoms_bits)
            if self.ward_archive is not None
            else b""
        )
        carrier_bytes = self.carrier.to_bytes() if self.carrier is not None else b""
        has_rope_theta = 1 if self.rope_theta is not None else 0
        rope_theta_val = float(self.rope_theta) if self.rope_theta is not None else 0.0
        header = struct.pack(
            _CALS_HEADER_FMT,
            _CALS_MAGIC,
            _CALS_VERSION,
            dtype_code,
            self.layer_idx,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            len(self.sharp_kv_heads),
            len(self.diffuse_kv_heads),
            len(ward_bytes),
            len(carrier_bytes),
            self.config.pin_sink_tokens,
            self.config.ward_atoms,
            self.config.frontier_tokens,
            float(self.config.sharpness_threshold),
            float(self.config.carrier_decay),
            float(self.config.top1_mass_threshold),
            rope_theta_val,
            1 if self.config.use_log_count_bias else 0,
            1 if self.config.use_index_correction else 0,
            1 if self.config.use_pre_rope_ward else 0,
            has_rope_theta,
        )
        parts = [header]
        if self.sharp_kv_heads:
            parts.append(struct.pack(f"<{len(self.sharp_kv_heads)}I", *self.sharp_kv_heads))
        if self.diffuse_kv_heads:
            parts.append(struct.pack(f"<{len(self.diffuse_kv_heads)}I", *self.diffuse_kv_heads))
        if ward_bytes:
            parts.append(ward_bytes)
        if carrier_bytes:
            parts.append(carrier_bytes)
        return b"".join(parts)

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        device: Union[str, torch.device] = "cpu",
    ) -> "CrystallizedAttentionLayerState":
        """Deserialize layer state from bytes produced by `to_bytes()` (v1 and v2)."""
        if len(data) < 6:
            raise ValueError("Truncated CrystallizedAttentionLayerState payload")
        magic, version = struct.unpack("<4sB", data[:5])
        if magic != _CALS_MAGIC:
            raise ValueError(f"Invalid CrystallizedAttentionLayerState magic: {magic!r}")
        if version == 1:
            header_size = struct.calcsize(_CALS_HEADER_V1_FMT)
            if len(data) < header_size:
                raise ValueError("Truncated CrystallizedAttentionLayerState payload")
            (
                _,
                _,
                dtype_code,
                layer_idx,
                num_heads,
                num_kv_heads,
                head_dim,
                n_sharp_kv,
                n_diffuse_kv,
                ward_len,
                carrier_len,
                s_cap,
                r_cap,
                f_cap,
                sharpness_threshold,
                carrier_decay,
                top1_mass_threshold,
                use_log_count_bias,
                use_index_correction,
            ) = struct.unpack(_CALS_HEADER_V1_FMT, data[:header_size])
            rope_theta: Optional[float] = None
            use_pre_rope_ward = True
        elif version == _CALS_VERSION:
            header_size = struct.calcsize(_CALS_HEADER_FMT)
            if len(data) < header_size:
                raise ValueError("Truncated CrystallizedAttentionLayerState payload")
            (
                _,
                _,
                dtype_code,
                layer_idx,
                num_heads,
                num_kv_heads,
                head_dim,
                n_sharp_kv,
                n_diffuse_kv,
                ward_len,
                carrier_len,
                s_cap,
                r_cap,
                f_cap,
                sharpness_threshold,
                carrier_decay,
                top1_mass_threshold,
                rope_theta_val,
                use_log_count_bias,
                use_index_correction,
                use_pre_rope_ward,
                has_rope_theta,
            ) = struct.unpack(_CALS_HEADER_FMT, data[:header_size])
            rope_theta = float(rope_theta_val) if has_rope_theta else None
        else:
            raise ValueError(f"Unsupported CrystallizedAttentionLayerState version: {version}")

        if dtype_code not in _CODE_TO_DTYPE:
            raise ValueError(f"Unknown dtype code: {dtype_code}")

        dtype = _CODE_TO_DTYPE[dtype_code]
        cfg = CrystallizedConfig(
            frontier_tokens=f_cap,
            ward_atoms=r_cap,
            pin_sink_tokens=s_cap,
            sharpness_threshold=sharpness_threshold,
            carrier_decay=carrier_decay,
            use_log_count_bias=bool(use_log_count_bias),
            use_index_correction=bool(use_index_correction),
            top1_mass_threshold=top1_mass_threshold,
            use_pre_rope_ward=bool(use_pre_rope_ward),
        )
        view = memoryview(data)
        off = header_size

        sharp_kv: List[int] = []
        if n_sharp_kv > 0:
            sz = 4 * n_sharp_kv
            sharp_kv = list(struct.unpack(f"<{n_sharp_kv}I", view[off : off + sz]))
            off += sz

        diffuse_kv: List[int] = []
        if n_diffuse_kv > 0:
            sz = 4 * n_diffuse_kv
            diffuse_kv = list(struct.unpack(f"<{n_diffuse_kv}I", view[off : off + sz]))
            off += sz

        layer = cls(
            layer_idx=layer_idx,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            sharp_kv_heads=sharp_kv,
            diffuse_kv_heads=diffuse_kv,
            config=cfg,
            dtype=dtype,
            device=device,
            rope_theta=rope_theta,
        )
        if ward_len > 0:
            layer.ward_archive = PinnedSinkWardArchive.from_bytes(
                bytes(view[off : off + ward_len]), device=device
            )
            layer.config.use_cumulant_delta = layer.ward_archive.config.use_cumulant_delta
            off += ward_len
        else:
            layer.ward_archive = None

        if carrier_len > 0:
            layer.carrier = FixedStateCarrier.from_bytes(
                bytes(view[off : off + carrier_len]), device=device
            )
            off += carrier_len
        else:
            layer.carrier = None

        return layer


_CALS_MAGIC = b"CALS"
_CALS_VERSION = 2
_CALS_HEADER_V1_FMT = "<4sBBIIIIIIIIIIIdddBB"
_CALS_HEADER_FMT = "<4sBBIIIIIIIIIIIddddBBBB"

_CMST_MAGIC = b"CMST"
_CMST_VERSION = 2
_CMST_HEADER_V1_FMT = "<4sBQIIIIIdddBB"
_CMST_HEADER_FMT = "<4sBQQIIIIIdddBBB"

_CMSA_MAGIC = b"CMSA"
_CMSA_HEADER_FMT = "<4s32s32sI"


@dataclass
class CrystallizedModelState:
    """Strictly O(1) full-model state for a hybrid recurrent + full-attention model."""

    config: CrystallizedConfig
    full_attn_layers: Dict[int, CrystallizedAttentionLayerState] = field(default_factory=dict)
    linear_attn_states: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    head_reports: Dict[int, HeadSharpnessReport] = field(default_factory=dict)
    total_tokens_seen: int = 0
    last_logits: Optional[torch.Tensor] = None
    noise_tokens_skipped: int = 0

    def full_attention_bytes(self) -> int:
        return sum(layer.exact_bytes() for layer in self.full_attn_layers.values())

    def linear_attention_bytes(self) -> int:
        tensors: List[torch.Tensor] = []
        for s0, s1 in self.linear_attn_states.values():
            tensors.append(s0)
            tensors.append(s1)
        return _deduplicated_tensor_bytes(tensors)

    def exact_bytes(self) -> int:
        """Total deduplicated physical byte footprint (strictly O(1) w.r.t. sequence length L)."""
        return self.full_attention_bytes() + self.linear_attention_bytes()

    def clone(self) -> "CrystallizedModelState":
        """Return a deep copy of this model state with all layer/recurrent tensors cloned."""
        cfg = CrystallizedConfig(
            frontier_tokens=self.config.frontier_tokens,
            ward_atoms=self.config.ward_atoms,
            pin_sink_tokens=self.config.pin_sink_tokens,
            sharpness_threshold=self.config.sharpness_threshold,
            carrier_decay=self.config.carrier_decay,
            use_log_count_bias=self.config.use_log_count_bias,
            use_index_correction=self.config.use_index_correction,
            top1_mass_threshold=self.config.top1_mass_threshold,
            use_pre_rope_ward=self.config.use_pre_rope_ward,
            use_cumulant_delta=self.config.use_cumulant_delta,
        )
        full_copy = {idx: layer.clone() for idx, layer in self.full_attn_layers.items()}
        linear_copy = {
            idx: (s0.detach().contiguous().clone(), s1.detach().contiguous().clone())
            for idx, (s0, s1) in self.linear_attn_states.items()
        }
        reports_copy = {
            idx: HeadSharpnessReport(
                sharp_head_indices=list(rep.sharp_head_indices),
                diffuse_head_indices=list(rep.diffuse_head_indices),
                mean_norm_entropy=rep.mean_norm_entropy.detach().clone(),
                mean_top1_mass=rep.mean_top1_mass.detach().clone(),
                sharpness_threshold=rep.sharpness_threshold,
                top1_mass_threshold=rep.top1_mass_threshold,
            )
            for idx, rep in self.head_reports.items()
        }
        last_logits_copy = self.last_logits.detach().clone() if self.last_logits is not None else None
        return CrystallizedModelState(
            config=cfg,
            full_attn_layers=full_copy,
            linear_attn_states=linear_copy,
            head_reports=reports_copy,
            total_tokens_seen=int(self.total_tokens_seen),
            last_logits=last_logits_copy,
            noise_tokens_skipped=int(self.noise_tokens_skipped),
        )

    def to_bytes(
        self,
        quantize_atoms_bits: Optional[int] = None,
        repo_id: Optional[str] = None,
        hmac_key: Optional[bytes] = None,
    ) -> bytes:
        """Serialize full model state to a compact, pickle-free binary payload.

        Serializes `config`, `total_tokens_seen`, `noise_tokens_skipped`, all
        `full_attn_layers` (with optional INT4/INT8 cold Ward atom quantization),
        and all `linear_attn_states`.

        When `hmac_key` is provided, wraps the `CMST` payload in a signed `CMSA`
        envelope bound to `repo_id` via HMAC-SHA256.
        """
        header = struct.pack(
            _CMST_HEADER_FMT,
            _CMST_MAGIC,
            _CMST_VERSION,
            int(self.total_tokens_seen),
            int(self.noise_tokens_skipped),
            len(self.full_attn_layers),
            len(self.linear_attn_states),
            self.config.pin_sink_tokens,
            self.config.ward_atoms,
            self.config.frontier_tokens,
            float(self.config.sharpness_threshold),
            float(self.config.carrier_decay),
            float(self.config.top1_mass_threshold),
            1 if self.config.use_log_count_bias else 0,
            1 if self.config.use_index_correction else 0,
            1 if self.config.use_pre_rope_ward else 0,
        )
        parts: List[bytes] = [header]

        for idx in sorted(self.full_attn_layers.keys()):
            layer_bytes = self.full_attn_layers[idx].to_bytes(quantize_atoms_bits=quantize_atoms_bits)
            parts.append(struct.pack("<II", int(idx), len(layer_bytes)))
            parts.append(layer_bytes)

        for idx in sorted(self.linear_attn_states.keys()):
            state_pair = self.linear_attn_states[idx]
            parts.append(struct.pack("<IB", int(idx), len(state_pair)))
            for t in state_pair:
                if t.dtype not in _DTYPE_TO_CODE:
                    raise ValueError(f"Unsupported linear-attention state dtype: {t.dtype}")
                dtype_code = _DTYPE_TO_CODE[t.dtype]
                ndim = int(t.ndim)
                raw = _tensor_to_raw_bytes(t)
                parts.append(struct.pack("<BB", dtype_code, ndim))
                if ndim > 0:
                    parts.append(struct.pack(f"<{ndim}I", *t.shape))
                parts.append(struct.pack("<I", len(raw)))
                if raw:
                    parts.append(raw)

        payload = b"".join(parts)
        if hmac_key is not None:
            if not isinstance(hmac_key, (bytes, bytearray)) or len(hmac_key) == 0:
                raise ValueError("hmac_key must be non-empty bytes")
            repo_id_hash = hashlib.sha256((repo_id or "").encode("utf-8")).digest()
            auth_msg = _CMSA_MAGIC + repo_id_hash + struct.pack("<I", len(payload)) + payload
            tag = hmac.new(bytes(hmac_key), auth_msg, hashlib.sha256).digest()
            envelope_header = struct.pack(_CMSA_HEADER_FMT, _CMSA_MAGIC, repo_id_hash, tag, len(payload))
            return envelope_header + payload
        return payload

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        device: Union[str, torch.device] = "cpu",
        expected_repo_id: Optional[str] = None,
        hmac_key: Optional[bytes] = None,
    ) -> "CrystallizedModelState":
        """Deserialize full model state from bytes produced by `to_bytes()` (unsigned `CMST` or signed `CMSA`)."""
        if len(data) < 5:
            raise ValueError("Truncated CrystallizedModelState payload")

        if data[:4] == _CMSA_MAGIC:
            if hmac_key is None or not isinstance(hmac_key, (bytes, bytearray)) or len(hmac_key) == 0:
                raise ValueError("Signed CMSA CrystallizedModelState payload requires non-empty hmac_key")
            env_size = struct.calcsize(_CMSA_HEADER_FMT)
            if len(data) < env_size:
                raise ValueError("Truncated CMSA envelope")
            _, repo_id_hash, tag, payload_len = struct.unpack(_CMSA_HEADER_FMT, data[:env_size])
            if len(data) != env_size + payload_len:
                raise ValueError(
                    f"CMSA payload length mismatch: header={payload_len}, actual={len(data) - env_size}"
                )
            payload = data[env_size : env_size + payload_len]
            auth_msg = _CMSA_MAGIC + repo_id_hash + struct.pack("<I", payload_len) + payload
            expected_tag = hmac.new(bytes(hmac_key), auth_msg, hashlib.sha256).digest()
            if not hmac.compare_digest(tag, expected_tag):
                raise ValueError("Invalid HMAC-SHA256 signature on CrystallizedModelState payload")
            if expected_repo_id is not None:
                expected_hash = hashlib.sha256(expected_repo_id.encode("utf-8")).digest()
                if not hmac.compare_digest(repo_id_hash, expected_hash):
                    raise ValueError(
                        f"Repository ID mismatch on CrystallizedModelState payload (expected {expected_repo_id!r})"
                    )
            data = payload

        if len(data) < 5:
            raise ValueError("Truncated CrystallizedModelState payload")
        magic, version = struct.unpack("<4sB", data[:5])
        if magic != _CMST_MAGIC:
            raise ValueError(f"Invalid CrystallizedModelState magic: {magic!r}")
        if version == 1:
            header_size = struct.calcsize(_CMST_HEADER_V1_FMT)
            if len(data) < header_size:
                raise ValueError("Truncated CrystallizedModelState payload")
            (
                _,
                _,
                total_tokens_seen,
                n_full_layers,
                n_linear_layers,
                s_cap,
                r_cap,
                f_cap,
                sharpness_threshold,
                carrier_decay,
                top1_mass_threshold,
                use_log_count_bias,
                use_index_correction,
            ) = struct.unpack(_CMST_HEADER_V1_FMT, data[:header_size])
            noise_tokens_skipped = 0
            use_pre_rope_ward = True
        elif version == _CMST_VERSION:
            header_size = struct.calcsize(_CMST_HEADER_FMT)
            if len(data) < header_size:
                raise ValueError("Truncated CrystallizedModelState payload")
            (
                _,
                _,
                total_tokens_seen,
                noise_tokens_skipped,
                n_full_layers,
                n_linear_layers,
                s_cap,
                r_cap,
                f_cap,
                sharpness_threshold,
                carrier_decay,
                top1_mass_threshold,
                use_log_count_bias,
                use_index_correction,
                use_pre_rope_ward,
            ) = struct.unpack(_CMST_HEADER_FMT, data[:header_size])
        else:
            raise ValueError(f"Unsupported CrystallizedModelState version: {version}")

        cfg = CrystallizedConfig(
            frontier_tokens=f_cap,
            ward_atoms=r_cap,
            pin_sink_tokens=s_cap,
            sharpness_threshold=sharpness_threshold,
            carrier_decay=carrier_decay,
            use_log_count_bias=bool(use_log_count_bias),
            use_index_correction=bool(use_index_correction),
            top1_mass_threshold=top1_mass_threshold,
            use_pre_rope_ward=bool(use_pre_rope_ward),
        )
        dev = torch.device(device)
        view = memoryview(data)
        off = header_size

        full_layers: Dict[int, CrystallizedAttentionLayerState] = {}
        for _ in range(n_full_layers):
            layer_idx, layer_len = struct.unpack("<II", view[off : off + 8])
            off += 8
            full_layers[int(layer_idx)] = CrystallizedAttentionLayerState.from_bytes(
                bytes(view[off : off + layer_len]), device=device
            )
            off += layer_len

        linear_states: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for _ in range(n_linear_layers):
            layer_idx, n_tensors = struct.unpack("<IB", view[off : off + 5])
            off += 5
            tensors: List[torch.Tensor] = []
            for _ in range(n_tensors):
                dtype_code, ndim = struct.unpack("<BB", view[off : off + 2])
                off += 2
                if dtype_code not in _CODE_TO_DTYPE:
                    raise ValueError(f"Unknown dtype code: {dtype_code}")
                dtype = _CODE_TO_DTYPE[dtype_code]
                if ndim > 0:
                    shape = tuple(struct.unpack(f"<{ndim}I", view[off : off + 4 * ndim]))
                    off += 4 * ndim
                else:
                    shape = ()
                (raw_len,) = struct.unpack("<I", view[off : off + 4])
                off += 4
                t, next_off = _raw_bytes_to_tensor(view, off, shape, dtype)
                if next_off - off != raw_len:
                    raise ValueError(
                        f"Linear state tensor byte-length mismatch: expected {raw_len}, read {next_off - off}"
                    )
                off = next_off
                tensors.append(t.to(device=dev))
            linear_states[int(layer_idx)] = tuple(tensors)  # type: ignore[assignment]

        return cls(
            config=cfg,
            full_attn_layers=full_layers,
            linear_attn_states=linear_states,
            head_reports={},
            total_tokens_seen=int(total_tokens_seen),
            last_logits=None,
            noise_tokens_skipped=int(noise_tokens_skipped),
        )


def _partition_kv_heads_from_report(
    report: HeadSharpnessReport, num_heads: int, num_kv_heads: int
) -> Tuple[List[int], List[int]]:
    """Map query-head sharpness classification to KV-head groups (conservative: sharp if any Q head is sharp)."""
    n_rep = num_heads // num_kv_heads
    sharp_q = set(report.sharp_head_indices)
    sharp_kv: List[int] = []
    diffuse_kv: List[int] = []
    for kv_h in range(num_kv_heads):
        q_group = range(kv_h * n_rep, (kv_h + 1) * n_rep)
        if any(qh in sharp_q for qh in q_group):
            sharp_kv.append(kv_h)
        else:
            diffuse_kv.append(kv_h)
    return sharp_kv, diffuse_kv


def _resolve_backbone(model: nn.Module) -> nn.Module:
    """Unwrap standard HuggingFace CausalLM `model.model` backbone when present, else return `model`."""
    if (
        hasattr(model, "model")
        and hasattr(model.model, "layers")
        and hasattr(model.model, "embed_tokens")
    ):
        return model.model
    if hasattr(model, "embed_tokens") and hasattr(model, "layers"):
        return model
    raise ValueError(
        "Model must expose `embed_tokens` and `layers` (directly or via `model.model`), "
        "plus `norm` and `lm_head` (e.g. Qwen4HybridMiniModel or HuggingFace CausalLM)."
    )


def _resolve_attn_meta(model: nn.Module, attn: nn.Module) -> Tuple[int, int, int, float]:
    """Resolve `(n_heads, n_kv_heads, head_dim, rope_theta)` from `attn` or `model.config`."""
    cfg = getattr(model, "config", None)
    if cfg is not None and getattr(cfg, "text_config", None) is not None:
        cfg = cfg.text_config
    attn_cfg = getattr(attn, "config", None)

    def _first_int(*vals: Any) -> Optional[int]:
        for v in vals:
            if isinstance(v, int) and v > 0:
                return int(v)
        return None

    n_heads = _first_int(
        getattr(attn, "n_heads", None),
        getattr(attn, "num_heads", None),
        getattr(attn, "num_attention_heads", None),
        getattr(attn_cfg, "num_attention_heads", None) if attn_cfg is not None else None,
        getattr(cfg, "num_attention_heads", None) if cfg is not None else None,
    )
    head_dim = _first_int(
        getattr(attn, "head_dim", None),
        getattr(attn_cfg, "head_dim", None) if attn_cfg is not None else None,
        getattr(cfg, "head_dim", None) if cfg is not None else None,
    )
    if head_dim is None and n_heads is not None:
        q_proj = getattr(attn, "q_proj", None)
        if q_proj is not None and hasattr(q_proj, "out_features"):
            head_dim = int(q_proj.out_features) // n_heads
        elif cfg is not None and isinstance(getattr(cfg, "hidden_size", None), int):
            head_dim = int(cfg.hidden_size) // n_heads
    if n_heads is None and head_dim is not None:
        q_proj = getattr(attn, "q_proj", None)
        if q_proj is not None and hasattr(q_proj, "out_features"):
            n_heads = int(q_proj.out_features) // head_dim
    if n_heads is None or head_dim is None:
        raise ValueError(
            f"Could not resolve attention head metadata (n_heads={n_heads}, head_dim={head_dim}) "
            f"from {type(attn).__name__} or model.config"
        )

    n_kv_heads = _first_int(
        getattr(attn, "n_kv_heads", None),
        getattr(attn, "num_key_value_heads", None),
        getattr(attn_cfg, "num_key_value_heads", None) if attn_cfg is not None else None,
        getattr(cfg, "num_key_value_heads", None) if cfg is not None else None,
    )
    if n_kv_heads is None:
        k_proj = getattr(attn, "k_proj", None)
        if k_proj is not None and hasattr(k_proj, "out_features"):
            n_kv_heads = int(k_proj.out_features) // head_dim
        else:
            n_kv_heads = n_heads

    def _extract_rope_theta(obj: Any) -> Optional[float]:
        if obj is None:
            return None
        direct = getattr(obj, "rope_theta", None)
        if isinstance(direct, (int, float)) and direct > 0:
            return float(direct)
        rp = getattr(obj, "rope_parameters", None)
        if isinstance(rp, dict):
            val = rp.get("rope_theta")
            if isinstance(val, (int, float)) and val > 0:
                return float(val)
        return None

    rope_theta: float = 10000.0
    for candidate in (
        _extract_rope_theta(attn),
        _extract_rope_theta(attn_cfg),
        _extract_rope_theta(cfg),
    ):
        if candidate is not None:
            rope_theta = candidate
            break

    return n_heads, n_kv_heads, head_dim, rope_theta


def _normalize_token_ids(token_ids: torch.Tensor, fn_name: str) -> torch.Tensor:
    """Normalize 1D [L] or 2D [1, L] token IDs to 2D [1, L]."""
    if token_ids.ndim == 1:
        return token_ids.unsqueeze(0)
    if token_ids.ndim == 2:
        if token_ids.shape[0] != 1:
            raise ValueError(f"{fn_name} supports batch size 1, got {tuple(token_ids.shape)}")
        return token_ids
    raise ValueError(f"Expected 1D [L] or 2D [1, L] token_ids, got {tuple(token_ids.shape)}")


def _normalize_query_ids(query_ids: torch.Tensor) -> torch.Tensor:
    """Normalize 1D [Q] or 2D [B, Q] (B >= 1) query token IDs to 2D [B, Q]."""
    if query_ids.ndim == 1:
        return query_ids.unsqueeze(0)
    if query_ids.ndim == 2:
        if query_ids.shape[0] < 1:
            raise ValueError(f"crystallize_model_query requires batch size >= 1, got {tuple(query_ids.shape)}")
        return query_ids
    raise ValueError(f"Expected 1D [Q] or 2D [B, Q] query_ids, got {tuple(query_ids.shape)}")


@torch.no_grad()
def _stream_tokens_into_state(
    model: nn.Module,
    state: CrystallizedModelState,
    ids: torch.Tensor,
    chunk_size: int = 128,
    noise_mask: Optional[torch.Tensor] = None,
) -> CrystallizedModelState:
    """Stream `ids` `[1, L_new]` into `state` in-place starting at `state.total_tokens_seen`."""
    backbone = _resolve_backbone(model)
    norm_mod = getattr(backbone, "norm", getattr(model, "norm", None))
    lm_head = getattr(model, "lm_head", getattr(backbone, "lm_head", None))
    if norm_mod is None or lm_head is None:
        raise ValueError("Model must expose `norm` and `lm_head` (directly or via `model.model`).")

    param_ref = next(model.parameters())
    model_device = param_ref.device
    model_dtype = param_ref.dtype
    ids = ids.to(device=model_device)

    new_len = int(ids.shape[1])
    if new_len == 0:
        return state

    noise_mask_1d: Optional[torch.Tensor] = None
    if noise_mask is not None:
        nm = noise_mask.to(device=model_device, dtype=torch.bool)
        if nm.ndim == 2 and nm.shape[0] == 1:
            nm = nm.squeeze(0)
        if nm.ndim != 1 or int(nm.shape[0]) != new_len:
            raise ValueError(
                f"noise_mask must have shape [{new_len}] or [1, {new_len}], got {tuple(noise_mask.shape)}"
            )
        noise_mask_1d = nm

    cfg = state.config
    step = max(1, int(chunk_size))
    if cfg.frontier_tokens > 0:
        step = min(step, cfg.frontier_tokens)

    ingested_tokens = int(state.total_tokens_seen)
    last_token_logits: Optional[torch.Tensor] = state.last_logits

    for rel_offset in range(0, new_len, step):
        chunk = ids[:, rel_offset : rel_offset + step]
        c_len = int(chunk.shape[1])

        c_noise: Optional[torch.Tensor] = None
        if noise_mask_1d is not None:
            c_noise = noise_mask_1d[rel_offset : rel_offset + c_len]
            if bool(c_noise.all().item()):
                # Pure noise chunk: fast-skip updating full_attn_layers and linear_attn_states
                state.noise_tokens_skipped += c_len
                continue

        pos_offset = ingested_tokens
        has_partial_noise = c_noise is not None and bool(c_noise.any().item())
        keep_mask: Optional[torch.Tensor] = (~c_noise) if has_partial_noise and c_noise is not None else None
        keep_count = int(keep_mask.sum().item()) if keep_mask is not None else c_len
        skip_count = c_len - keep_count

        x = backbone.embed_tokens(chunk)  # [1, C, D]
        q_pos = torch.arange(pos_offset, pos_offset + c_len, device=model_device, dtype=torch.float32)

        for idx, layer in enumerate(backbone.layers):
            h = layer.input_layernorm(x)
            if getattr(layer, "self_attn", None) is not None:
                attn = layer.self_attn
                n_heads, n_kv_heads, head_dim, rope_theta = _resolve_attn_meta(model, attn)
                bsz, seq_len, _ = h.shape
                q = attn.q_proj(h).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
                k_raw = attn.k_proj(h).view(bsz, seq_len, n_kv_heads, head_dim).transpose(1, 2)
                v = attn.v_proj(h).view(bsz, seq_len, n_kv_heads, head_dim).transpose(1, 2)

                if getattr(attn, "q_norm", None) is not None:
                    q = attn.q_norm(q)
                if getattr(attn, "k_norm", None) is not None:
                    k_raw = attn.k_norm(k_raw)

                q = _apply_rope(q, pos_offset, rope_theta)
                k_rope = _apply_rope(k_raw, pos_offset, rope_theta)

                if idx not in state.full_attn_layers:
                    report = classify_head_sharpness(
                        q,
                        k_rope,
                        sharpness_threshold=cfg.sharpness_threshold,
                        top1_mass_threshold=cfg.top1_mass_threshold,
                    )
                    state.head_reports[idx] = report
                    sharp_kv, diffuse_kv = _partition_kv_heads_from_report(
                        report, n_heads, n_kv_heads
                    )
                    state.full_attn_layers[idx] = CrystallizedAttentionLayerState(
                        layer_idx=idx,
                        num_heads=n_heads,
                        num_kv_heads=n_kv_heads,
                        head_dim=head_dim,
                        sharp_kv_heads=sharp_kv,
                        diffuse_kv_heads=diffuse_kv,
                        config=cfg,
                        dtype=model_dtype,
                        device=model_device,
                        rope_theta=rope_theta if cfg.use_pre_rope_ward else None,
                    )

                layer_state = state.full_attn_layers[idx]
                if keep_mask is not None:
                    layer_state.update(
                        k_rope[:, :, keep_mask, :],
                        v[:, :, keep_mask, :],
                        k_pre_rope=k_raw[:, :, keep_mask, :] if cfg.use_pre_rope_ward else None,
                    )
                else:
                    layer_state.update(
                        k_rope,
                        v,
                        k_pre_rope=k_raw if cfg.use_pre_rope_ward else None,
                    )
                attn_heads = layer_state.attend(q, query_pos=q_pos)
                attn_flat = attn_heads.transpose(1, 2).contiguous().view(bsz, seq_len, n_heads * head_dim)
                attn_out = attn.o_proj(attn_flat)
            else:
                linear_attn = layer.linear_attn
                attn_out, present_state = linear_attn(
                    h,
                    past_kv=state.linear_attn_states.get(idx),
                    pos_offset=pos_offset,
                )
                state.linear_attn_states[idx] = (
                    present_state[0].detach().contiguous().clone(),
                    present_state[1].detach().contiguous().clone(),
                )

            x = x + attn_out
            mlp_res = layer.mlp(layer.post_attention_layernorm(x))
            mlp_out = mlp_res[0] if isinstance(mlp_res, tuple) else mlp_res
            x = x + mlp_out

        # Keep only the final token's logits so state stays strictly O(1)
        last_h = norm_mod(x[:, -1:, :])
        last_token_logits = lm_head(last_h).detach()
        ingested_tokens += keep_count
        state.noise_tokens_skipped += skip_count

    state.total_tokens_seen = ingested_tokens
    state.last_logits = last_token_logits
    return state


@torch.no_grad()
def crystallize_model_prefill(
    model: nn.Module,
    token_ids: torch.Tensor,
    config: Optional[CrystallizedConfig] = None,
    chunk_size: int = 128,
    noise_mask: Optional[torch.Tensor] = None,
) -> CrystallizedModelState:
    """Stream `token_ids` through a hybrid or HuggingFace CausalLM model with zero gradients
    and strictly O(1) constant memory regardless of sequence length `L`.

    - Linear-attention (`GatedDeltaNetAttention`) layers carry their fixed-shape
      recurrent state `[1, H, d_h, d_h]`.
    - Full-attention (`GQAAttention` / HF `self_attn`) layers classify heads on the first chunk
      via `classify_head_sharpness` and maintain `CrystallizedAttentionLayerState`
      (`PinnedSinkWardArchive` for sharp heads, `FixedStateCarrier` for diffuse heads).
    - Optional `noise_mask` (`[L]` bool) skips updating states on sustained noise chunks
      and filters noise tokens from mixed chunks while tracking `noise_tokens_skipped`.
    """
    cfg = config or CrystallizedConfig()
    ids = _normalize_token_ids(token_ids, "crystallize_model_prefill")
    state = CrystallizedModelState(config=cfg)
    return _stream_tokens_into_state(model, state, ids, chunk_size=chunk_size, noise_mask=noise_mask)


@torch.no_grad()
def crystallize_model_append(
    model: nn.Module,
    state: CrystallizedModelState,
    new_token_ids: torch.Tensor,
    chunk_size: int = 128,
    noise_mask: Optional[torch.Tensor] = None,
) -> CrystallizedModelState:
    """Incrementally stream `new_token_ids` onto a cloned copy of `state` starting at `state.total_tokens_seen`.

    The input `state` is never mutated; a new `CrystallizedModelState` is returned with updated
    `full_attn_layers`, `linear_attn_states`, `total_tokens_seen`, `noise_tokens_skipped`, and `last_logits`.
    """
    ids = _normalize_token_ids(new_token_ids, "crystallize_model_append")
    new_state = state.clone()
    return _stream_tokens_into_state(model, new_state, ids, chunk_size=chunk_size, noise_mask=noise_mask)


@torch.no_grad()
def crystallize_model_query(
    model: nn.Module,
    state: CrystallizedModelState,
    query_ids: torch.Tensor,
) -> torch.Tensor:
    """Run a non-mutating forward pass over `query_ids` (`[Q]` or `[B, Q]`, `B >= 1`) against `state`.

    Starts at `pos_offset = state.total_tokens_seen`, uses `layer_state.attend_with_query_kv(...)`
    on full-attention layers, and passes `past_kv=state.linear_attn_states.get(idx)` (expanded
    to batch size `B` when `B > 1`) without overwriting `state.linear_attn_states[idx]`.

    Returns:
        logits tensor of shape `[B, Q, V]`.
    """
    ids = _normalize_query_ids(query_ids)
    backbone = _resolve_backbone(model)
    norm_mod = getattr(backbone, "norm", getattr(model, "norm", None))
    lm_head = getattr(model, "lm_head", getattr(backbone, "lm_head", None))
    if norm_mod is None or lm_head is None:
        raise ValueError("Model must expose `norm` and `lm_head` (directly or via `model.model`).")

    param_ref = next(model.parameters())
    model_device = param_ref.device
    ids = ids.to(device=model_device)

    pos_offset = int(state.total_tokens_seen)
    bsz, q_len = int(ids.shape[0]), int(ids.shape[1])
    x = backbone.embed_tokens(ids)  # [B, Q, D]
    q_pos = torch.arange(pos_offset, pos_offset + q_len, device=model_device, dtype=torch.float32)

    for idx, layer in enumerate(backbone.layers):
        h = layer.input_layernorm(x)
        if getattr(layer, "self_attn", None) is not None:
            attn = layer.self_attn
            layer_state = state.full_attn_layers.get(idx)
            if layer_state is not None:
                n_heads, n_kv_heads, head_dim, rope_theta = _resolve_attn_meta(model, attn)
                q = attn.q_proj(h).view(bsz, q_len, n_heads, head_dim).transpose(1, 2)
                k_raw = attn.k_proj(h).view(bsz, q_len, n_kv_heads, head_dim).transpose(1, 2)
                v = attn.v_proj(h).view(bsz, q_len, n_kv_heads, head_dim).transpose(1, 2)

                if getattr(attn, "q_norm", None) is not None:
                    q = attn.q_norm(q)
                if getattr(attn, "k_norm", None) is not None:
                    k_raw = attn.k_norm(k_raw)

                q = _apply_rope(q, pos_offset, rope_theta)
                k_rope = _apply_rope(k_raw, pos_offset, rope_theta)
                use_pre_rope = bool(
                    layer_state.config.use_pre_rope_ward and layer_state.rope_theta is not None
                )

                attn_heads = layer_state.attend_with_query_kv(
                    q,
                    k_rope,
                    v,
                    query_pos=q_pos,
                    k_q_pre_rope=k_raw if use_pre_rope else None,
                )
                attn_flat = attn_heads.transpose(1, 2).contiguous().view(bsz, q_len, n_heads * head_dim)
                attn_out = attn.o_proj(attn_flat)
            else:
                try:
                    attn_res = attn(h, past_kv=None, pos_offset=pos_offset)
                except TypeError:
                    attn_res = attn(h)
                attn_out = attn_res[0] if isinstance(attn_res, tuple) else attn_res
        else:
            linear_attn = layer.linear_attn
            past_state = state.linear_attn_states.get(idx)
            if past_state is not None and bsz > 1:
                past_state = tuple(
                    s.expand(bsz, *s.shape[1:]) if s.ndim >= 1 and s.shape[0] == 1 else s
                    for s in past_state
                )  # type: ignore[assignment]
            attn_out, _ = linear_attn(
                h,
                past_kv=past_state,
                pos_offset=pos_offset,
            )

        x = x + attn_out
        mlp_res = layer.mlp(layer.post_attention_layernorm(x))
        mlp_out = mlp_res[0] if isinstance(mlp_res, tuple) else mlp_res
        x = x + mlp_out

    logits = lm_head(norm_mod(x)).detach()
    return logits
