# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""2nd-Order Dyadic Cumulant + Low-Frequency Pi_B Block-Retrieved Attention.

Implements the exact streaming hybrid-memory attention operator:
  1. `DyadicAttentionConfig`: Hyperparameters (S, B, W_B, k, rope_theta,
     enable_cumulant_delta, use_quantized_cold).
  2. Exact mathematical primitives:
     - `apply_rope_delta(x, positions, theta)`: Block-diagonal rotary operator
       R(p) matching `model_compat._apply_rope` paired `(x1, x2)` convention,
       satisfying R(-p) R(p) = I and R(a) R(b) = R(a + b).
     - `uniform_quantize(x, bits)`: Per-vector uniform quantizer Q_nu(x).
     - `low_freq_subspace_mask(head_dim, block_size, theta, device)`:
       Exact Pi_B = bigoplus_{m=1}^{d/2} 1[theta_m (B - 1) < pi/2] I_2.
  3. `DyadicBlockArchive`: Per full-attention layer streaming archive maintaining:
     - Full-precision sinks [0, min(S, t+1))
     - Cold completed blocks C_t with Q_3-quantized (k^(0), v), exact additive
       5-tuple sufficient statistics mu_b = (m_b, S_b^k, S_b^v, S_b^p, S_b^{k2}),
       and Q_4-quantized low-frequency routing keys Pi_B Q_4(mean_norm * mean_dir)
     - Dyadic carry-chain M_t with |M_t| <= floor(log_2(s_t - S)) + 1
     - Full-precision hot sliding window [s_t, t] of length <= W_B * B
     - Exact GQA-aware top-k block routing, exact subtraction M_t (-) U_t,
       bounded virtual positions p_tilde_t(j) < S + (k + W_B) B, and 2nd-order
       diagonal cumulant correction Delta_b in a single numerically stable softmax.
  4. Model-level helpers: `DyadicModelState`, `dyadic_model_prefill`, and
     `dyadic_model_query` (non-mutating, batched `[B, Q]`, compatible with
     `Qwen4HybridMiniModel` and HuggingFace CausalLM backbones).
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

from .crystallized import _resolve_attn_meta, _resolve_backbone


# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------


@dataclass
class DyadicAttentionConfig:
    """Configuration for 2nd-order Dyadic Cumulant + Pi_B Block-Retrieved Attention."""

    sink_tokens: int = 4                    # S \in N_0
    block_size: int = 16                    # B \in N_+
    hot_blocks: int = 4                     # W_B \in N_+
    top_k_blocks: int = 4                   # k \in N_0
    rope_theta: float = 10000.0
    enable_cumulant_delta: bool = True      # g_b \in {0, 1}
    use_quantized_cold: bool = True         # Q_4 routing centroids, Q_3 retrieved block K/V
    max_cold_blocks: Optional[int] = None   # Optional hard cap on retained cold blocks for O(log L) memory
    cumulant_delta_max: Optional[float] = 2.0  # Smooth trust-region cap cap*tanh(Delta_b/cap) for pretrained outlier stability

    def __post_init__(self) -> None:
        if self.sink_tokens < 0:
            raise ValueError(f"sink_tokens must be >= 0, got {self.sink_tokens}")
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}")
        if self.hot_blocks < 1:
            raise ValueError(f"hot_blocks must be >= 1, got {self.hot_blocks}")
        if self.top_k_blocks < 0:
            raise ValueError(f"top_k_blocks must be >= 0, got {self.top_k_blocks}")
        if self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta must be > 0, got {self.rope_theta}")
        if self.max_cold_blocks is not None and self.max_cold_blocks < 0:
            raise ValueError(
                f"max_cold_blocks must be >= 0 or None, got {self.max_cold_blocks}"
            )
        if self.cumulant_delta_max is not None and self.cumulant_delta_max <= 0.0:
            raise ValueError(
                f"cumulant_delta_max must be > 0 or None, got {self.cumulant_delta_max}"
            )


# ---------------------------------------------------------------------------
# 2. Exact Mathematical Primitives
# ---------------------------------------------------------------------------


def apply_rope_delta(
    x: torch.Tensor,
    positions: Union[torch.Tensor, int, float],
    theta: float = 10000.0,
) -> torch.Tensor:
    """Apply exact rotary position operator R(p) to `x` (`[..., D]`).

    Uses the paired `(x[..., :D/2], x[..., D/2:])` convention of
    `model_compat._apply_rope` with frequencies `theta_m = theta^(-2(m-1)/d)`
    for `m = 1..d/2`, so `R(-p) R(p) = I` and `R(a) R(b) = R(a + b)` hold
    identically.
    """
    d_head = x.shape[-1]
    if d_head % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {d_head}")
    half = d_head // 2
    compute_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    inv_freq = 1.0 / (
        float(theta)
        ** (torch.arange(0, half, device=x.device, dtype=compute_dtype) / float(half))
    )
    if isinstance(positions, torch.Tensor):
        pos = positions.to(device=x.device, dtype=compute_dtype)
    else:
        pos = torch.tensor(float(positions), device=x.device, dtype=compute_dtype)

    if pos.ndim == 0:
        freqs = pos * inv_freq
    else:
        freqs = pos.unsqueeze(-1) * inv_freq

    cos = freqs.cos().to(dtype=x.dtype)
    sin = freqs.sin().to(dtype=x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def uniform_quantize(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Exact per-vector uniform quantizer along the last dimension:

        Q_nu(x) = delta_x * floor((x - x_min) / delta_x + 0.5) + x_min
        delta_x = (x_max - x_min) / (2^nu - 1)

    Constant vectors (`x_max == x_min`) are returned unchanged without NaN.
    """
    if bits < 1:
        raise ValueError(f"bits must be >= 1, got {bits}")
    if x.numel() == 0:
        return x.clone()
    x_f = x.float()
    x_min = x_f.amin(dim=-1, keepdim=True)
    x_max = x_f.amax(dim=-1, keepdim=True)
    span = x_max - x_min
    levels = float((1 << bits) - 1)
    safe_delta = torch.where(span > 0.0, span / levels, torch.ones_like(span))
    q_idx = torch.floor((x_f - x_min) / safe_delta + 0.5).clamp(0.0, levels)
    out = torch.where(span > 0.0, safe_delta * q_idx + x_min, x_f)
    return out.to(dtype=x.dtype)


def low_freq_subspace_mask(
    head_dim: int,
    block_size: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Exact low-frequency subspace projection mask Pi_B over `head_dim` coords.

        Pi_B = bigoplus_{m=1}^{d/2} 1[theta_m * (B - 1) < pi / 2] * I_2

    Returned as a 1D boolean tensor of shape `[head_dim]` matching the paired
    `(m, m + head_dim // 2)` layout of `model_compat._apply_rope`.
    """
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    half = head_dim // 2
    inv_freq = 1.0 / (
        float(theta)
        ** (torch.arange(0, half, device=device, dtype=torch.float32) / float(half))
    )
    half_mask = (inv_freq * float(block_size - 1)) < (math.pi / 2.0)
    return torch.cat([half_mask, half_mask], dim=-1)


# ---------------------------------------------------------------------------
# Internal helpers & compact quantized block storage
# ---------------------------------------------------------------------------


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


_DTYPE_TO_CODE: Dict[torch.dtype, int] = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
    torch.float64: 3,
    torch.int64: 4,
    torch.int32: 5,
    torch.uint8: 6,
    torch.bool: 7,
}
_CODE_TO_DTYPE: Dict[int, torch.dtype] = {v: k for k, v in _DTYPE_TO_CODE.items()}

_DYBA_MAGIC = b"DYBA"
_DYBA_VERSION = 1
_DYBA_HEADER_FMT = "<4sBBIIIIIIIQQdBBqIIII"

_DYMS_MAGIC = b"DYMS"
_DYMS_VERSION = 1
_DYMS_HEADER_FMT = "<4sBQBIIIIIIdBBq"

_DYMA_MAGIC = b"DYMA"
_DYMA_HEADER_FMT = "<4s32s32sI"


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
    if offset + nbytes > len(buf):
        raise ValueError(
            f"Truncated tensor payload: needed {nbytes} bytes at offset {offset}, buffer size {len(buf)}"
        )
    chunk = bytes(buf[offset : offset + nbytes])
    t = torch.frombuffer(bytearray(chunk), dtype=torch.uint8).view(dtype).reshape(shape).contiguous().clone()
    return t, offset + nbytes


def _pack_tensor(t: torch.Tensor) -> bytes:
    """Pack dtype, shape, and raw bytes of a tensor (pickle-free)."""
    if t.dtype not in _DTYPE_TO_CODE:
        raise ValueError(f"Unsupported dtype for serialization: {t.dtype}")
    dtype_code = _DTYPE_TO_CODE[t.dtype]
    ndim = int(t.ndim)
    raw = _tensor_to_raw_bytes(t)
    parts: List[bytes] = [struct.pack("<BB", dtype_code, ndim)]
    if ndim > 0:
        parts.append(struct.pack(f"<{ndim}I", *(int(s) for s in t.shape)))
    parts.append(struct.pack("<I", len(raw)))
    if raw:
        parts.append(raw)
    return b"".join(parts)


def _unpack_tensor(
    view: memoryview, off: int, device: torch.device
) -> Tuple[torch.Tensor, int]:
    """Unpack a tensor written by `_pack_tensor`."""
    if off + 2 > len(view):
        raise ValueError("Truncated tensor header")
    dtype_code, ndim = struct.unpack("<BB", view[off : off + 2])
    off += 2
    if dtype_code not in _CODE_TO_DTYPE:
        raise ValueError(f"Unknown dtype code: {dtype_code}")
    dtype = _CODE_TO_DTYPE[dtype_code]
    if ndim > 0:
        shape_bytes = 4 * ndim
        if off + shape_bytes > len(view):
            raise ValueError("Truncated tensor shape")
        shape = tuple(int(s) for s in struct.unpack(f"<{ndim}I", view[off : off + shape_bytes]))
        off += shape_bytes
    else:
        shape = ()
    if off + 4 > len(view):
        raise ValueError("Truncated tensor length")
    (raw_len,) = struct.unpack("<I", view[off : off + 4])
    off += 4
    t, next_off = _raw_bytes_to_tensor(view, off, shape, dtype)
    if next_off - off != raw_len:
        raise ValueError(
            f"Tensor byte-length mismatch: expected {raw_len}, read {next_off - off}"
        )
    return t.to(device=device), next_off


@dataclass
class _QuantizedTensor:
    """Compact bit-packed representation of `uniform_quantize(x, bits)`.

    For `bits == 3`, packs 8x 3-bit codes into 3 `uint8` bytes (24 bits) and stores
    per-vector `(x_min, delta)` in `float16` (falling back to `float32` if values
    exceed fp16 range), cutting cold-block physical storage by ~2.5x vs unpacked uint8.
    """

    codes: torch.Tensor        # packed uint8 (3-bit) or unpacked uint8
    x_min: torch.Tensor        # float16/float32, shape [..., 1]
    delta: torch.Tensor        # float16/float32, shape [..., 1] (0 where span == 0)
    orig_shape: Tuple[int, ...]
    bits: int

    @classmethod
    def quantize(cls, x: torch.Tensor, bits: int) -> "_QuantizedTensor":
        orig_shape = tuple(int(s) for s in x.shape)
        x_f = x.float()
        x_min = x_f.amin(dim=-1, keepdim=True)
        x_max = x_f.amax(dim=-1, keepdim=True)
        span = x_max - x_min
        levels = float((1 << bits) - 1)
        safe_delta = torch.where(span > 0.0, span / levels, torch.ones_like(span))
        q_idx = torch.floor((x_f - x_min) / safe_delta + 0.5).clamp(0.0, levels)
        raw_codes = torch.where(span > 0.0, q_idx, torch.zeros_like(q_idx)).to(torch.uint8)
        delta = torch.where(span > 0.0, span / levels, torch.zeros_like(span))

        if bits == 3 and raw_codes.numel() > 0:
            flat = raw_codes.reshape(-1)
            n = int(flat.numel())
            pad = (-n) % 8
            if pad:
                flat = F.pad(flat, (0, pad))
            g = flat.view(-1, 8).to(torch.int32)
            # Pack 8x 3-bit values [c0..c7] into 24 bits -> 3 uint8 bytes
            packed24 = (
                g[:, 0]
                | (g[:, 1] << 3)
                | (g[:, 2] << 6)
                | (g[:, 3] << 9)
                | (g[:, 4] << 12)
                | (g[:, 5] << 15)
                | (g[:, 6] << 18)
                | (g[:, 7] << 21)
            )
            b0 = (packed24 & 0xFF).to(torch.uint8)
            b1 = ((packed24 >> 8) & 0xFF).to(torch.uint8)
            b2 = ((packed24 >> 16) & 0xFF).to(torch.uint8)
            codes = torch.stack([b0, b1, b2], dim=-1).reshape(-1).contiguous()
        else:
            codes = raw_codes.contiguous()

        # Store scales in float16 when safely representable
        max_abs = float(torch.maximum(x_min.abs().max(), delta.abs().max()).item()) if x_min.numel() > 0 else 0.0
        if x.dtype != torch.float64 and max_abs < 60000.0:
            x_min_s = x_min.to(torch.float16).contiguous()
            delta_s = delta.to(torch.float16).contiguous()
        else:
            x_min_s = x_min.contiguous()
            delta_s = delta.contiguous()

        return cls(
            codes=codes,
            x_min=x_min_s,
            delta=delta_s,
            orig_shape=orig_shape,
            bits=int(bits),
        )

    def dequantize(self, dtype: torch.dtype) -> torch.Tensor:
        numel = 1
        for s in self.orig_shape:
            numel *= s
        if numel == 0:
            return torch.empty(self.orig_shape, dtype=dtype, device=self.codes.device)
        if self.bits == 3:
            triples = self.codes.view(-1, 3).to(torch.int32)
            packed24 = triples[:, 0] | (triples[:, 1] << 8) | (triples[:, 2] << 16)
            unpacked = torch.stack(
                [(packed24 >> (3 * k)) & 0x7 for k in range(8)], dim=-1
            ).reshape(-1)[:numel]
            c_f = unpacked.view(*self.orig_shape).float()
        else:
            c_f = self.codes.view(*self.orig_shape).float()
        out = self.delta.float() * c_f + self.x_min.float()
        return out.to(dtype=dtype)

    def tensors(self) -> Tuple[torch.Tensor, ...]:
        return (self.codes, self.x_min, self.delta)

    def clone(self) -> "_QuantizedTensor":
        return _QuantizedTensor(
            codes=self.codes.detach().contiguous().clone(),
            x_min=self.x_min.detach().contiguous().clone(),
            delta=self.delta.detach().contiguous().clone(),
            orig_shape=tuple(self.orig_shape),
            bits=int(self.bits),
        )


def _pack_storage(storage: Union[_QuantizedTensor, torch.Tensor]) -> bytes:
    """Pack a cold block K/V storage (`_QuantizedTensor` or `torch.Tensor`)."""
    if isinstance(storage, _QuantizedTensor):
        ndim = len(storage.orig_shape)
        parts: List[bytes] = [struct.pack("<BBB", 1, int(storage.bits), ndim)]
        if ndim > 0:
            parts.append(struct.pack(f"<{ndim}I", *(int(s) for s in storage.orig_shape)))
        parts.append(_pack_tensor(storage.codes))
        parts.append(_pack_tensor(storage.x_min))
        parts.append(_pack_tensor(storage.delta))
        return b"".join(parts)
    return struct.pack("<B", 0) + _pack_tensor(storage)


def _unpack_storage(
    view: memoryview, off: int, device: torch.device
) -> Tuple[Union[_QuantizedTensor, torch.Tensor], int]:
    """Unpack a cold block K/V storage written by `_pack_storage`."""
    if off + 1 > len(view):
        raise ValueError("Truncated storage header")
    (is_quant,) = struct.unpack("<B", view[off : off + 1])
    off += 1
    if is_quant == 1:
        if off + 2 > len(view):
            raise ValueError("Truncated quantized storage header")
        bits, ndim = struct.unpack("<BB", view[off : off + 2])
        off += 2
        if ndim > 0:
            shape_bytes = 4 * ndim
            if off + shape_bytes > len(view):
                raise ValueError("Truncated quantized orig_shape")
            orig_shape = tuple(int(s) for s in struct.unpack(f"<{ndim}I", view[off : off + shape_bytes]))
            off += shape_bytes
        else:
            orig_shape = ()
        codes, off = _unpack_tensor(view, off, device)
        x_min, off = _unpack_tensor(view, off, device)
        delta, off = _unpack_tensor(view, off, device)
        return (
            _QuantizedTensor(
                codes=codes,
                x_min=x_min,
                delta=delta,
                orig_shape=orig_shape,
                bits=int(bits),
            ),
            off,
        )
    if is_quant == 0:
        return _unpack_tensor(view, off, device)
    raise ValueError(f"Unknown storage kind flag: {is_quant}")


@dataclass
class SufficientStats:
    """Additive 5-tuple sufficient statistics mu = (m, S^k, S^v, S^p, S^{k2})."""

    m: int
    s_k: torch.Tensor   # [H_kv, D] float32
    s_v: torch.Tensor   # [H_kv, D] float32
    s_p: float          # scalar sum of token positions (float64/float)
    s_k2: torch.Tensor  # [H_kv, D] float32

    def add(self, other: "SufficientStats") -> "SufficientStats":
        return SufficientStats(
            m=self.m + other.m,
            s_k=self.s_k + other.s_k,
            s_v=self.s_v + other.s_v,
            s_p=self.s_p + other.s_p,
            s_k2=self.s_k2 + other.s_k2,
        )

    def tensors(self) -> Tuple[torch.Tensor, ...]:
        return (self.s_k, self.s_v, self.s_k2)

    def clone(self) -> "SufficientStats":
        return SufficientStats(
            m=int(self.m),
            s_k=self.s_k.detach().contiguous().clone(),
            s_v=self.s_v.detach().contiguous().clone(),
            s_p=float(self.s_p),
            s_k2=self.s_k2.detach().contiguous().clone(),
        )


def _pack_sufficient_stats(mu: SufficientStats) -> bytes:
    return b"".join(
        [
            struct.pack("<Qd", int(mu.m), float(mu.s_p)),
            _pack_tensor(mu.s_k),
            _pack_tensor(mu.s_v),
            _pack_tensor(mu.s_k2),
        ]
    )


def _unpack_sufficient_stats(
    view: memoryview, off: int, device: torch.device
) -> Tuple[SufficientStats, int]:
    if off + 16 > len(view):
        raise ValueError("Truncated SufficientStats header")
    m_val, s_p_val = struct.unpack("<Qd", view[off : off + 16])
    off += 16
    s_k, off = _unpack_tensor(view, off, device)
    s_v, off = _unpack_tensor(view, off, device)
    s_k2, off = _unpack_tensor(view, off, device)
    return SufficientStats(m=int(m_val), s_k=s_k, s_v=s_v, s_p=float(s_p_val), s_k2=s_k2), off


@dataclass
class ColdBlockEntry:
    """One completed cold block b = [S + nB, S + (n+1)B)."""

    block_id: int
    start_pos: int
    mu: SufficientStats
    routing_key: torch.Tensor  # [H_kv, D] float32 (already masked with Pi_B)
    # Either compact quantized (_QuantizedTensor) or full-precision Tensor [H_kv, B, D]
    k_storage: Union[_QuantizedTensor, torch.Tensor]
    v_storage: Union[_QuantizedTensor, torch.Tensor]

    def get_kv(self, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(self.k_storage, _QuantizedTensor):
            k = self.k_storage.dequantize(dtype)
        else:
            k = self.k_storage.to(dtype=dtype)
        if isinstance(self.v_storage, _QuantizedTensor):
            v = self.v_storage.dequantize(dtype)
        else:
            v = self.v_storage.to(dtype=dtype)
        return k, v

    def tensors(self) -> List[torch.Tensor]:
        ts: List[torch.Tensor] = [self.routing_key, *self.mu.tensors()]
        if isinstance(self.k_storage, _QuantizedTensor):
            ts.extend(self.k_storage.tensors())
        else:
            ts.append(self.k_storage)
        if isinstance(self.v_storage, _QuantizedTensor):
            ts.extend(self.v_storage.tensors())
        else:
            ts.append(self.v_storage)
        return ts

    def clone(self) -> "ColdBlockEntry":
        k_copy: Union[_QuantizedTensor, torch.Tensor] = (
            self.k_storage.clone()
            if isinstance(self.k_storage, _QuantizedTensor)
            else self.k_storage.detach().contiguous().clone()
        )
        v_copy: Union[_QuantizedTensor, torch.Tensor] = (
            self.v_storage.clone()
            if isinstance(self.v_storage, _QuantizedTensor)
            else self.v_storage.detach().contiguous().clone()
        )
        return ColdBlockEntry(
            block_id=int(self.block_id),
            start_pos=int(self.start_pos),
            mu=self.mu.clone(),
            routing_key=self.routing_key.detach().contiguous().clone(),
            k_storage=k_copy,
            v_storage=v_copy,
        )


@dataclass
class DyadicNode:
    """Entry in the dyadic carry-chain M_t covering contiguous blocks [start_block, end_block)."""

    level: int
    start_block: int
    end_block: int
    mu: SufficientStats

    def tensors(self) -> Tuple[torch.Tensor, ...]:
        return self.mu.tensors()

    def clone(self) -> "DyadicNode":
        return DyadicNode(
            level=int(self.level),
            start_block=int(self.start_block),
            end_block=int(self.end_block),
            mu=self.mu.clone(),
        )


def _compute_cold_block_count(t_pos: int, sink_tokens: int, block_size: int, hot_blocks: int) -> int:
    """Exact b_t = floor((t - S)_+ / B) + 1 - min(floor((t - S)_+ / B) + 1, W_B)."""
    if t_pos < sink_tokens:
        return 0
    num_blocks = (t_pos - sink_tokens) // block_size + 1
    return num_blocks - min(num_blocks, hot_blocks)


# ---------------------------------------------------------------------------
# 3. DyadicBlockArchive
# ---------------------------------------------------------------------------


class DyadicBlockArchive:
    """Per full-attention layer 2nd-order Dyadic Cumulant + Pi_B Block-Retrieved archive.

    Stores pre-RoPE keys `k_j^(0) = R(-j) k_j` and values `v_j` partitioned into:
      - Full-precision sinks `[0, min(S, t+1))`
      - Cold completed blocks `C_t` with Q_3 K/V, Q_4 Pi_B routing keys, and exact 5-tuple stats
      - Dyadic carry-chain `M_t` (`|M_t| <= floor(log_2(s_t - S)) + 1`)
      - Full-precision hot sliding window `[s_t, t]` of length `<= W_B * B`
    """

    def __init__(
        self,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        config: Optional[DyadicAttentionConfig] = None,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
    ) -> None:
        if num_heads < 1 or num_kv_heads < 1 or num_heads % num_kv_heads != 0:
            raise ValueError(
                f"Invalid GQA head counts: num_heads={num_heads}, num_kv_heads={num_kv_heads}"
            )
        if head_dim < 2 or head_dim % 2 != 0:
            raise ValueError(f"head_dim must be positive and even, got {head_dim}")

        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.n_rep = self.num_heads // self.num_kv_heads
        self.head_dim = int(head_dim)
        self.config = config or DyadicAttentionConfig()
        self.dtype = dtype
        self.device = device or torch.device("cpu")

        self.pi_b_mask: torch.Tensor = low_freq_subspace_mask(
            self.head_dim,
            self.config.block_size,
            theta=self.config.rope_theta,
            device=self.device,
        )  # [D] bool
        self._pi_b_float: torch.Tensor = self.pi_b_mask.to(dtype=torch.float32)

        # Full-precision sinks: [H_kv, <=S, D]
        self._sink_k: torch.Tensor = torch.empty(
            (self.num_kv_heads, 0, self.head_dim), dtype=self.dtype, device=self.device
        )
        self._sink_v: torch.Tensor = torch.empty(
            (self.num_kv_heads, 0, self.head_dim), dtype=self.dtype, device=self.device
        )

        # Full-precision hot window [s_t, t]: [H_kv, <=W_B*B, D]
        self._hot_k: torch.Tensor = torch.empty(
            (self.num_kv_heads, 0, self.head_dim), dtype=self.dtype, device=self.device
        )
        self._hot_v: torch.Tensor = torch.empty(
            (self.num_kv_heads, 0, self.head_dim), dtype=self.dtype, device=self.device
        )

        # Cold completed blocks C_t and dyadic carry-chain M_t
        self._cold_blocks: List[ColdBlockEntry] = []
        self._evicted_cold_blocks: int = 0
        self._dyadic_stack: List[DyadicNode] = []
        self._cache_version: int = -1
        self._routing_keys_cache: Optional[torch.Tensor] = None
        self._cold_mu_m: Optional[torch.Tensor] = None
        self._cold_mu_sp: Optional[torch.Tensor] = None
        self._cold_mu_sk: Optional[torch.Tensor] = None
        self._cold_mu_sv: Optional[torch.Tensor] = None
        self._cold_mu_sk2: Optional[torch.Tensor] = None
        self._dyadic_start: Optional[torch.Tensor] = None
        self._dyadic_end: Optional[torch.Tensor] = None
        self._dyadic_m: Optional[torch.Tensor] = None
        self._dyadic_sp: Optional[torch.Tensor] = None
        self._dyadic_sk: Optional[torch.Tensor] = None
        self._dyadic_sv: Optional[torch.Tensor] = None
        self._dyadic_sk2: Optional[torch.Tensor] = None

        self.total_tokens_seen: int = 0

    @property
    def num_cold_blocks(self) -> int:
        return self._evicted_cold_blocks + len(self._cold_blocks)

    @property
    def dyadic_stack(self) -> List[DyadicNode]:
        return self._dyadic_stack

    @property
    def s_t(self) -> int:
        return self.config.sink_tokens + self.num_cold_blocks * self.config.block_size

    def _make_sufficient_stats(
        self,
        start_pos: int,
        k_block: torch.Tensor,  # [H_kv, B, D] pre-RoPE
        v_block: torch.Tensor,  # [H_kv, B, D]
    ) -> SufficientStats:
        B = int(k_block.shape[1])
        k_f = k_block.float()
        v_f = v_block.float()

        # Exact additive 5-tuple sufficient statistics mu_b
        s_k = k_f.sum(dim=1)                  # [H_kv, D]
        s_v = v_f.sum(dim=1)                  # [H_kv, D]
        s_k2 = (k_f * k_f).sum(dim=1)         # [H_kv, D]
        # Sum of integer positions [start_pos, start_pos + B - 1]
        s_p = float(B * start_pos + (B * (B - 1)) // 2)
        return SufficientStats(m=B, s_k=s_k, s_v=s_v, s_p=s_p, s_k2=s_k2)

    def _make_cold_block(
        self,
        block_id: int,
        start_pos: int,
        k_block: torch.Tensor,  # [H_kv, B, D] pre-RoPE
        v_block: torch.Tensor,  # [H_kv, B, D]
    ) -> ColdBlockEntry:
        mu = self._make_sufficient_stats(start_pos, k_block, v_block)
        k_f = k_block.float()

        # Low-frequency routing key: Pi_B Q_4(mean(||u_j||) * mean(u_j / ||u_j||))
        u = k_f * self._pi_b_float.view(1, 1, -1)  # [H_kv, B, D]
        u_norm = u.norm(dim=-1, keepdim=True)      # [H_kv, B, 1]
        u_hat = u / u_norm.clamp(min=1e-12)        # [H_kv, B, D]
        mean_norm = u_norm.mean(dim=1)             # [H_kv, 1]
        mean_dir = u_hat.mean(dim=1)               # [H_kv, D]
        raw_centroid = mean_norm * mean_dir        # [H_kv, D]

        if self.config.use_quantized_cold:
            routing_key = uniform_quantize(raw_centroid, bits=4) * self._pi_b_float.view(1, -1)
            k_storage: Union[_QuantizedTensor, torch.Tensor] = _QuantizedTensor.quantize(k_block, bits=3)
            v_storage: Union[_QuantizedTensor, torch.Tensor] = _QuantizedTensor.quantize(v_block, bits=3)
        else:
            routing_key = raw_centroid * self._pi_b_float.view(1, -1)
            k_storage = k_block.detach().contiguous().clone()
            v_storage = v_block.detach().contiguous().clone()

        return ColdBlockEntry(
            block_id=block_id,
            start_pos=start_pos,
            mu=mu,
            routing_key=routing_key.contiguous(),
            k_storage=k_storage,
            v_storage=v_storage,
        )

    def _push_dyadic(self, block_id: int, mu_b: SufficientStats) -> None:
        """Push (0, [block_id], mu_b) and merge equal-level pairs in carry-chain M_t."""
        node = DyadicNode(
            level=0,
            start_block=block_id,
            end_block=block_id + 1,
            mu=mu_b,
        )
        self._dyadic_stack.append(node)
        while (
            len(self._dyadic_stack) >= 2
            and self._dyadic_stack[-1].level == self._dyadic_stack[-2].level
        ):
            right = self._dyadic_stack.pop()
            left = self._dyadic_stack.pop()
            merged = DyadicNode(
                level=left.level + 1,
                start_block=left.start_block,
                end_block=right.end_block,
                mu=left.mu.add(right.mu),
            )
            self._dyadic_stack.append(merged)

    @torch.no_grad()
    def append(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        is_pre_rope: bool = True,
    ) -> None:
        """Append streaming tokens `k, v` (`[H_kv, T, D]` or `[1, H_kv, T, D]`).

        If `is_pre_rope=False`, RoPE is inverted via `R(-j) k_j` using each
        token's exact stream position `j`.
        """
        if k.ndim == 4:
            if k.shape[0] != 1 or v.shape[0] != 1:
                raise ValueError(
                    f"DyadicBlockArchive.append supports batch size 1, got k={tuple(k.shape)}"
                )
            k = k.squeeze(0)
            v = v.squeeze(0)
        if k.ndim != 3 or v.ndim != 3:
            raise ValueError(f"Expected 3D [H_kv, T, D] or 4D [1, H_kv, T, D], got {tuple(k.shape)}")
        if k.shape[0] != self.num_kv_heads or v.shape[0] != self.num_kv_heads:
            raise ValueError(
                f"Expected {self.num_kv_heads} KV heads, got k={k.shape[0]}, v={v.shape[0]}"
            )
        if k.shape[1] != v.shape[1] or k.shape[2] != self.head_dim or v.shape[2] != self.head_dim:
            raise ValueError(f"Shape mismatch: k={tuple(k.shape)}, v={tuple(v.shape)}")

        t_new = int(k.shape[1])
        if t_new == 0:
            return

        k = k.to(device=self.device, dtype=self.dtype)
        v = v.to(device=self.device, dtype=self.dtype)

        start_pos = self.total_tokens_seen
        if not is_pre_rope:
            pos = torch.arange(start_pos, start_pos + t_new, device=self.device, dtype=torch.float32)
            k = apply_rope_delta(k, -pos, theta=self.config.rope_theta)

        S = self.config.sink_tokens
        B = self.config.block_size
        W_B = self.config.hot_blocks
        max_cold = self.config.max_cold_blocks

        # Fill sinks first
        sink_cur = int(self._sink_k.shape[1])
        consumed = 0
        if sink_cur < S:
            take = min(S - sink_cur, t_new)
            self._sink_k = torch.cat([self._sink_k, k[:, :take, :]], dim=1).contiguous()
            self._sink_v = torch.cat([self._sink_v, v[:, :take, :]], dim=1).contiguous()
            consumed = take

        # Remaining tokens enter the hot window
        if consumed < t_new:
            self._hot_k = torch.cat([self._hot_k, k[:, consumed:, :]], dim=1).contiguous()
            self._hot_v = torch.cat([self._hot_v, v[:, consumed:, :]], dim=1).contiguous()

        self.total_tokens_seen += t_new
        t_latest = self.total_tokens_seen - 1

        # Evict completed blocks that left the hot window [s_t, t]
        target_cold = _compute_cold_block_count(t_latest, S, B, W_B)
        while self.num_cold_blocks < target_cold:
            block_id = self.num_cold_blocks
            block_start = S + block_id * B
            k_blk = self._hot_k[:, :B, :].contiguous()
            v_blk = self._hot_v[:, :B, :].contiguous()
            self._hot_k = self._hot_k[:, B:, :].contiguous()
            self._hot_v = self._hot_v[:, B:, :].contiguous()

            if max_cold == 0:
                mu = self._make_sufficient_stats(block_start, k_blk, v_blk)
                self._push_dyadic(block_id, mu)
                self._evicted_cold_blocks += 1
            else:
                entry = self._make_cold_block(block_id, block_start, k_blk, v_blk)
                self._cold_blocks.append(entry)
                self._push_dyadic(block_id, entry.mu)
                if max_cold is not None:
                    while len(self._cold_blocks) > max_cold:
                        self._cold_blocks.pop(0)
                        self._evicted_cold_blocks += 1

    def _select_top_k_blocks(
        self,
        q_single: torch.Tensor,  # [H_q, D] pre-RoPE
    ) -> List[List[int]]:
        """GQA-aware top-k block routing per KV head, returning sorted global block IDs."""
        retained_cold = len(self._cold_blocks)
        k_top = min(self.config.top_k_blocks, retained_cold)
        if k_top == 0:
            return [[] for _ in range(self.num_kv_heads)]

        # Stack routing keys: [retained_cold, H_kv, D] -> [H_kv, retained_cold, D]
        r_keys = torch.stack([blk.routing_key for blk in self._cold_blocks], dim=1)  # [H_kv, M, D]
        q_grouped = q_single.float().view(self.num_kv_heads, self.n_rep, self.head_dim)
        # scores: [H_kv, n_rep, M] -> max over query group -> [H_kv, M]
        scores = torch.einsum("hgd,hmd->hgm", q_grouped, r_keys).amax(dim=1)

        _, top_idx = torch.topk(scores, k=k_top, dim=-1, largest=True, sorted=False)
        top_idx_sorted, _ = torch.sort(top_idx, dim=-1)
        global_idx = top_idx_sorted + self._evicted_cold_blocks
        return [global_idx[h].tolist() for h in range(self.num_kv_heads)]

    def _subtract_dyadic_for_head(
        self,
        kv_head: int,
        retrieved_ids: Sequence[int],
    ) -> List[Tuple[int, torch.Tensor, torch.Tensor, float, torch.Tensor]]:
        """Compute exact M_t (-) U_t for one KV head.

        Returns list of `(m_rem, s_k_rem [D], s_v_rem [D], s_p_rem, s_k2_rem [D])`
        for all surviving nodes with `m_rem > 0`.
        """
        if not self._dyadic_stack:
            return []
        lo = self._evicted_cold_blocks
        hi = self.num_cold_blocks
        ret_set = {int(b) for b in retrieved_ids if lo <= int(b) < hi}
        surviving: List[Tuple[int, torch.Tensor, torch.Tensor, float, torch.Tensor]] = []
        for node in self._dyadic_stack:
            m_rem = node.mu.m
            s_k_rem = node.mu.s_k[kv_head]
            s_v_rem = node.mu.s_v[kv_head]
            s_p_rem = node.mu.s_p
            s_k2_rem = node.mu.s_k2[kv_head]

            sub_ids = [b for b in ret_set if node.start_block <= b < node.end_block]
            if sub_ids:
                s_k_rem = s_k_rem.clone()
                s_v_rem = s_v_rem.clone()
                s_k2_rem = s_k2_rem.clone()
                for b_id in sub_ids:
                    mu_b = self._cold_blocks[b_id - lo].mu
                    m_rem -= mu_b.m
                    s_k_rem = s_k_rem - mu_b.s_k[kv_head]
                    s_v_rem = s_v_rem - mu_b.s_v[kv_head]
                    s_p_rem -= mu_b.s_p
                    s_k2_rem = s_k2_rem - mu_b.s_k2[kv_head]

            if m_rem > 0:
                surviving.append((m_rem, s_k_rem, s_v_rem, s_p_rem, s_k2_rem))
        return surviving

    def _attend_single_step(
        self,
        q_single: torch.Tensor,  # [H_q, D] pre-RoPE
        t_pos: int,
        extra_k: Optional[torch.Tensor] = None,  # [H_kv, E, D] pre-RoPE (for non-mutating query KV)
        extra_v: Optional[torch.Tensor] = None,  # [H_kv, E, D]
        extra_start_pos: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Attend one pre-RoPE query `[H_q, D]` at position `t_pos`."""
        S = self.config.sink_tokens
        B = self.config.block_size
        W_B = self.config.hot_blocks
        k_cfg = self.config.top_k_blocks
        theta = self.config.rope_theta
        scale = 1.0 / math.sqrt(float(self.head_dim))
        inv_2d = 1.0 / (2.0 * float(self.head_dim))

        # Sinks causal slice (positions [0, min(sink_len, t_pos + 1)))
        sink_len = int(self._sink_k.shape[1])
        valid_sink_len = min(sink_len, max(0, t_pos + 1))

        # Hot causal slice (positions starting at s_t)
        s_t = self.s_t
        hot_len = int(self._hot_k.shape[1])
        if t_pos < s_t:
            valid_hot_len = 0
        else:
            valid_hot_len = min(hot_len, t_pos - s_t + 1)

        # Extra causal query KV (if any)
        extra_len = 0
        if extra_k is not None and extra_v is not None and extra_start_pos is not None:
            extra_len = int(extra_k.shape[1])

        if valid_sink_len == 0 and valid_hot_len == 0 and self.num_cold_blocks == 0 and extra_len == 0:
            zeros = torch.zeros_like(q_single)
            return zeros, {
                "t_pos": t_pos,
                "s_t": s_t,
                "num_cold_blocks": 0,
                "retrieved_blocks": [[] for _ in range(self.num_kv_heads)],
                "dyadic_node_count": 0,
                "remaining_dyadic_nodes_per_head": [0 for _ in range(self.num_kv_heads)],
                "max_virtual_pos": 0,
                "virtual_pos_bound": S + (k_cfg + W_B) * B,
            }

        retrieved_per_head = self._select_top_k_blocks(q_single)
        remaining_nodes_per_head: List[int] = []
        max_vpos = 0
        lo = self._evicted_cold_blocks

        out_heads = torch.empty_like(q_single)

        for h in range(self.num_kv_heads):
            q_group = q_single[h * self.n_rep : (h + 1) * self.n_rep]  # [n_rep, D]
            ret_ids = retrieved_per_head[h]
            num_ret = len(ret_ids)

            # Virtual position of query t_pos
            if t_pos < S:
                q_vpos = float(t_pos)
            else:
                q_vpos = float(S + num_ret * B + (t_pos - s_t))
            max_vpos = max(max_vpos, int(q_vpos))

            # Collect exact keys, values, and virtual positions for H_t U U_t
            k_parts: List[torch.Tensor] = []
            v_parts: List[torch.Tensor] = []
            p_parts: List[torch.Tensor] = []

            if valid_sink_len > 0:
                k_parts.append(self._sink_k[h, :valid_sink_len, :])
                v_parts.append(self._sink_v[h, :valid_sink_len, :])
                p_parts.append(
                    torch.arange(0, valid_sink_len, device=self.device, dtype=torch.float32)
                )

            for r, b_id in enumerate(ret_ids):
                kb, vb = self._cold_blocks[b_id - lo].get_kv(self.dtype)
                k_parts.append(kb[h])
                v_parts.append(vb[h])
                p_parts.append(
                    torch.arange(
                        S + r * B,
                        S + (r + 1) * B,
                        device=self.device,
                        dtype=torch.float32,
                    )
                )

            if valid_hot_len > 0:
                k_parts.append(self._hot_k[h, :valid_hot_len, :])
                v_parts.append(self._hot_v[h, :valid_hot_len, :])
                hot_vstart = S + num_ret * B
                p_parts.append(
                    torch.arange(
                        hot_vstart,
                        hot_vstart + valid_hot_len,
                        device=self.device,
                        dtype=torch.float32,
                    )
                )

            if extra_len > 0 and extra_k is not None and extra_v is not None and extra_start_pos is not None:
                k_parts.append(extra_k[h])
                v_parts.append(extra_v[h])
                if extra_start_pos < S:
                    # Still filling within or crossing sink boundary
                    extra_pos = torch.arange(
                        extra_start_pos,
                        extra_start_pos + extra_len,
                        device=self.device,
                        dtype=torch.float32,
                    )
                else:
                    extra_vstart = S + num_ret * B + (extra_start_pos - s_t)
                    extra_pos = torch.arange(
                        extra_vstart,
                        extra_vstart + extra_len,
                        device=self.device,
                        dtype=torch.float32,
                    )
                p_parts.append(extra_pos)

            logit_parts: List[torch.Tensor] = []  # each [n_rep, N_part] float32
            val_parts: List[torch.Tensor] = []    # each [N_part, D] float32

            if k_parts:
                k_exact = torch.cat(k_parts, dim=0)     # [N_exact, D]
                v_exact = torch.cat(v_parts, dim=0)     # [N_exact, D]
                p_exact = torch.cat(p_parts, dim=0)     # [N_exact]

                q_rot = apply_rope_delta(q_group, q_vpos, theta=theta).float()      # [n_rep, D]
                k_rot = apply_rope_delta(k_exact, p_exact, theta=theta).float()     # [N_exact, D]
                exact_logits = torch.matmul(q_rot, k_rot.transpose(0, 1)) * scale   # [n_rep, N_exact]
                logit_parts.append(exact_logits)
                val_parts.append(v_exact.float())

            # Merged dyadic clusters M_t (-) U_t
            surviving = self._subtract_dyadic_for_head(h, ret_ids)
            remaining_nodes_per_head.append(len(surviving))

            if surviving:
                num_m = len(surviving)
                m_counts = torch.tensor(
                    [float(item[0]) for item in surviving], device=self.device, dtype=torch.float32
                )  # [M_rem]
                p_means = torch.tensor(
                    [item[3] / float(item[0]) for item in surviving],
                    device=self.device,
                    dtype=torch.float32,
                )  # [M_rem]
                s_k_mat = torch.stack([item[1] for item in surviving], dim=0)   # [M_rem, D]
                s_v_mat = torch.stack([item[2] for item in surviving], dim=0)   # [M_rem, D]
                s_k2_mat = torch.stack([item[4] for item in surviving], dim=0)  # [M_rem, D]

                inv_m = (1.0 / m_counts).unsqueeze(-1)  # [M_rem, 1]
                k_bar = s_k_mat * inv_m                 # [M_rem, D]
                v_bar = s_v_mat * inv_m                 # [M_rem, D]
                var_k = (s_k2_mat * inv_m - k_bar * k_bar).clamp(min=0.0)  # [M_rem, D]

                # Relative-rotated queries: q_tilde_{t,b} = R(t - p_bar_b) q_t^(0)
                delta_pos = float(t_pos) - p_means  # [M_rem]
                # Expand q_group: [n_rep, 1, D] -> [n_rep, M_rem, D]
                q_exp = q_group.float().unsqueeze(1).expand(self.n_rep, num_m, self.head_dim)
                q_tilde = apply_rope_delta(q_exp, delta_pos.unsqueeze(0), theta=theta)  # [n_rep, M_rem, D]

                merged_logits = (q_tilde * k_bar.unsqueeze(0)).sum(dim=-1) * scale  # [n_rep, M_rem]
                merged_logits = merged_logits + torch.log(m_counts).unsqueeze(0)

                if self.config.enable_cumulant_delta:
                    # Delta_b = (1 / 2d) * q_tilde^T diag(var_k)_+ q_tilde
                    delta_b = ((q_tilde * q_tilde) * var_k.unsqueeze(0)).sum(dim=-1) * inv_2d
                    cap = self.config.cumulant_delta_max
                    if cap is not None:
                        delta_b = float(cap) * torch.tanh(delta_b / float(cap))
                    merged_logits = merged_logits + delta_b

                logit_parts.append(merged_logits)
                val_parts.append(v_bar)

            all_logits = torch.cat(logit_parts, dim=-1)  # [n_rep, N_total]
            all_vals = torch.cat(val_parts, dim=0)       # [N_total, D]
            attn_weights = F.softmax(all_logits, dim=-1)
            out_g = torch.matmul(attn_weights, all_vals)  # [n_rep, D]
            out_heads[h * self.n_rep : (h + 1) * self.n_rep] = out_g.to(dtype=q_single.dtype)

        info: Dict[str, Any] = {
            "t_pos": t_pos,
            "s_t": s_t,
            "num_cold_blocks": self.num_cold_blocks,
            "retrieved_blocks": retrieved_per_head,
            "dyadic_node_count": len(self._dyadic_stack),
            "remaining_dyadic_nodes_per_head": remaining_nodes_per_head,
            "max_virtual_pos": max_vpos,
            "virtual_pos_bound": S + (k_cfg + W_B) * B,
        }
        return out_heads, info

    def _sync_caches(self) -> None:
        """Lazily build stacked routing & dyadic tensors whenever cold blocks change."""
        total_cold = self.num_cold_blocks
        if self._cache_version == total_cold:
            return
        self._cache_version = total_cold
        retained_cold = len(self._cold_blocks)
        if retained_cold == 0:
            self._routing_keys_cache = None
            self._cold_mu_m = None
            self._cold_mu_sp = None
            self._cold_mu_sk = None
            self._cold_mu_sv = None
            self._cold_mu_sk2 = None
        else:
            self._routing_keys_cache = torch.stack(
                [blk.routing_key for blk in self._cold_blocks], dim=1
            ).contiguous()  # [H_kv, M_ret, D]
            self._cold_mu_m = torch.tensor(
                [float(blk.mu.m) for blk in self._cold_blocks], device=self.device, dtype=torch.float32
            )  # [M_ret]
            self._cold_mu_sp = torch.tensor(
                [float(blk.mu.s_p) for blk in self._cold_blocks], device=self.device, dtype=torch.float32
            )  # [M_ret]
            self._cold_mu_sk = torch.stack(
                [blk.mu.s_k for blk in self._cold_blocks], dim=0
            ).contiguous()  # [M_ret, H_kv, D]
            self._cold_mu_sv = torch.stack(
                [blk.mu.s_v for blk in self._cold_blocks], dim=0
            ).contiguous()  # [M_ret, H_kv, D]
            self._cold_mu_sk2 = torch.stack(
                [blk.mu.s_k2 for blk in self._cold_blocks], dim=0
            ).contiguous()  # [M_ret, H_kv, D]

        if self._dyadic_stack:
            self._dyadic_start = torch.tensor(
                [n.start_block for n in self._dyadic_stack], device=self.device, dtype=torch.long
            )
            self._dyadic_end = torch.tensor(
                [n.end_block for n in self._dyadic_stack], device=self.device, dtype=torch.long
            )
            self._dyadic_m = torch.tensor(
                [float(n.mu.m) for n in self._dyadic_stack], device=self.device, dtype=torch.float32
            )
            self._dyadic_sp = torch.tensor(
                [float(n.mu.s_p) for n in self._dyadic_stack], device=self.device, dtype=torch.float32
            )
            self._dyadic_sk = torch.stack(
                [n.mu.s_k for n in self._dyadic_stack], dim=0
            ).contiguous()  # [D_n, H_kv, D]
            self._dyadic_sv = torch.stack(
                [n.mu.s_v for n in self._dyadic_stack], dim=0
            ).contiguous()
            self._dyadic_sk2 = torch.stack(
                [n.mu.s_k2 for n in self._dyadic_stack], dim=0
            ).contiguous()
        else:
            self._dyadic_start = None
            self._dyadic_end = None
            self._dyadic_m = None
            self._dyadic_sp = None
            self._dyadic_sk = None
            self._dyadic_sv = None
            self._dyadic_sk2 = None

    def _attend_batched_core(
        self,
        q_dev: torch.Tensor,  # [B_b, H_q, T_q, D] pre-RoPE
        t_pos_start: int,
        extra_k: Optional[torch.Tensor] = None,  # [B_b, H_kv, N_e, D] pre-RoPE
        extra_v: Optional[torch.Tensor] = None,  # [B_b, H_kv, N_e, D]
        extra_start_pos: Optional[int] = None,
        return_info: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """100% vectorized batched attention across `[B_b, H_kv, n_rep, T_q]` with zero Python token loops."""
        bsz, h_q, t_q, d = q_dev.shape
        h_kv = self.num_kv_heads
        n_rep = self.n_rep
        S = self.config.sink_tokens
        B = self.config.block_size
        W_B = self.config.hot_blocks
        k_cfg = self.config.top_k_blocks
        theta = self.config.rope_theta
        scale = 1.0 / math.sqrt(float(d))
        inv_2d = 1.0 / (2.0 * float(d))

        s_t = self.s_t
        total_cold = self.num_cold_blocks
        retained_cold = len(self._cold_blocks)
        k_top = min(k_cfg, retained_cold)
        sink_len = int(self._sink_k.shape[1])
        hot_len = int(self._hot_k.shape[1])
        extra_len = int(extra_k.shape[2]) if (extra_k is not None and extra_v is not None and extra_start_pos is not None) else 0

        if sink_len == 0 and hot_len == 0 and total_cold == 0 and extra_len == 0:
            info = {
                "t_pos": t_pos_start + max(0, t_q - 1),
                "s_t": s_t,
                "num_cold_blocks": 0,
                "retrieved_blocks": [[] for _ in range(h_kv)],
                "dyadic_node_count": 0,
                "remaining_dyadic_nodes_per_head": [0 for _ in range(h_kv)],
                "max_virtual_pos": 0,
                "virtual_pos_bound": S + (k_cfg + W_B) * B,
            }
            return torch.zeros_like(q_dev), info

        t_positions = torch.arange(t_pos_start, t_pos_start + t_q, device=self.device, dtype=torch.float32)  # [T_q]
        q_vpos = torch.where(
            t_positions < float(S),
            t_positions,
            float(S + k_top * B) + (t_positions - float(s_t)),
        )  # [T_q]

        q_f = q_dev.float()
        q_rot = apply_rope_delta(q_f, q_vpos, theta=theta).view(bsz, h_kv, n_rep, t_q, d)
        q_grouped = q_f.view(bsz, h_kv, n_rep, t_q, d)

        # 1. Shared exact term: [sink | hot | extra_q]
        k_sh_parts: List[torch.Tensor] = []
        v_sh_parts: List[torch.Tensor] = []
        orig_pos_parts: List[torch.Tensor] = []
        vpos_parts: List[torch.Tensor] = []

        if sink_len > 0:
            k_sh_parts.append(self._sink_k.unsqueeze(0).expand(bsz, -1, -1, -1))
            v_sh_parts.append(self._sink_v.unsqueeze(0).expand(bsz, -1, -1, -1))
            p_s = torch.arange(0, sink_len, device=self.device, dtype=torch.float32)
            orig_pos_parts.append(p_s)
            vpos_parts.append(p_s)

        if hot_len > 0:
            k_sh_parts.append(self._hot_k.unsqueeze(0).expand(bsz, -1, -1, -1))
            v_sh_parts.append(self._hot_v.unsqueeze(0).expand(bsz, -1, -1, -1))
            orig_pos_parts.append(torch.arange(s_t, s_t + hot_len, device=self.device, dtype=torch.float32))
            hot_vstart = S + k_top * B
            vpos_parts.append(torch.arange(hot_vstart, hot_vstart + hot_len, device=self.device, dtype=torch.float32))

        if extra_len > 0 and extra_k is not None and extra_v is not None and extra_start_pos is not None:
            k_sh_parts.append(extra_k)
            v_sh_parts.append(extra_v)
            orig_pos_parts.append(
                torch.arange(extra_start_pos, extra_start_pos + extra_len, device=self.device, dtype=torch.float32)
            )
            if extra_start_pos < S:
                ex_vstart = extra_start_pos
            else:
                ex_vstart = S + k_top * B + (extra_start_pos - s_t)
            vpos_parts.append(
                torch.arange(ex_vstart, ex_vstart + extra_len, device=self.device, dtype=torch.float32)
            )

        logit_parts: List[torch.Tensor] = []
        n_sh = 0
        v_sh: Optional[torch.Tensor] = None
        if k_sh_parts:
            k_sh = torch.cat(k_sh_parts, dim=2)  # [B_b, H_kv, N_sh, D]
            v_sh = torch.cat(v_sh_parts, dim=2).float()
            orig_pos_sh = torch.cat(orig_pos_parts, dim=0)  # [N_sh]
            vpos_sh = torch.cat(vpos_parts, dim=0)          # [N_sh]
            n_sh = int(k_sh.shape[2])

            k_sh_rot = apply_rope_delta(k_sh.float(), vpos_sh, theta=theta)  # [B_b, H_kv, N_sh, D]
            sh_logits = torch.einsum("bhgtd,bhnd->bhgtn", q_rot, k_sh_rot) * scale  # [B_b, H_kv, n_rep, T_q, N_sh]
            causal_mask = orig_pos_sh.view(1, 1, 1, 1, n_sh) > t_positions.view(1, 1, 1, t_q, 1)
            sh_logits = sh_logits.masked_fill(causal_mask, float("-inf"))
            logit_parts.append(sh_logits)

        # 2. Retrieved cold blocks U_t + Dyadic carry-chain subtraction M_t (-) U_t
        n_ret = 0
        v_ret: Optional[torch.Tensor] = None
        n_merged = 0
        v_bar: Optional[torch.Tensor] = None
        top_idx: Optional[torch.Tensor] = None
        top_global_idx: Optional[torch.Tensor] = None
        m_rem: Optional[torch.Tensor] = None

        if total_cold > 0:
            self._sync_caches()
            h_idx = torch.arange(h_kv, device=self.device).view(1, h_kv, 1, 1)

            if k_top > 0:
                assert self._routing_keys_cache is not None
                # Batched GQA-aware routing: [B_b, H_kv, T_q, M_ret]
                r_scores = torch.einsum("bhgtd,hmd->bhgtm", q_grouped, self._routing_keys_cache).amax(dim=2)
                top_raw = torch.topk(r_scores, k=k_top, dim=-1, largest=True, sorted=False).indices
                top_idx = torch.sort(top_raw, dim=-1).values  # [B_b, H_kv, T_q, k_top] (local indices)
                top_global_idx = top_idx + self._evicted_cold_blocks  # global block IDs

                # Dequantize ONLY unique selected cold blocks!
                uniq_ids, inv_idx = torch.unique(top_idx, return_inverse=True)
                uniq_k_list: List[torch.Tensor] = []
                uniq_v_list: List[torch.Tensor] = []
                for bid in uniq_ids.tolist():
                    kb, vb = self._cold_blocks[int(bid)].get_kv(self.dtype)
                    uniq_k_list.append(kb)
                    uniq_v_list.append(vb)
                uniq_k = torch.stack(uniq_k_list, dim=0)  # [U, H_kv, B, D]
                uniq_v = torch.stack(uniq_v_list, dim=0)  # [U, H_kv, B, D]

                k_ret = uniq_k[inv_idx, h_idx].reshape(bsz, h_kv, t_q, k_top * B, d)
                v_ret = uniq_v[inv_idx, h_idx].reshape(bsz, h_kv, t_q, k_top * B, d).float()
                n_ret = k_top * B

                p_ret = torch.arange(S, S + n_ret, device=self.device, dtype=torch.float32)  # [k_top * B]
                k_ret_rot = apply_rope_delta(k_ret.float(), p_ret, theta=theta)
                ret_logits = torch.einsum("bhgtd,bhtnd->bhgtn", q_rot, k_ret_rot) * scale
                logit_parts.append(ret_logits)

            if self._dyadic_stack:
                assert (
                    self._dyadic_start is not None
                    and self._dyadic_end is not None
                    and self._dyadic_m is not None
                    and self._dyadic_sp is not None
                    and self._dyadic_sk is not None
                    and self._dyadic_sv is not None
                    and self._dyadic_sk2 is not None
                )
                d_n = len(self._dyadic_stack)
                n_merged = d_n

                m_base = self._dyadic_m.view(1, 1, 1, d_n).expand(bsz, h_kv, t_q, d_n)
                sp_base = self._dyadic_sp.view(1, 1, 1, d_n).expand(bsz, h_kv, t_q, d_n)
                sk_base = self._dyadic_sk.transpose(0, 1).view(1, h_kv, 1, d_n, d).expand(bsz, h_kv, t_q, d_n, d)
                sv_base = self._dyadic_sv.transpose(0, 1).view(1, h_kv, 1, d_n, d).expand(bsz, h_kv, t_q, d_n, d)
                sk2_base = self._dyadic_sk2.transpose(0, 1).view(1, h_kv, 1, d_n, d).expand(bsz, h_kv, t_q, d_n, d)

                if k_top > 0 and top_idx is not None and top_global_idx is not None:
                    assert (
                        self._cold_mu_m is not None
                        and self._cold_mu_sp is not None
                        and self._cold_mu_sk is not None
                        and self._cold_mu_sv is not None
                        and self._cold_mu_sk2 is not None
                    )
                    in_node = (
                        (top_global_idx.unsqueeze(-2) >= self._dyadic_start.view(1, 1, 1, d_n, 1))
                        & (top_global_idx.unsqueeze(-2) < self._dyadic_end.view(1, 1, 1, d_n, 1))
                    ).float()  # [B_b, H_kv, T_q, D_n, k_top]

                    ret_m = self._cold_mu_m[top_idx]
                    ret_sp = self._cold_mu_sp[top_idx]
                    ret_sk = self._cold_mu_sk[top_idx, h_idx]
                    ret_sv = self._cold_mu_sv[top_idx, h_idx]
                    ret_sk2 = self._cold_mu_sk2[top_idx, h_idx]

                    m_rem = m_base - torch.einsum("bhtdk,bhtk->bhtd", in_node, ret_m)
                    sp_rem = sp_base - torch.einsum("bhtdk,bhtk->bhtd", in_node, ret_sp)
                    sk_rem = sk_base - torch.einsum("bhtdk,bhtkc->bhtdc", in_node, ret_sk)
                    sv_rem = sv_base - torch.einsum("bhtdk,bhtkc->bhtdc", in_node, ret_sv)
                    sk2_rem = sk2_base - torch.einsum("bhtdk,bhtkc->bhtdc", in_node, ret_sk2)
                else:
                    m_rem, sp_rem, sk_rem, sv_rem, sk2_rem = m_base, sp_base, sk_base, sv_base, sk2_base

                inv_m = 1.0 / m_rem.clamp(min=1.0)
                k_bar = sk_rem * inv_m.unsqueeze(-1)
                v_bar = sv_rem * inv_m.unsqueeze(-1)
                p_bar = sp_rem * inv_m
                var_k = (sk2_rem * inv_m.unsqueeze(-1) - k_bar * k_bar).clamp(min=0.0)

                delta_pos = t_positions.view(1, 1, t_q, 1) - p_bar  # [B_b, H_kv, T_q, D_n]
                q_exp = q_grouped.unsqueeze(4).expand(bsz, h_kv, n_rep, t_q, d_n, d)
                q_tilde = apply_rope_delta(q_exp, delta_pos.unsqueeze(2), theta=theta)

                merged_logits = (q_tilde * k_bar.unsqueeze(2)).sum(dim=-1) * scale
                merged_logits = merged_logits + torch.log(m_rem.clamp(min=1.0)).unsqueeze(2)
                if self.config.enable_cumulant_delta:
                    delta_b = ((q_tilde * q_tilde) * var_k.unsqueeze(2)).sum(dim=-1) * inv_2d
                    cap = self.config.cumulant_delta_max
                    if cap is not None:
                        delta_b = float(cap) * torch.tanh(delta_b / float(cap))
                    merged_logits = merged_logits + delta_b
                merged_logits = merged_logits.masked_fill((m_rem <= 0.5).unsqueeze(2), float("-inf"))
                logit_parts.append(merged_logits)

        # 3. Single numerically stable softmax combining all terms
        all_logits = torch.cat(logit_parts, dim=-1)  # [B_b, H_kv, n_rep, T_q, N_tot]
        attn_w = F.softmax(all_logits, dim=-1)
        attn_w = torch.nan_to_num(attn_w, nan=0.0)

        out_g = torch.zeros((bsz, h_kv, n_rep, t_q, d), device=self.device, dtype=torch.float32)
        cursor = 0
        if n_sh > 0 and v_sh is not None:
            w_sh = attn_w[..., cursor : cursor + n_sh]
            out_g = out_g + torch.einsum("bhgtn,bhnd->bhgtd", w_sh, v_sh)
            cursor += n_sh
        if n_ret > 0 and v_ret is not None:
            w_ret = attn_w[..., cursor : cursor + n_ret]
            out_g = out_g + torch.einsum("bhgtn,bhtnd->bhgtd", w_ret, v_ret)
            cursor += n_ret
        if n_merged > 0 and v_bar is not None:
            w_m = attn_w[..., cursor : cursor + n_merged]
            out_g = out_g + torch.einsum("bhgtd,bhtdc->bhgtc", w_m, v_bar)

        out = out_g.reshape(bsz, h_q, t_q, d).to(dtype=q_dev.dtype)

        info: Dict[str, Any] = {}
        if return_info:
            if top_global_idx is not None:
                ret_last = [top_global_idx[-1, h, -1].tolist() for h in range(h_kv)]
            else:
                ret_last = [[] for _ in range(h_kv)]
            if m_rem is not None:
                rem_nodes = [int((m_rem[-1, h, -1] > 0.5).sum().item()) for h in range(h_kv)]
            else:
                rem_nodes = [0 for _ in range(h_kv)]
            info = {
                "t_pos": t_pos_start + t_q - 1,
                "s_t": s_t,
                "num_cold_blocks": total_cold,
                "retrieved_blocks": ret_last,
                "dyadic_node_count": len(self._dyadic_stack),
                "remaining_dyadic_nodes_per_head": rem_nodes,
                "max_virtual_pos": int(q_vpos.max().item()) if t_q > 0 else 0,
                "virtual_pos_bound": S + (k_cfg + W_B) * B,
            }
        return out, info

    @torch.no_grad()
    def attend_query(
        self,
        q_raw: torch.Tensor,
        t_pos: int,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Attend pre-RoPE query `q_raw` (`[B, H_q, D]` or `[B, H_q, T_q, D]`) at `t_pos`.

        Returns `(out, info)` where `out` has the exact same shape as `q_raw`.
        """
        if q_raw.ndim == 3:
            bsz, h_q, d = q_raw.shape
            if h_q != self.num_heads or d != self.head_dim:
                raise ValueError(
                    f"Expected q_raw shape [B, {self.num_heads}, {self.head_dim}], got {tuple(q_raw.shape)}"
                )
            q_dev = q_raw.to(device=self.device).unsqueeze(2)  # [B, H_q, 1, D]
            out_4d, info = self._attend_batched_core(q_dev, t_pos_start=int(t_pos), return_info=True)
            return out_4d.squeeze(2).to(device=q_raw.device, dtype=q_raw.dtype), info

        if q_raw.ndim == 4:
            bsz, h_q, t_q, d = q_raw.shape
            if h_q != self.num_heads or d != self.head_dim:
                raise ValueError(
                    f"Expected q_raw shape [B, {self.num_heads}, T_q, {self.head_dim}], got {tuple(q_raw.shape)}"
                )
            q_dev = q_raw.to(device=self.device)
            out_4d, info = self._attend_batched_core(q_dev, t_pos_start=int(t_pos), return_info=True)
            return out_4d.to(device=q_raw.device, dtype=q_raw.dtype), info

        raise ValueError(
            f"Expected q_raw of shape [B, H_q, D] or [B, H_q, T_q, D], got {tuple(q_raw.shape)}"
        )

    @torch.no_grad()
    def attend_with_query_kv(
        self,
        q_raw: torch.Tensor,    # [B, H_q, Q, D] pre-RoPE
        k_q_raw: torch.Tensor,  # [B, H_kv, Q, D] pre-RoPE
        v_q: torch.Tensor,      # [B, H_kv, Q, D]
        start_pos: int,
    ) -> torch.Tensor:
        """Non-mutating causal attention for batched queries `[B, H_q, Q, D]` starting at `start_pos`."""
        bsz, h_q, q_len, d = q_raw.shape
        if h_q != self.num_heads or d != self.head_dim:
            raise ValueError(f"Unexpected q_raw shape {tuple(q_raw.shape)}")

        q_dev = q_raw.to(device=self.device)
        k_dev = k_q_raw.to(device=self.device, dtype=self.dtype)
        v_dev = v_q.to(device=self.device, dtype=self.dtype)

        # Fast exact path when archive has no cold blocks yet and query stays within hot window
        if self.num_cold_blocks == 0 and (start_pos + q_len) <= (
            self.config.sink_tokens + self.config.hot_blocks * self.config.block_size
        ):
            k_past = torch.cat([self._sink_k, self._hot_k], dim=1)  # [H_kv, P, D]
            v_past = torch.cat([self._sink_v, self._hot_v], dim=1)  # [H_kv, P, D]
            p_len = int(k_past.shape[1])

            k_all = torch.cat(
                [k_past.unsqueeze(0).expand(bsz, -1, -1, -1), k_dev], dim=2
            )  # [B, H_kv, P+Q, D]
            v_all = torch.cat(
                [v_past.unsqueeze(0).expand(bsz, -1, -1, -1), v_dev], dim=2
            )  # [B, H_kv, P+Q, D]

            q_pos = torch.arange(start_pos, start_pos + q_len, device=self.device, dtype=torch.float32)
            k_pos = torch.arange(0, p_len + q_len, device=self.device, dtype=torch.float32)
            q_rot = apply_rope_delta(q_dev, q_pos, theta=self.config.rope_theta)
            k_rot = apply_rope_delta(k_all, k_pos, theta=self.config.rope_theta)

            if self.n_rep > 1:
                k_rot = k_rot.repeat_interleave(self.n_rep, dim=1)
                v_all = v_all.repeat_interleave(self.n_rep, dim=1)

            mask = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)  # [Q, P+Q]
            out = F.scaled_dot_product_attention(q_rot, k_rot, v_all, attn_mask=mask)
            return out.to(device=q_raw.device, dtype=q_raw.dtype)

        # Vectorized general non-mutating path with cold blocks / dyadic carry-chain
        out, _ = self._attend_batched_core(
            q_dev,
            t_pos_start=int(start_pos),
            extra_k=k_dev,
            extra_v=v_dev,
            extra_start_pos=int(start_pos),
            return_info=False,
        )
        return out.to(device=q_raw.device, dtype=q_raw.dtype)

    def exact_bytes(self) -> int:
        """Exact deduplicated physical byte footprint of all stored tensors."""
        tensors: List[Optional[torch.Tensor]] = [
            self.pi_b_mask,
            self._pi_b_float,
            self._sink_k,
            self._sink_v,
            self._hot_k,
            self._hot_v,
        ]
        for blk in self._cold_blocks:
            tensors.extend(blk.tensors())
        for node in self._dyadic_stack:
            tensors.extend(node.tensors())
        return _deduplicated_tensor_bytes(tensors)

    def token_conservation_stats(
        self,
        retrieved_blocks: Optional[Union[Sequence[int], Sequence[Sequence[int]]]] = None,
    ) -> Dict[str, Any]:
        """Verify exact token conservation |H_t| + |U_t| + sum_{M_t (-) U_t} m_b == t + 1
        and dyadic stack size bound |M_t| <= floor(log_2(s_t - S)) + 1.
        """
        B = self.config.block_size
        sink_count = int(self._sink_k.shape[1])
        hot_count = int(self._hot_k.shape[1])
        active_tokens = sink_count + hot_count
        total_cold = self.num_cold_blocks
        retained_cold = len(self._cold_blocks)
        evicted_cold = self._evicted_cold_blocks
        cold_tokens = total_cold * B
        dyadic_node_count = len(self._dyadic_stack)
        dyadic_bound = 0 if cold_tokens == 0 else int(math.floor(math.log2(cold_tokens))) + 1

        def _stats_for_ids(ids: Sequence[int]) -> Dict[str, Any]:
            lo = self._evicted_cold_blocks
            hi = self.num_cold_blocks
            uniq = sorted(set(int(b) for b in ids if lo <= int(b) < hi))
            ret_set = set(uniq)
            retrieved_tokens = len(uniq) * B
            dyadic_tokens = 0
            rem_nodes = 0
            for node in self._dyadic_stack:
                m_rem = node.mu.m
                for b_id in ret_set:
                    if node.start_block <= b_id < node.end_block:
                        m_rem -= self._cold_blocks[b_id - lo].mu.m
                if m_rem > 0:
                    dyadic_tokens += m_rem
                    rem_nodes += 1
            conserved_total = active_tokens + retrieved_tokens + dyadic_tokens
            return {
                "total_tokens": self.total_tokens_seen,
                "sink_tokens": sink_count,
                "hot_tokens": hot_count,
                "active_tokens": active_tokens,
                "retained_cold_blocks": retained_cold,
                "evicted_cold_blocks": evicted_cold,
                "retrieved_block_count": len(uniq),
                "retrieved_tokens": retrieved_tokens,
                "cold_tokens": cold_tokens,
                "dyadic_node_count": dyadic_node_count,
                "remaining_dyadic_node_count": rem_nodes,
                "dyadic_tokens": dyadic_tokens,
                "conserved_total": conserved_total,
                "exact_conservation": bool(conserved_total == self.total_tokens_seen),
                "dyadic_bound": dyadic_bound,
                "dyadic_bound_satisfied": bool(dyadic_node_count <= dyadic_bound),
            }

        if retrieved_blocks is None:
            return _stats_for_ids([])
        if len(retrieved_blocks) > 0 and isinstance(retrieved_blocks[0], (list, tuple, set)):
            per_head = [_stats_for_ids(head_ids) for head_ids in retrieved_blocks]  # type: ignore[arg-type]
            summary = dict(per_head[0])
            summary["per_head"] = per_head
            summary["exact_conservation"] = all(h["exact_conservation"] for h in per_head)
            return summary
        return _stats_for_ids(retrieved_blocks)  # type: ignore[arg-type]

    def clone(self) -> "DyadicBlockArchive":
        """Return a deep copy of this archive with all tensors cloned."""
        cfg = DyadicAttentionConfig(
            sink_tokens=self.config.sink_tokens,
            block_size=self.config.block_size,
            hot_blocks=self.config.hot_blocks,
            top_k_blocks=self.config.top_k_blocks,
            rope_theta=self.config.rope_theta,
            enable_cumulant_delta=self.config.enable_cumulant_delta,
            use_quantized_cold=self.config.use_quantized_cold,
            max_cold_blocks=self.config.max_cold_blocks,
            cumulant_delta_max=self.config.cumulant_delta_max,
        )
        copy = DyadicBlockArchive(
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            config=cfg,
            dtype=self.dtype,
            device=self.device,
        )
        copy._sink_k = self._sink_k.detach().contiguous().clone()
        copy._sink_v = self._sink_v.detach().contiguous().clone()
        copy._hot_k = self._hot_k.detach().contiguous().clone()
        copy._hot_v = self._hot_v.detach().contiguous().clone()
        copy._cold_blocks = [blk.clone() for blk in self._cold_blocks]
        copy._evicted_cold_blocks = int(self._evicted_cold_blocks)
        lo = copy._evicted_cold_blocks
        hi = lo + len(copy._cold_blocks)
        cloned_stack: List[DyadicNode] = []
        for node in self._dyadic_stack:
            if node.level == 0 and node.end_block == node.start_block + 1 and lo <= node.start_block < hi:
                cloned_stack.append(
                    DyadicNode(
                        level=0,
                        start_block=int(node.start_block),
                        end_block=int(node.end_block),
                        mu=copy._cold_blocks[node.start_block - lo].mu,
                    )
                )
            else:
                cloned_stack.append(node.clone())
        copy._dyadic_stack = cloned_stack
        copy.total_tokens_seen = int(self.total_tokens_seen)
        return copy

    def to_bytes(self) -> bytes:
        """Serialize archive to a compact, pickle-free binary payload (`DYBA` v1)."""
        if self.dtype not in _DTYPE_TO_CODE:
            raise ValueError(f"Unsupported dtype for serialization: {self.dtype}")
        dtype_code = _DTYPE_TO_CODE[self.dtype]
        max_cold_raw = -1 if self.config.max_cold_blocks is None else int(self.config.max_cold_blocks)
        sink_len = int(self._sink_k.shape[1])
        hot_len = int(self._hot_k.shape[1])
        header = struct.pack(
            _DYBA_HEADER_FMT,
            _DYBA_MAGIC,
            _DYBA_VERSION,
            dtype_code,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.config.sink_tokens,
            self.config.block_size,
            self.config.hot_blocks,
            self.config.top_k_blocks,
            int(self.total_tokens_seen),
            int(self._evicted_cold_blocks),
            float(self.config.rope_theta),
            1 if self.config.enable_cumulant_delta else 0,
            1 if self.config.use_quantized_cold else 0,
            max_cold_raw,
            sink_len,
            hot_len,
            len(self._cold_blocks),
            len(self._dyadic_stack),
        )
        parts: List[bytes] = [
            header,
            _tensor_to_raw_bytes(self._sink_k),
            _tensor_to_raw_bytes(self._sink_v),
            _tensor_to_raw_bytes(self._hot_k),
            _tensor_to_raw_bytes(self._hot_v),
        ]
        for blk in self._cold_blocks:
            parts.append(struct.pack("<QQ", int(blk.block_id), int(blk.start_pos)))
            parts.append(_pack_sufficient_stats(blk.mu))
            parts.append(_pack_tensor(blk.routing_key))
            parts.append(_pack_storage(blk.k_storage))
            parts.append(_pack_storage(blk.v_storage))
        for node in self._dyadic_stack:
            parts.append(struct.pack("<IQQ", int(node.level), int(node.start_block), int(node.end_block)))
            parts.append(_pack_sufficient_stats(node.mu))
        return b"".join(parts)

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        device: Optional[Union[str, torch.device]] = None,
    ) -> "DyadicBlockArchive":
        """Deserialize archive from bytes produced by `to_bytes()` (`DYBA` v1)."""
        header_size = struct.calcsize(_DYBA_HEADER_FMT)
        if len(data) < 5:
            raise ValueError("Truncated DyadicBlockArchive payload")
        magic, version = struct.unpack("<4sB", data[:5])
        if magic != _DYBA_MAGIC:
            raise ValueError(f"Invalid DyadicBlockArchive magic: {magic!r}")
        if version != _DYBA_VERSION:
            raise ValueError(f"Unsupported DyadicBlockArchive version: {version}")
        if len(data) < header_size:
            raise ValueError("Truncated DyadicBlockArchive header")

        (
            _,
            _,
            dtype_code,
            num_heads,
            num_kv_heads,
            head_dim,
            sink_tokens,
            block_size,
            hot_blocks,
            top_k_blocks,
            total_tokens_seen,
            evicted_cold_blocks,
            rope_theta,
            enable_cumulant_delta,
            use_quantized_cold,
            max_cold_raw,
            sink_len,
            hot_len,
            num_retained_cold,
            num_dyadic_nodes,
        ) = struct.unpack(_DYBA_HEADER_FMT, data[:header_size])

        if dtype_code not in _CODE_TO_DTYPE:
            raise ValueError(f"Unknown dtype code: {dtype_code}")
        dtype = _CODE_TO_DTYPE[dtype_code]
        dev = torch.device("cpu") if device is None else torch.device(device)
        max_cold_blocks: Optional[int] = None if max_cold_raw < 0 else int(max_cold_raw)

        cfg = DyadicAttentionConfig(
            sink_tokens=int(sink_tokens),
            block_size=int(block_size),
            hot_blocks=int(hot_blocks),
            top_k_blocks=int(top_k_blocks),
            rope_theta=float(rope_theta),
            enable_cumulant_delta=bool(enable_cumulant_delta),
            use_quantized_cold=bool(use_quantized_cold),
            max_cold_blocks=max_cold_blocks,
        )
        archive = cls(
            num_heads=int(num_heads),
            num_kv_heads=int(num_kv_heads),
            head_dim=int(head_dim),
            config=cfg,
            dtype=dtype,
            device=dev,
        )

        view = memoryview(data)
        off = header_size

        sink_shape = (archive.num_kv_heads, int(sink_len), archive.head_dim)
        hot_shape = (archive.num_kv_heads, int(hot_len), archive.head_dim)

        sink_k, off = _raw_bytes_to_tensor(view, off, sink_shape, dtype)
        sink_v, off = _raw_bytes_to_tensor(view, off, sink_shape, dtype)
        hot_k, off = _raw_bytes_to_tensor(view, off, hot_shape, dtype)
        hot_v, off = _raw_bytes_to_tensor(view, off, hot_shape, dtype)

        archive._sink_k = sink_k.to(device=dev)
        archive._sink_v = sink_v.to(device=dev)
        archive._hot_k = hot_k.to(device=dev)
        archive._hot_v = hot_v.to(device=dev)
        archive._evicted_cold_blocks = int(evicted_cold_blocks)
        archive.total_tokens_seen = int(total_tokens_seen)

        cold_blocks: List[ColdBlockEntry] = []
        for _ in range(int(num_retained_cold)):
            if off + 16 > len(view):
                raise ValueError("Truncated ColdBlockEntry header")
            block_id, start_pos = struct.unpack("<QQ", view[off : off + 16])
            off += 16
            mu, off = _unpack_sufficient_stats(view, off, dev)
            routing_key, off = _unpack_tensor(view, off, dev)
            k_storage, off = _unpack_storage(view, off, dev)
            v_storage, off = _unpack_storage(view, off, dev)
            cold_blocks.append(
                ColdBlockEntry(
                    block_id=int(block_id),
                    start_pos=int(start_pos),
                    mu=mu,
                    routing_key=routing_key,
                    k_storage=k_storage,
                    v_storage=v_storage,
                )
            )
        archive._cold_blocks = cold_blocks

        lo = archive._evicted_cold_blocks
        hi = lo + len(cold_blocks)
        dyadic_stack: List[DyadicNode] = []
        for _ in range(int(num_dyadic_nodes)):
            if off + 20 > len(view):
                raise ValueError("Truncated DyadicNode header")
            level, start_block, end_block = struct.unpack("<IQQ", view[off : off + 20])
            off += 20
            mu, off = _unpack_sufficient_stats(view, off, dev)
            if int(level) == 0 and int(end_block) == int(start_block) + 1 and lo <= int(start_block) < hi:
                mu = cold_blocks[int(start_block) - lo].mu
            dyadic_stack.append(
                DyadicNode(
                    level=int(level),
                    start_block=int(start_block),
                    end_block=int(end_block),
                    mu=mu,
                )
            )
        archive._dyadic_stack = dyadic_stack

        if off != len(view):
            raise ValueError(
                f"Unexpected trailing bytes in DyadicBlockArchive payload: {len(view) - off}"
            )
        return archive


# ---------------------------------------------------------------------------
# 4. Model-Level Helpers
# ---------------------------------------------------------------------------


@dataclass
class DyadicModelState:
    """End-to-end streaming model state pairing DyadicBlockArchive (full-attn) and linear-attn states."""

    config: DyadicAttentionConfig
    full_attn_layers: Dict[int, DyadicBlockArchive] = field(default_factory=dict)
    linear_attn_states: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    total_tokens_seen: int = 0
    last_logits: Optional[torch.Tensor] = None

    def exact_bytes(self) -> int:
        total = sum(layer.exact_bytes() for layer in self.full_attn_layers.values())
        lin_tensors: List[torch.Tensor] = []
        for s0, s1 in self.linear_attn_states.values():
            lin_tensors.append(s0)
            lin_tensors.append(s1)
        return total + _deduplicated_tensor_bytes(lin_tensors)

    def clone(self) -> "DyadicModelState":
        """Return a deep copy of this model state with all layer and recurrent tensors cloned."""
        cfg = DyadicAttentionConfig(
            sink_tokens=self.config.sink_tokens,
            block_size=self.config.block_size,
            hot_blocks=self.config.hot_blocks,
            top_k_blocks=self.config.top_k_blocks,
            rope_theta=self.config.rope_theta,
            enable_cumulant_delta=self.config.enable_cumulant_delta,
            use_quantized_cold=self.config.use_quantized_cold,
            max_cold_blocks=self.config.max_cold_blocks,
            cumulant_delta_max=self.config.cumulant_delta_max,
        )
        full_copy = {idx: layer.clone() for idx, layer in self.full_attn_layers.items()}
        linear_copy = {
            idx: (s0.detach().contiguous().clone(), s1.detach().contiguous().clone())
            for idx, (s0, s1) in self.linear_attn_states.items()
        }
        last_logits_copy = (
            self.last_logits.detach().contiguous().clone()
            if self.last_logits is not None
            else None
        )
        return DyadicModelState(
            config=cfg,
            full_attn_layers=full_copy,
            linear_attn_states=linear_copy,
            total_tokens_seen=int(self.total_tokens_seen),
            last_logits=last_logits_copy,
        )

    def to_bytes(
        self,
        hmac_key: Optional[bytes] = None,
        repo_id: str = "",
    ) -> bytes:
        """Serialize full model state to a compact, pickle-free binary payload (`DYMS` v1).

        When `hmac_key` is provided, wraps the `DYMS` payload in a signed `DYMA`
        envelope bound to `repo_id` via HMAC-SHA256.
        """
        max_cold_raw = -1 if self.config.max_cold_blocks is None else int(self.config.max_cold_blocks)
        has_last_logits = 1 if self.last_logits is not None else 0
        header = struct.pack(
            _DYMS_HEADER_FMT,
            _DYMS_MAGIC,
            _DYMS_VERSION,
            int(self.total_tokens_seen),
            has_last_logits,
            len(self.full_attn_layers),
            len(self.linear_attn_states),
            self.config.sink_tokens,
            self.config.block_size,
            self.config.hot_blocks,
            self.config.top_k_blocks,
            float(self.config.rope_theta),
            1 if self.config.enable_cumulant_delta else 0,
            1 if self.config.use_quantized_cold else 0,
            max_cold_raw,
        )
        parts: List[bytes] = [header]

        if self.last_logits is not None:
            parts.append(_pack_tensor(self.last_logits))

        for idx in sorted(self.full_attn_layers.keys()):
            layer_bytes = self.full_attn_layers[idx].to_bytes()
            parts.append(struct.pack("<II", int(idx), len(layer_bytes)))
            parts.append(layer_bytes)

        for idx in sorted(self.linear_attn_states.keys()):
            state_pair = self.linear_attn_states[idx]
            parts.append(struct.pack("<IB", int(idx), len(state_pair)))
            for t in state_pair:
                parts.append(_pack_tensor(t))

        payload = b"".join(parts)
        if hmac_key is not None:
            if not isinstance(hmac_key, (bytes, bytearray)) or len(hmac_key) == 0:
                raise ValueError("hmac_key must be non-empty bytes")
            repo_id_hash = hashlib.sha256((repo_id or "").encode("utf-8")).digest()
            auth_msg = _DYMA_MAGIC + repo_id_hash + struct.pack("<I", len(payload)) + payload
            tag = hmac.new(bytes(hmac_key), auth_msg, hashlib.sha256).digest()
            envelope_header = struct.pack(_DYMA_HEADER_FMT, _DYMA_MAGIC, repo_id_hash, tag, len(payload))
            return envelope_header + payload
        return payload

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        device: Optional[Union[str, torch.device]] = None,
        hmac_key: Optional[bytes] = None,
        expected_repo_id: Optional[str] = None,
    ) -> "DyadicModelState":
        """Deserialize full model state from bytes produced by `to_bytes()` (unsigned `DYMS` or signed `DYMA`)."""
        if len(data) < 5:
            raise ValueError("Truncated DyadicModelState payload")

        if data[:4] == _DYMA_MAGIC:
            if hmac_key is None or not isinstance(hmac_key, (bytes, bytearray)) or len(hmac_key) == 0:
                raise ValueError("Signed DYMA DyadicModelState payload requires non-empty hmac_key")
            env_size = struct.calcsize(_DYMA_HEADER_FMT)
            if len(data) < env_size:
                raise ValueError("Truncated DYMA envelope")
            _, repo_id_hash, tag, payload_len = struct.unpack(_DYMA_HEADER_FMT, data[:env_size])
            if len(data) != env_size + payload_len:
                raise ValueError(
                    f"DYMA payload length mismatch: header={payload_len}, actual={len(data) - env_size}"
                )
            payload = data[env_size : env_size + payload_len]
            auth_msg = _DYMA_MAGIC + repo_id_hash + struct.pack("<I", payload_len) + payload
            expected_tag = hmac.new(bytes(hmac_key), auth_msg, hashlib.sha256).digest()
            if not hmac.compare_digest(tag, expected_tag):
                raise ValueError("Invalid HMAC-SHA256 signature on DyadicModelState payload")
            if expected_repo_id is not None:
                expected_hash = hashlib.sha256(expected_repo_id.encode("utf-8")).digest()
                if not hmac.compare_digest(repo_id_hash, expected_hash):
                    raise ValueError(
                        f"Repository ID mismatch on DyadicModelState payload (expected {expected_repo_id!r})"
                    )
            data = payload

        header_size = struct.calcsize(_DYMS_HEADER_FMT)
        if len(data) < 5:
            raise ValueError("Truncated DyadicModelState payload")
        magic, version = struct.unpack("<4sB", data[:5])
        if magic != _DYMS_MAGIC:
            raise ValueError(f"Invalid DyadicModelState magic: {magic!r}")
        if version != _DYMS_VERSION:
            raise ValueError(f"Unsupported DyadicModelState version: {version}")
        if len(data) < header_size:
            raise ValueError("Truncated DyadicModelState header")

        (
            _,
            _,
            total_tokens_seen,
            has_last_logits,
            n_full_layers,
            n_linear_layers,
            sink_tokens,
            block_size,
            hot_blocks,
            top_k_blocks,
            rope_theta,
            enable_cumulant_delta,
            use_quantized_cold,
            max_cold_raw,
        ) = struct.unpack(_DYMS_HEADER_FMT, data[:header_size])

        max_cold_blocks: Optional[int] = None if max_cold_raw < 0 else int(max_cold_raw)
        cfg = DyadicAttentionConfig(
            sink_tokens=int(sink_tokens),
            block_size=int(block_size),
            hot_blocks=int(hot_blocks),
            top_k_blocks=int(top_k_blocks),
            rope_theta=float(rope_theta),
            enable_cumulant_delta=bool(enable_cumulant_delta),
            use_quantized_cold=bool(use_quantized_cold),
            max_cold_blocks=max_cold_blocks,
        )
        dev = torch.device("cpu") if device is None else torch.device(device)
        view = memoryview(data)
        off = header_size

        last_logits: Optional[torch.Tensor] = None
        if has_last_logits:
            last_logits, off = _unpack_tensor(view, off, dev)

        full_layers: Dict[int, DyadicBlockArchive] = {}
        for _ in range(int(n_full_layers)):
            if off + 8 > len(view):
                raise ValueError("Truncated full_attn_layers entry header")
            layer_idx, layer_len = struct.unpack("<II", view[off : off + 8])
            off += 8
            if off + layer_len > len(view):
                raise ValueError("Truncated full_attn_layers entry payload")
            full_layers[int(layer_idx)] = DyadicBlockArchive.from_bytes(
                bytes(view[off : off + layer_len]), device=dev
            )
            off += layer_len

        linear_states: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for _ in range(int(n_linear_layers)):
            if off + 5 > len(view):
                raise ValueError("Truncated linear_attn_states entry header")
            layer_idx, n_tensors = struct.unpack("<IB", view[off : off + 5])
            off += 5
            tensors: List[torch.Tensor] = []
            for _ in range(int(n_tensors)):
                t, off = _unpack_tensor(view, off, dev)
                tensors.append(t)
            linear_states[int(layer_idx)] = tuple(tensors)  # type: ignore[assignment]

        if off != len(view):
            raise ValueError(
                f"Unexpected trailing bytes in DyadicModelState payload: {len(view) - off}"
            )

        return cls(
            config=cfg,
            full_attn_layers=full_layers,
            linear_attn_states=linear_states,
            total_tokens_seen=int(total_tokens_seen),
            last_logits=last_logits,
        )


def _normalize_prefill_ids(token_ids: torch.Tensor, fn_name: str = "dyadic_model_prefill") -> torch.Tensor:
    if token_ids.ndim == 1:
        return token_ids.unsqueeze(0)
    if token_ids.ndim == 2:
        if token_ids.shape[0] != 1:
            raise ValueError(
                f"{fn_name} supports batch size 1, got {tuple(token_ids.shape)}"
            )
        return token_ids
    raise ValueError(f"Expected 1D [L] or 2D [1, L] token_ids, got {tuple(token_ids.shape)}")


def _normalize_query_ids(query_ids: torch.Tensor) -> torch.Tensor:
    if query_ids.ndim == 1:
        return query_ids.unsqueeze(0)
    if query_ids.ndim == 2:
        if query_ids.shape[0] < 1:
            raise ValueError(
                f"dyadic_model_query requires batch size >= 1, got {tuple(query_ids.shape)}"
            )
        return query_ids
    raise ValueError(f"Expected 1D [Q] or 2D [B, Q] query_ids, got {tuple(query_ids.shape)}")


@torch.no_grad()
def _stream_dyadic_tokens_into_state(
    model: nn.Module,
    state: DyadicModelState,
    ids: torch.Tensor,
    chunk_size: int = 128,
) -> DyadicModelState:
    """Stream `ids` (`[1, L_new]`) into `state` in-place starting at `state.total_tokens_seen`."""
    backbone = _resolve_backbone(model)
    norm_mod = getattr(backbone, "norm", getattr(model, "norm", None))
    lm_head = getattr(model, "lm_head", getattr(backbone, "lm_head", None))
    if norm_mod is None or lm_head is None:
        raise ValueError("Model must expose `norm` and `lm_head` (directly or via `model.model`).")

    param_ref = next(model.parameters())
    model_device = param_ref.device
    model_dtype = param_ref.dtype
    ids = ids.to(device=model_device)

    seq_total = int(ids.shape[1])
    if seq_total == 0:
        return state

    cfg = state.config
    step = max(1, int(chunk_size))
    hot_cap = cfg.sink_tokens + cfg.hot_blocks * cfg.block_size
    base_offset = int(state.total_tokens_seen)

    for rel_offset in range(0, seq_total, step):
        pos_offset = base_offset + rel_offset
        chunk = ids[:, rel_offset : rel_offset + step]
        c_len = int(chunk.shape[1])
        x = backbone.embed_tokens(chunk)  # [1, C, D]

        for idx, layer in enumerate(backbone.layers):
            h = layer.input_layernorm(x)
            if getattr(layer, "self_attn", None) is not None:
                attn = layer.self_attn
                n_heads, n_kv_heads, head_dim, rope_theta = _resolve_attn_meta(model, attn)
                bsz, seq_len, _ = h.shape
                q_raw = attn.q_proj(h).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
                k_raw = attn.k_proj(h).view(bsz, seq_len, n_kv_heads, head_dim).transpose(1, 2)
                v = attn.v_proj(h).view(bsz, seq_len, n_kv_heads, head_dim).transpose(1, 2)

                if getattr(attn, "q_norm", None) is not None:
                    q_raw = attn.q_norm(q_raw)
                if getattr(attn, "k_norm", None) is not None:
                    k_raw = attn.k_norm(k_raw)

                if idx not in state.full_attn_layers:
                    layer_cfg = DyadicAttentionConfig(
                        sink_tokens=cfg.sink_tokens,
                        block_size=cfg.block_size,
                        hot_blocks=cfg.hot_blocks,
                        top_k_blocks=cfg.top_k_blocks,
                        rope_theta=rope_theta,
                        enable_cumulant_delta=cfg.enable_cumulant_delta,
                        use_quantized_cold=cfg.use_quantized_cold,
                        max_cold_blocks=cfg.max_cold_blocks,
                        cumulant_delta_max=cfg.cumulant_delta_max,
                    )
                    state.full_attn_layers[idx] = DyadicBlockArchive(
                        num_heads=n_heads,
                        num_kv_heads=n_kv_heads,
                        head_dim=head_dim,
                        config=layer_cfg,
                        dtype=model_dtype,
                        device=model_device,
                    )

                archive = state.full_attn_layers[idx]

                if pos_offset + c_len <= hot_cap:
                    # Fast exact vectorized causal path within the hot window (b_t == 0)
                    attn_heads = archive.attend_with_query_kv(
                        q_raw, k_raw, v, start_pos=pos_offset
                    )
                    archive.append(k_raw, v, is_pre_rope=True)
                else:
                    # Exact block-aligned vectorized streaming: b_t, s_t, _cold_blocks, and
                    # _dyadic_stack are invariant within each cold-block boundary interval, so
                    # appending the sub-range once and attending with causal masking is
                    # mathematically identical to token-by-token streaming.
                    S_cfg = cfg.sink_tokens
                    B_cfg = cfg.block_size
                    sub_outs: List[torch.Tensor] = []
                    i0 = 0
                    while i0 < c_len:
                        pos = pos_offset + i0
                        if pos < hot_cap:
                            next_boundary = hot_cap
                        else:
                            next_boundary = S_cfg + ((pos - S_cfg) // B_cfg + 1) * B_cfg
                        i1 = min(c_len, next_boundary - pos_offset)
                        archive.append(
                            k_raw[:, :, i0:i1, :],
                            v[:, :, i0:i1, :],
                            is_pre_rope=True,
                        )
                        out_sub, _ = archive.attend_query(
                            q_raw[:, :, i0:i1, :],
                            t_pos=pos,
                        )
                        sub_outs.append(out_sub)
                        i0 = i1
                    attn_heads = torch.cat(sub_outs, dim=2) if len(sub_outs) > 1 else sub_outs[0]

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

        last_h = norm_mod(x[:, -1:, :])
        state.last_logits = lm_head(last_h).detach()
        state.total_tokens_seen += c_len

    return state


@torch.no_grad()
def dyadic_model_prefill(
    model: nn.Module,
    token_ids: torch.Tensor,
    config: Optional[DyadicAttentionConfig] = None,
    chunk_size: int = 128,
) -> DyadicModelState:
    """Stream `token_ids` (`[L]` or `[1, L]`) through a hybrid or HuggingFace CausalLM
    using `DyadicBlockArchive` on every full-attention layer.
    """
    cfg = config or DyadicAttentionConfig()
    ids = _normalize_prefill_ids(token_ids, "dyadic_model_prefill")
    state = DyadicModelState(config=cfg)
    return _stream_dyadic_tokens_into_state(model, state, ids, chunk_size=chunk_size)


@torch.no_grad()
def dyadic_model_append(
    model: nn.Module,
    state: DyadicModelState,
    new_token_ids: torch.Tensor,
    chunk_size: int = 128,
) -> DyadicModelState:
    """Incrementally stream `new_token_ids` onto a cloned copy of `state` starting at `state.total_tokens_seen`.

    The input `state` is never mutated; a new `DyadicModelState` is returned with updated
    `full_attn_layers`, `linear_attn_states`, `total_tokens_seen`, and `last_logits`.
    """
    ids = _normalize_prefill_ids(new_token_ids, "dyadic_model_append")
    new_state = state.clone()
    return _stream_dyadic_tokens_into_state(model, new_state, ids, chunk_size=chunk_size)


@torch.no_grad()
def dyadic_model_query(
    model: nn.Module,
    state: DyadicModelState,
    query_ids: torch.Tensor,
) -> torch.Tensor:
    """Run a non-mutating forward pass over `query_ids` (`[Q]` or `[B, Q]`, `B >= 1`)
    against `state`, starting at `pos_offset = state.total_tokens_seen`.

    Returns logits of shape `[B, Q, V]`.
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

    for idx, layer in enumerate(backbone.layers):
        h = layer.input_layernorm(x)
        if getattr(layer, "self_attn", None) is not None:
            attn = layer.self_attn
            archive = state.full_attn_layers.get(idx)
            if archive is not None:
                n_heads, n_kv_heads, head_dim, _ = _resolve_attn_meta(model, attn)
                q_raw = attn.q_proj(h).view(bsz, q_len, n_heads, head_dim).transpose(1, 2)
                k_raw = attn.k_proj(h).view(bsz, q_len, n_kv_heads, head_dim).transpose(1, 2)
                v = attn.v_proj(h).view(bsz, q_len, n_kv_heads, head_dim).transpose(1, 2)

                if getattr(attn, "q_norm", None) is not None:
                    q_raw = attn.q_norm(q_raw)
                if getattr(attn, "k_norm", None) is not None:
                    k_raw = attn.k_norm(k_raw)

                attn_heads = archive.attend_with_query_kv(
                    q_raw, k_raw, v, start_pos=pos_offset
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

    return lm_head(norm_mod(x)).detach()
