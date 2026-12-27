# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Configuration primitives for Hybrid CLS-v2 O(1) Constant-Memory KV-Cache."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

DEFAULT_LORA_TARGETS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
)


@dataclass
class CLSV2Config:
    """Configuration for Hybrid CLS-v2 O(1) constant-memory serving register.

    Memory partition (strictly independent of context length L):
      - Neocortex fast-weights (Delta W): >= (1 - hippocampus_max_fraction) of budget_bytes (>= 90%)
      - Hippocampus episodic store + WholeSymbolSpillBoundary: <= hippocampus_max_fraction of budget_bytes (<= 10%)
    """

    budget_bytes: int = 32 * 1024 * 1024
    hippocampus_max_fraction: float = 0.10
    tau_noise_bpb: float = 5.5
    bloom_bytes: int = 128
    bloom_saturation_threshold: float = 0.50
    lora_targets: Tuple[str, ...] = DEFAULT_LORA_TARGETS
    fp32_router_guard: bool = True
    ttt_steps: int = 1
    window_span_bytes: int = 24
    session_cache_kv: bool = True
    kv_quant_bits: int = 4

    # Streaming & routing parameters
    salience_mode: str = "hybrid"  # "intrinsic" (0 regex/AST) | "hybrid" | "plugins"
    chunk_size: int = 256
    chunk_overlap: int = 32
    beta_entropy: float = 0.5
    noise_temp: float = 0.35
    flank_inner: int = 16
    flank_outer: int = 64

    # Neocortex adaptation parameters
    ttt_lr: float = 3e-3
    ttt_weight_decay: float = 1e-2
    ttt_grad_clip: float = 1.0
    ttt_ref_chunks: float = 4.0
    ttt_trust_region_max_norm: float = 0.15
    ttt_habituation_skip_nll: float = 0.35
    ttt_habituation_tok_nll: float = 0.55
    ttt_habituation_min_novelty: float = 0.08
    lora_alpha: float = 1.0
    max_lora_rank: int = 32
    neocortex_dtype: str = "int8"
    use_hypernet_init: bool = True

    # Attention sink, Crystallized Attention & Dyadic Attention parameters
    pin_sink_tokens: int = 1
    attention_mode: str = "cls_v2"  # "cls_v2" | "crystallized" | "hybrid_crystallized" | "dyadic"
    crystallized_frontier_tokens: int = 128
    crystallized_ward_atoms: int = 128
    crystallized_sharpness_threshold: float = 0.35
    dyadic_sink_tokens: int = 4
    dyadic_block_size: int = 32
    dyadic_hot_blocks: int = 4
    dyadic_top_k_blocks: int = 4
    dyadic_enable_cumulant_delta: bool = True
    dyadic_use_quantized_cold: bool = True
    dyadic_max_cold_blocks: Optional[int] = None

    # Hippocampus episodic & spill boundary parameters
    tail_fraction: float = 0.20
    max_hippocampus_tokens: int = 1536
    max_episodic_spans: int = 24
    bloom_num_hashes: int = 4
    min_evict_excess_bits: float = 18.0
    excess_bits_spill_threshold: float = 48.0
    noise_dominant_threshold: float = 0.80

    # Per-repo cryptographic isolation & determinism
    isolation_hmac_key: bytes = field(
        default=b"hybrid-cls-v2-isolation-default-v1", repr=False
    )
    seed: int = 2026

    def __post_init__(self) -> None:
        if self.budget_bytes < 1024:
            raise ValueError(f"budget_bytes must be >= 1024, got {self.budget_bytes}")
        if not (0.0 < self.hippocampus_max_fraction <= 0.10):
            raise ValueError(
                f"hippocampus_max_fraction must be in (0, 0.10], got {self.hippocampus_max_fraction}"
            )
        if self.bloom_bytes < 64:
            raise ValueError(
                f"bloom_bytes must be >= 64 (512 bits minimum to avoid saturation), got {self.bloom_bytes}"
            )
        if not (0.05 <= self.bloom_saturation_threshold <= 0.90):
            raise ValueError(
                f"bloom_saturation_threshold must be in [0.05, 0.90], got {self.bloom_saturation_threshold}"
            )
        if self.kv_quant_bits not in (4, 8):
            raise ValueError(f"kv_quant_bits must be 4 or 8, got {self.kv_quant_bits}")
        if self.window_span_bytes < 4:
            raise ValueError(f"window_span_bytes must be >= 4, got {self.window_span_bytes}")
        if self.ttt_steps < 0:
            raise ValueError(f"ttt_steps must be >= 0, got {self.ttt_steps}")
        if self.ttt_ref_chunks <= 0.0:
            raise ValueError(f"ttt_ref_chunks must be > 0, got {self.ttt_ref_chunks}")
        if self.ttt_trust_region_max_norm < 0.0:
            raise ValueError(
                f"ttt_trust_region_max_norm must be >= 0, got {self.ttt_trust_region_max_norm}"
            )
        if self.ttt_habituation_skip_nll < 0.0:
            raise ValueError(
                f"ttt_habituation_skip_nll must be >= 0, got {self.ttt_habituation_skip_nll}"
            )
        if self.ttt_habituation_tok_nll < 0.0:
            raise ValueError(
                f"ttt_habituation_tok_nll must be >= 0, got {self.ttt_habituation_tok_nll}"
            )
        if not (0.0 <= self.ttt_habituation_min_novelty <= 1.0):
            raise ValueError(
                f"ttt_habituation_min_novelty must be in [0, 1], got {self.ttt_habituation_min_novelty}"
            )
        if self.pin_sink_tokens < 0:
            raise ValueError(f"pin_sink_tokens must be >= 0, got {self.pin_sink_tokens}")
        if self.attention_mode not in ("cls_v2", "crystallized", "hybrid_crystallized", "dyadic"):
            raise ValueError(
                "attention_mode must be 'cls_v2', 'crystallized', 'hybrid_crystallized', or 'dyadic', "
                f"got {self.attention_mode!r}"
            )
        if self.crystallized_frontier_tokens < 8:
            raise ValueError(
                f"crystallized_frontier_tokens must be >= 8, got {self.crystallized_frontier_tokens}"
            )
        if self.crystallized_ward_atoms < 8:
            raise ValueError(
                f"crystallized_ward_atoms must be >= 8, got {self.crystallized_ward_atoms}"
            )
        if not (0.0 < self.crystallized_sharpness_threshold < 1.0):
            raise ValueError(
                "crystallized_sharpness_threshold must be in (0, 1), "
                f"got {self.crystallized_sharpness_threshold}"
            )
        if self.dyadic_sink_tokens < 1:
            raise ValueError(
                f"dyadic_sink_tokens must be >= 1, got {self.dyadic_sink_tokens}"
            )
        if self.dyadic_block_size < 1:
            raise ValueError(
                f"dyadic_block_size must be >= 1, got {self.dyadic_block_size}"
            )
        if self.dyadic_hot_blocks < 1:
            raise ValueError(
                f"dyadic_hot_blocks must be >= 1, got {self.dyadic_hot_blocks}"
            )
        if self.dyadic_top_k_blocks < 0:
            raise ValueError(
                f"dyadic_top_k_blocks must be >= 0, got {self.dyadic_top_k_blocks}"
            )
        if self.dyadic_max_cold_blocks is not None and self.dyadic_max_cold_blocks < 0:
            raise ValueError(
                f"dyadic_max_cold_blocks must be None or >= 0, got {self.dyadic_max_cold_blocks}"
            )
        if self.neocortex_dtype not in ("int8", "fp8"):
            raise ValueError(
                f"neocortex_dtype must be 'int8' or 'fp8', got {self.neocortex_dtype!r}"
            )
        if self.salience_mode not in ("intrinsic", "hybrid", "plugins"):
            raise ValueError(
                f"salience_mode must be 'intrinsic', 'hybrid', or 'plugins', got {self.salience_mode!r}"
            )
        if not isinstance(self.lora_targets, tuple):
            self.lora_targets = tuple(self.lora_targets)
        if len(self.lora_targets) == 0:
            raise ValueError("lora_targets must be non-empty")
        if self.hippocampus_budget_bytes < self.spill_boundary_bytes:
            raise ValueError(
                f"Hippocampus budget ({self.hippocampus_budget_bytes} B) is smaller than "
                f"spill boundary ({self.spill_boundary_bytes} B). Increase budget_bytes."
            )

    @property
    def spill_boundary_bytes(self) -> int:
        """Exact fixed byte footprint of WholeSymbolSpillBoundary (Bloom + 4x float32 stats)."""
        return int(self.bloom_bytes) + 16

    @property
    def hippocampus_budget_bytes(self) -> int:
        """Hard upper bound (<= 10% of budget_bytes) for Hippocampus + SpillBoundary combined."""
        return int(self.budget_bytes * self.hippocampus_max_fraction)

    @property
    def neocortex_budget_bytes(self) -> int:
        """Budget allocated to Neocortex fast weights (>= 90% of budget_bytes, minus container headroom)."""
        return max(0, int(self.budget_bytes) - self.hippocampus_budget_bytes)
