# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Comprehensive tests for Crystallized Attention (O(1) Fixed-State Carriers & Pinned-Sink Ward Archives)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import hybrid_cls_v2
from hybrid_cls_v2.config import CLSV2Config
from hybrid_cls_v2.crystallized import (
    CrystallizedAttentionLayerState,
    CrystallizedConfig,
    CrystallizedModelState,
    FixedStateCarrier,
    HeadSharpnessReport,
    PinnedSinkWardArchive,
    classify_head_sharpness,
    crystallize_model_append,
    crystallize_model_prefill,
    crystallize_model_query,
)
from hybrid_cls_v2.engine import CLSV2Engine
from hybrid_cls_v2.model_compat import Qwen4HybridMiniConfig, Qwen4HybridMiniModel, RMSNorm, _apply_rope


# ---------------------------------------------------------------------------
# 1. Exact Numerical Equivalence (L <= S + F + R)
# ---------------------------------------------------------------------------


def test_ward_archive_exact_equivalence_causal_and_full() -> None:
    """When L <= S + F + R (no merges), PinnedSinkWardArchive matches exact softmax attention to atol=1e-5."""
    torch.manual_seed(42)
    h, l_len, d = 4, 48, 16
    cfg = CrystallizedConfig(pin_sink_tokens=2, frontier_tokens=24, ward_atoms=32)
    assert l_len <= cfg.pin_sink_tokens + cfg.frontier_tokens + cfg.ward_atoms

    q = torch.randn(1, h, l_len, d)
    k = torch.randn(1, h, l_len, d)
    v = torch.randn(1, h, l_len, d)

    archive = PinnedSinkWardArchive(num_heads=h, head_dim=d, config=cfg)
    # Stream in small chunks to exercise sink -> frontier -> unmerged Ward slots
    for start in range(0, l_len, 7):
        archive.update(k[:, :, start : start + 7], v[:, :, start : start + 7])

    assert archive.total_tokens_seen == l_len
    assert archive.active_sink == cfg.pin_sink_tokens
    assert archive.active_frontier == cfg.frontier_tokens
    assert archive.active_atoms == l_len - cfg.pin_sink_tokens - cfg.frontier_tokens
    assert torch.allclose(archive.atom_counts[:, : archive.active_atoms], torch.ones_like(archive.atom_counts[:, : archive.active_atoms]))

    # Causal self-attention equivalence
    q_pos = torch.arange(l_len, dtype=torch.float32)
    out_cryst = archive.attend(q, query_pos=q_pos)
    out_ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(out_cryst, out_ref, atol=1e-5, rtol=1e-5)

    # Non-causal (decode-style query after prefill) equivalence
    q_dec = torch.randn(1, h, 3, d)
    out_dec_cryst = archive.attend(q_dec, query_pos=None)
    out_dec_ref = F.scaled_dot_product_attention(q_dec, k, v, is_causal=False)
    assert torch.allclose(out_dec_cryst, out_dec_ref, atol=1e-5, rtol=1e-5)


def test_fixed_state_carrier_exact_equivalence_within_sink_plus_frontier() -> None:
    """When L <= S + F (zero evictions), FixedStateCarrier matches exact causal softmax attention to atol=1e-5."""
    torch.manual_seed(7)
    h, l_len, d = 3, 20, 16
    cfg = CrystallizedConfig(pin_sink_tokens=2, frontier_tokens=24)
    assert l_len <= cfg.pin_sink_tokens + cfg.frontier_tokens

    q = torch.randn(1, h, l_len, d)
    k = torch.randn(1, h, l_len, d)
    v = torch.randn(1, h, l_len, d)

    carrier = FixedStateCarrier(num_heads=h, head_dim=d, config=cfg)
    for start in range(0, l_len, 6):
        carrier.update(k[:, :, start : start + 6], v[:, :, start : start + 6])

    assert carrier.carrier_tokens == 0
    out_cryst = carrier.attend(q, query_pos=torch.arange(l_len, dtype=torch.float32))
    out_ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(out_cryst, out_ref, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 2. Strict O(1) Memory Flatness Across L = 512, 2048, 8192
# ---------------------------------------------------------------------------


def test_strict_o1_memory_flatness_across_lengths() -> None:
    """exact_bytes() must be strictly identical across L = 512, 2048, 8192 for both archive and carrier."""
    torch.manual_seed(123)
    h, d = 2, 16
    cfg = CrystallizedConfig(pin_sink_tokens=1, frontier_tokens=32, ward_atoms=32)

    ward_bytes_by_len = {}
    carrier_bytes_by_len = {}

    for seq_len in (512, 2048, 8192):
        archive = PinnedSinkWardArchive(num_heads=h, head_dim=d, config=cfg)
        carrier = FixedStateCarrier(num_heads=h, head_dim=d, config=cfg)

        init_ward_bytes = archive.exact_bytes()
        init_carrier_bytes = carrier.exact_bytes()

        chunk = 128
        for start in range(0, seq_len, chunk):
            t_len = min(chunk, seq_len - start)
            k = torch.randn(h, t_len, d)
            v = torch.randn(h, t_len, d)
            archive.update(k, v)
            carrier.update(k, v)

        assert archive.total_tokens_seen == seq_len
        assert carrier.total_tokens_seen == seq_len
        assert archive.exact_bytes() == init_ward_bytes
        assert carrier.exact_bytes() == init_carrier_bytes

        ward_bytes_by_len[seq_len] = archive.exact_bytes()
        carrier_bytes_by_len[seq_len] = carrier.exact_bytes()

    assert ward_bytes_by_len[512] == ward_bytes_by_len[2048] == ward_bytes_by_len[8192]
    assert carrier_bytes_by_len[512] == carrier_bytes_by_len[2048] == carrier_bytes_by_len[8192]


# ---------------------------------------------------------------------------
# 3. Pinned-Sink Preservation
# ---------------------------------------------------------------------------


def test_pinned_sink_never_merged_or_evicted() -> None:
    """Token 0 (and all pinned sink tokens) remain bitwise identical even after 10x capacity."""
    torch.manual_seed(99)
    h, d = 2, 16
    cfg = CrystallizedConfig(pin_sink_tokens=2, frontier_tokens=16, ward_atoms=16)
    capacity = cfg.pin_sink_tokens + cfg.frontier_tokens + cfg.ward_atoms
    total_len = capacity * 12  # > 10x capacity

    k_all = torch.randn(h, total_len, d)
    v_all = torch.randn(h, total_len, d)

    archive = PinnedSinkWardArchive(num_heads=h, head_dim=d, config=cfg)
    carrier = FixedStateCarrier(num_heads=h, head_dim=d, config=cfg)

    for start in range(0, total_len, 32):
        archive.update(k_all[:, start : start + 32], v_all[:, start : start + 32])
        carrier.update(k_all[:, start : start + 32], v_all[:, start : start + 32])

    assert archive.active_sink == 2
    assert carrier.active_sink == 2
    assert torch.equal(archive.sink_k[:, 0], k_all[:, 0])
    assert torch.equal(archive.sink_v[:, 0], v_all[:, 0])
    assert torch.equal(archive.sink_k[:, :2], k_all[:, :2])
    assert torch.equal(archive.sink_v[:, :2], v_all[:, :2])
    assert torch.equal(carrier.sink_k[:, :2], k_all[:, :2])
    assert torch.equal(carrier.sink_v[:, :2], v_all[:, :2])


# ---------------------------------------------------------------------------
# 4. Ward Count Conservation
# ---------------------------------------------------------------------------


def test_ward_count_conservation() -> None:
    """active_sink + sum(atom_counts) + active_frontier == total_tokens_seen for every head."""
    torch.manual_seed(2026)
    h, d = 4, 12
    cfg = CrystallizedConfig(pin_sink_tokens=1, frontier_tokens=16, ward_atoms=16)
    archive = PinnedSinkWardArchive(num_heads=h, head_dim=d, config=cfg)

    chunk_sizes = [1, 5, 17, 64, 100, 250]
    expected_total = 0
    for c in chunk_sizes:
        k = torch.randn(h, c, d)
        v = torch.randn(h, c, d)
        archive.update(k, v)
        expected_total += c

        assert archive.total_tokens_seen == expected_total
        per_head_sum = archive.active_sink + archive.atom_counts[:, : archive.active_atoms].sum(dim=-1) + archive.active_frontier
        assert torch.allclose(
            per_head_sum,
            torch.full((h,), float(expected_total), dtype=torch.float32),
            atol=1e-4,
        )
        # Active atoms never exceed ward_atoms capacity
        assert archive.active_atoms <= cfg.ward_atoms
        # Mean positions lie strictly within valid token range [0, total_tokens_seen)
        if archive.active_atoms > 0:
            pos = archive.atom_pos[:, : archive.active_atoms]
            assert float(pos.min().item()) >= float(cfg.pin_sink_tokens) - 1e-4
            assert float(pos.max().item()) <= float(expected_total - 1) + 1e-4


# ---------------------------------------------------------------------------
# 5. Exact log(count) Bias Reduces Attention Error vs Unweighted Mean Atoms
# ---------------------------------------------------------------------------


def test_log_count_bias_reduces_attention_error() -> None:
    """Exact log(count) logit bias dramatically lowers attention error when clusters have unequal multiplicity."""
    torch.manual_seed(314)
    h, d = 2, 16
    n_cluster_a = 40
    n_cluster_b = 1
    # S=1 sink, F=2 frontier, R=2 atoms -> forces the 41 middle tokens into 2 Ward atoms (counts ~40 and ~1)
    cfg_biased = CrystallizedConfig(
        pin_sink_tokens=1, frontier_tokens=2, ward_atoms=2, use_log_count_bias=True
    )
    cfg_unbiased = CrystallizedConfig(
        pin_sink_tokens=1, frontier_tokens=2, ward_atoms=2, use_log_count_bias=False
    )

    k_sink = torch.randn(h, 1, d) * 0.1
    v_sink = torch.zeros(h, 1, d)

    # Two well-separated clusters with equal dot-product score against query q, but 40:1 multiplicity
    base_a = torch.zeros(h, 1, d)
    base_a[:, :, 0] = 3.0
    base_b = torch.zeros(h, 1, d)
    base_b[:, :, 1] = 3.0

    k_a = base_a.expand(h, n_cluster_a, d) + 0.02 * torch.randn(h, n_cluster_a, d)
    v_a = torch.ones(h, n_cluster_a, d) * 2.0

    k_b = base_b.expand(h, n_cluster_b, d)
    v_b = torch.ones(h, n_cluster_b, d) * -2.0

    k_front = torch.randn(h, 2, d) * 0.1
    v_front = torch.zeros(h, 2, d)

    k_all = torch.cat([k_sink, k_a, k_b, k_front], dim=1)
    v_all = torch.cat([v_sink, v_a, v_b, v_front], dim=1)

    arch_biased = PinnedSinkWardArchive(num_heads=h, head_dim=d, config=cfg_biased)
    arch_unbiased = PinnedSinkWardArchive(num_heads=h, head_dim=d, config=cfg_unbiased)
    arch_biased.update(k_all, v_all)
    arch_unbiased.update(k_all, v_all)

    # Query attends equally to direction 0 (cluster A) and direction 1 (cluster B)
    q = torch.zeros(1, h, 1, d)
    q[:, :, :, 0] = 2.0
    q[:, :, :, 1] = 2.0

    ref_out = F.scaled_dot_product_attention(q, k_all.unsqueeze(0), v_all.unsqueeze(0), is_causal=False)
    out_biased = arch_biased.attend(q)
    out_unbiased = arch_unbiased.attend(q)

    err_biased = float((out_biased - ref_out).abs().max().item())
    err_unbiased = float((out_unbiased - ref_out).abs().max().item())

    assert err_biased < 0.05
    assert err_unbiased > 0.5
    assert err_biased < err_unbiased * 0.1


# ---------------------------------------------------------------------------
# 6. Head Sharpness Classification
# ---------------------------------------------------------------------------


def test_head_sharpness_classifier_separates_sharp_and_diffuse() -> None:
    """classify_head_sharpness separates synthetic one-hot/copy heads from uniform diffuse heads."""
    torch.manual_seed(77)
    bsz, n_heads, seq_len, d = 1, 4, 32, 32
    q = torch.zeros(bsz, n_heads, seq_len, d)
    k = torch.zeros(bsz, n_heads, seq_len, d)

    # Heads 0 and 2: sharp (attend almost exclusively to token 0 via huge aligned dot product)
    for h_idx in (0, 2):
        q[:, h_idx, :, 0] = 10.0
        k[:, h_idx, 0, 0] = 10.0
        k[:, h_idx, 1:, 0] = -5.0

    # Heads 1 and 3: diffuse (uniform keys -> identical logits -> uniform softmax)
    for h_idx in (1, 3):
        q[:, h_idx, :, :] = 0.0
        k[:, h_idx, :, :] = 0.0

    report = classify_head_sharpness(q, k, sharpness_threshold=0.35, top1_mass_threshold=0.60)
    assert isinstance(report, HeadSharpnessReport)
    assert report.sharp_head_indices == [0, 2]
    assert report.diffuse_head_indices == [1, 3]
    assert float(report.mean_norm_entropy[0].item()) < 0.05
    assert float(report.mean_norm_entropy[2].item()) < 0.05
    assert float(report.mean_norm_entropy[1].item()) > 0.99
    assert float(report.mean_norm_entropy[3].item()) > 0.99
    assert float(report.mean_top1_mass[0].item()) > 0.99
    assert float(report.mean_top1_mass[1].item()) < 0.25


# ---------------------------------------------------------------------------
# 7. Serialization Round-Trip (to_bytes / from_bytes)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_ward_archive_serialization_roundtrip(dtype: torch.dtype) -> None:
    """to_bytes() / from_bytes() preserves all tensors, metadata, and attend() outputs exactly."""
    torch.manual_seed(55)
    h, d = 3, 16
    cfg = CrystallizedConfig(
        pin_sink_tokens=2,
        frontier_tokens=12,
        ward_atoms=10,
        sharpness_threshold=0.40,
        carrier_decay=0.99,
        use_log_count_bias=True,
        use_index_correction=True,
    )
    archive = PinnedSinkWardArchive(num_heads=h, head_dim=d, config=cfg, dtype=dtype)
    k = torch.randn(h, 64, d, dtype=dtype)
    v = torch.randn(h, 64, d, dtype=dtype)
    archive.update(k, v)

    payload = archive.to_bytes()
    restored = PinnedSinkWardArchive.from_bytes(payload)

    assert restored.num_heads == archive.num_heads
    assert restored.head_dim == archive.head_dim
    assert restored.dtype == archive.dtype
    assert restored.total_tokens_seen == archive.total_tokens_seen
    assert restored.active_sink == archive.active_sink
    assert restored.active_atoms == archive.active_atoms
    assert restored.active_frontier == archive.active_frontier
    assert restored.config.pin_sink_tokens == cfg.pin_sink_tokens
    assert restored.config.ward_atoms == cfg.ward_atoms
    assert restored.config.frontier_tokens == cfg.frontier_tokens
    assert restored.config.use_log_count_bias == cfg.use_log_count_bias
    assert restored.config.use_index_correction == cfg.use_index_correction
    assert restored.config.use_cumulant_delta == cfg.use_cumulant_delta
    assert restored.exact_bytes() == archive.exact_bytes()

    assert torch.equal(restored.sink_k, archive.sink_k)
    assert torch.equal(restored.sink_v, archive.sink_v)
    assert torch.equal(restored.atom_k, archive.atom_k)
    assert torch.equal(restored.atom_v, archive.atom_v)
    assert torch.equal(restored.atom_k2, archive.atom_k2)
    assert torch.equal(restored.atom_counts, archive.atom_counts)
    assert torch.equal(restored.atom_pos, archive.atom_pos)
    assert torch.equal(restored.frontier_k, archive.frontier_k)
    assert torch.equal(restored.frontier_v, archive.frontier_v)
    assert torch.equal(restored.frontier_pos, archive.frontier_pos)

    q = torch.randn(1, h, 4, d, dtype=dtype)
    assert torch.equal(restored.attend(q), archive.attend(q))


# ---------------------------------------------------------------------------
# 8. End-to-End crystallize_model_prefill on Qwen4HybridMiniModel
# ---------------------------------------------------------------------------


def test_crystallize_model_prefill_zero_grad_and_o1_memory() -> None:
    """crystallize_model_prefill runs with zero gradients and strictly O(1) memory on Qwen4HybridMiniModel."""
    torch.manual_seed(101)
    model_cfg = Qwen4HybridMiniConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
    )
    model = Qwen4HybridMiniModel(model_cfg).eval()
    cryst_cfg = CrystallizedConfig(
        pin_sink_tokens=1,
        frontier_tokens=32,
        ward_atoms=32,
        sharpness_threshold=0.35,
    )

    # Snapshot initial weights to prove zero parameter mutation
    weight_snapshot = {name: p.detach().clone() for name, p in model.named_parameters()}

    bytes_by_len = {}
    for seq_len in (256, 1024, 2048):
        # Use deterministic token stream with identical prefix so head sharpness classification is consistent
        g = torch.Generator().manual_seed(777)
        token_ids = torch.randint(0, model_cfg.vocab_size, (1, seq_len), generator=g)

        state = crystallize_model_prefill(model, token_ids, config=cryst_cfg, chunk_size=64)
        assert isinstance(state, CrystallizedModelState)
        assert state.total_tokens_seen == seq_len
        assert state.last_logits is not None
        assert state.last_logits.shape == (1, 1, model_cfg.vocab_size)
        assert torch.isfinite(state.last_logits).all()

        # Model has 3 linear_attention layers + 1 full_attention layer
        assert len(state.linear_attn_states) == 3
        assert len(state.full_attn_layers) == 1
        assert len(state.head_reports) == 1

        # Verify zero gradients created and weights untouched
        for name, p in model.named_parameters():
            assert p.grad is None, f"Unexpected gradient on parameter {name}"
            assert torch.equal(p.detach(), weight_snapshot[name])

        bytes_by_len[seq_len] = state.exact_bytes()

    assert bytes_by_len[256] == bytes_by_len[1024] == bytes_by_len[2048]


def test_crystallized_layer_state_gqa_mixed_heads() -> None:
    """CrystallizedAttentionLayerState cleanly partitions GQA heads into sharp (Ward) + diffuse (Carrier)."""
    torch.manual_seed(88)
    cfg = CrystallizedConfig(pin_sink_tokens=1, frontier_tokens=16, ward_atoms=16)
    layer_state = CrystallizedAttentionLayerState(
        layer_idx=3,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        sharp_kv_heads=[0],
        diffuse_kv_heads=[1],
        config=cfg,
    )
    init_bytes = layer_state.exact_bytes()
    assert layer_state.ward_archive is not None
    assert layer_state.carrier is not None

    # Stream 100 tokens (> capacity) in chunks
    for _ in range(4):
        k = torch.randn(1, 2, 25, 16)
        v = torch.randn(1, 2, 25, 16)
        layer_state.update(k, v)

    assert layer_state.total_tokens_seen == 100
    assert layer_state.exact_bytes() == init_bytes

    q = torch.randn(1, 4, 5, 16)
    out = layer_state.attend(q)
    assert out.shape == (1, 4, 5, 16)
    assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# 9. Non-Mutating crystallize_model_query & Exact Equivalence vs Full KV
# ---------------------------------------------------------------------------


def _snapshot_model_state(state: CrystallizedModelState) -> dict:
    snap = {
        "total_tokens_seen": state.total_tokens_seen,
        "exact_bytes": state.exact_bytes(),
        "linear": {
            idx: (s0.detach().clone(), s1.detach().clone())
            for idx, (s0, s1) in state.linear_attn_states.items()
        },
        "full": {},
    }
    for idx, layer in state.full_attn_layers.items():
        layer_snap = {"total_tokens_seen": layer.total_tokens_seen}
        if layer.ward_archive is not None:
            wa = layer.ward_archive
            layer_snap["ward"] = (
                wa.total_tokens_seen,
                wa.active_sink,
                wa.active_atoms,
                wa.active_frontier,
                wa.sink_k.detach().clone(),
                wa.sink_v.detach().clone(),
                wa.atom_k.detach().clone(),
                wa.atom_v.detach().clone(),
                wa.atom_k2.detach().clone(),
                wa.atom_counts.detach().clone(),
                wa.atom_pos.detach().clone(),
                wa.frontier_k.detach().clone(),
                wa.frontier_v.detach().clone(),
                wa.frontier_pos.detach().clone(),
            )
        if layer.carrier is not None:
            ca = layer.carrier
            layer_snap["carrier"] = (
                ca.total_tokens_seen,
                ca.active_sink,
                ca.active_frontier,
                ca.carrier_tokens,
                ca.sink_k.detach().clone(),
                ca.sink_v.detach().clone(),
                ca.frontier_k.detach().clone(),
                ca.frontier_v.detach().clone(),
                ca.kv_state.detach().clone(),
                ca.k_norm_state.detach().clone(),
            )
        snap["full"][idx] = layer_snap
    return snap


def _assert_state_unchanged(state: CrystallizedModelState, snap: dict) -> None:
    assert state.total_tokens_seen == snap["total_tokens_seen"]
    assert state.exact_bytes() == snap["exact_bytes"]
    assert set(state.linear_attn_states.keys()) == set(snap["linear"].keys())
    for idx, (s0, s1) in state.linear_attn_states.items():
        ref0, ref1 = snap["linear"][idx]
        assert torch.equal(s0, ref0)
        assert torch.equal(s1, ref1)
    for idx, layer in state.full_attn_layers.items():
        lsnap = snap["full"][idx]
        assert layer.total_tokens_seen == lsnap["total_tokens_seen"]
        if layer.ward_archive is not None:
            wa = layer.ward_archive
            cur = (
                wa.total_tokens_seen,
                wa.active_sink,
                wa.active_atoms,
                wa.active_frontier,
                wa.sink_k,
                wa.sink_v,
                wa.atom_k,
                wa.atom_v,
                wa.atom_k2,
                wa.atom_counts,
                wa.atom_pos,
                wa.frontier_k,
                wa.frontier_v,
                wa.frontier_pos,
            )
            for a, b in zip(cur, lsnap["ward"]):
                if isinstance(a, torch.Tensor):
                    assert torch.equal(a, b)
                else:
                    assert a == b
        if layer.carrier is not None:
            ca = layer.carrier
            cur = (
                ca.total_tokens_seen,
                ca.active_sink,
                ca.active_frontier,
                ca.carrier_tokens,
                ca.sink_k,
                ca.sink_v,
                ca.frontier_k,
                ca.frontier_v,
                ca.kv_state,
                ca.k_norm_state,
            )
            for a, b in zip(cur, lsnap["carrier"]):
                if isinstance(a, torch.Tensor):
                    assert torch.equal(a, b)
                else:
                    assert a == b


def test_crystallize_model_query_non_mutating_across_repeated_queries() -> None:
    """crystallize_model_query must never mutate archive, carrier, or linear-attention state."""
    torch.manual_seed(303)
    model_cfg = Qwen4HybridMiniConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
    )
    model = Qwen4HybridMiniModel(model_cfg).eval()
    cryst_cfg = CrystallizedConfig(
        pin_sink_tokens=2,
        frontier_tokens=16,
        ward_atoms=16,
        sharpness_threshold=0.35,
    )

    ctx_ids = torch.randint(0, model_cfg.vocab_size, (1, 96))
    q1 = torch.randint(0, model_cfg.vocab_size, (1, 10))
    q2 = torch.randint(0, model_cfg.vocab_size, (1, 6))

    state = crystallize_model_prefill(model, ctx_ids, config=cryst_cfg, chunk_size=32)
    snap = _snapshot_model_state(state)

    logits_q1_first = crystallize_model_query(model, state, q1)
    assert logits_q1_first.shape == (1, 10, model_cfg.vocab_size)
    assert torch.isfinite(logits_q1_first).all()
    _assert_state_unchanged(state, snap)

    logits_q2 = crystallize_model_query(model, state, q2)
    assert logits_q2.shape == (1, 6, model_cfg.vocab_size)
    assert torch.isfinite(logits_q2).all()
    _assert_state_unchanged(state, snap)

    # Repeating q1 (also passing 1D tensor) must produce bitwise identical logits
    logits_q1_second = crystallize_model_query(model, state, q1.squeeze(0))
    assert torch.equal(logits_q1_first, logits_q1_second)
    _assert_state_unchanged(state, snap)


@pytest.mark.parametrize("chunk_size", [16, 64])
def test_crystallize_model_query_exact_match_vs_full_kv(chunk_size: int) -> None:
    """When L_ctx + Q <= S + F + R with all sharp heads, crystallize_model_query matches full KV to atol=1e-4."""
    torch.manual_seed(404)
    model_cfg = Qwen4HybridMiniConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        layer_types=("full_attention", "full_attention"),
    )
    model = Qwen4HybridMiniModel(model_cfg).eval()

    # S=2, F=24, R=32 => S+F+R = 58 >= L_ctx(36) + Q(10) = 46; sharpness_threshold=1.0 => all heads sharp
    cryst_cfg = CrystallizedConfig(
        pin_sink_tokens=2,
        frontier_tokens=24,
        ward_atoms=32,
        sharpness_threshold=1.0,
    )
    ctx_ids = torch.randint(0, model_cfg.vocab_size, (1, 36))
    query_ids = torch.randint(0, model_cfg.vocab_size, (1, 10))
    full_ids = torch.cat([ctx_ids, query_ids], dim=1)

    with torch.no_grad():
        ref_full_logits, _ = model.forward_with_kv(full_ids)
        ref_query_logits = ref_full_logits[:, -query_ids.shape[1] :, :]

    state = crystallize_model_prefill(model, ctx_ids, config=cryst_cfg, chunk_size=chunk_size)
    # Verify all heads were classified as sharp and zero merges occurred
    for layer_state in state.full_attn_layers.values():
        assert layer_state.carrier is None
        assert layer_state.ward_archive is not None
        wa = layer_state.ward_archive
        if wa.active_atoms > 0:
            assert torch.allclose(
                wa.atom_counts[:, : wa.active_atoms],
                torch.ones_like(wa.atom_counts[:, : wa.active_atoms]),
            )

    cryst_query_logits = crystallize_model_query(model, state, query_ids)
    assert cryst_query_logits.shape == ref_query_logits.shape
    assert torch.allclose(cryst_query_logits, ref_query_logits, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 10. CLSV2Engine Crystallized Prefill / Query API & Package Exports
# ---------------------------------------------------------------------------


def test_engine_prefill_and_query_crystallized() -> None:
    """CLSV2Engine exposes zero-gradient prefill_crystallized() / query_crystallized() with config defaults."""
    torch.manual_seed(505)
    model_cfg = Qwen4HybridMiniConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
    )
    model = Qwen4HybridMiniModel(model_cfg).eval()

    cfg = CLSV2Config(
        attention_mode="crystallized",
        pin_sink_tokens=2,
        crystallized_frontier_tokens=24,
        crystallized_ward_atoms=24,
        crystallized_sharpness_threshold=0.40,
        chunk_size=32,
    )
    engine = CLSV2Engine(cfg)

    ctx_ids = torch.randint(0, model_cfg.vocab_size, (1, 80))
    query_ids = torch.randint(0, model_cfg.vocab_size, (1, 8))

    state = engine.prefill_crystallized(model, ctx_ids)
    assert isinstance(state, CrystallizedModelState)
    assert state.total_tokens_seen == 80
    assert state.config.pin_sink_tokens == 2
    assert state.config.frontier_tokens == 24
    assert state.config.ward_atoms == 24
    assert state.config.sharpness_threshold == pytest.approx(0.40)

    snap = _snapshot_model_state(state)
    logits1, ms1 = engine.query_crystallized(model, state, query_ids)
    logits2, ms2 = engine.query_crystallized(model, state, query_ids)

    assert logits1.shape == (1, 8, model_cfg.vocab_size)
    assert torch.isfinite(logits1).all()
    assert ms1 >= 0.0 and ms2 >= 0.0
    assert torch.equal(logits1, logits2)
    _assert_state_unchanged(state, snap)

    # Zero gradients created on model
    for name, p in model.named_parameters():
        assert p.grad is None, f"Unexpected gradient on parameter {name}"

    # Verify top-level package exports and version bump
    assert hybrid_cls_v2.__version__ == "1.5.0"
    for sym in (
        "CrystallizedConfig",
        "HeadSharpnessReport",
        "classify_head_sharpness",
        "FixedStateCarrier",
        "PinnedSinkWardArchive",
        "CrystallizedAttentionLayerState",
        "CrystallizedModelState",
        "crystallize_model_prefill",
        "crystallize_model_query",
        "resolve_adapter_modules",
    ):
        assert hasattr(hybrid_cls_v2, sym), f"Missing top-level export: {sym}"
        assert sym in hybrid_cls_v2.__all__, f"Missing from __all__: {sym}"


# ---------------------------------------------------------------------------
# 11. Default carrier_decay=1.0 & Full Pickle-Free Binary Serialization
# ---------------------------------------------------------------------------


def test_default_carrier_decay_is_undiscounted() -> None:
    """CrystallizedConfig defaults to exact undiscounted carrier_decay=1.0 while allowing < 1.0."""
    cfg_default = CrystallizedConfig()
    assert cfg_default.carrier_decay == 1.0

    cfg_decayed = CrystallizedConfig(carrier_decay=0.95)
    assert cfg_decayed.carrier_decay == pytest.approx(0.95)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_fixed_state_carrier_serialization_roundtrip(dtype: torch.dtype) -> None:
    """FixedStateCarrier.to_bytes() / from_bytes() preserves all tensors, metadata, and attend() outputs bitwise."""
    torch.manual_seed(606)
    h, d_k, d_v = 3, 16, 16
    cfg = CrystallizedConfig(
        pin_sink_tokens=2,
        frontier_tokens=10,
        ward_atoms=8,
        sharpness_threshold=0.40,
        carrier_decay=1.0,
        top1_mass_threshold=0.65,
    )
    carrier = FixedStateCarrier(num_heads=h, head_dim=d_k, value_dim=d_v, config=cfg, dtype=dtype)
    k = torch.randn(h, 48, d_k, dtype=dtype)
    v = torch.randn(h, 48, d_v, dtype=dtype)
    carrier.update(k, v)
    assert carrier.carrier_tokens == 48 - cfg.pin_sink_tokens - cfg.frontier_tokens

    payload = carrier.to_bytes()
    restored = FixedStateCarrier.from_bytes(payload)

    assert restored.num_heads == carrier.num_heads
    assert restored.head_dim == carrier.head_dim
    assert restored.value_dim == carrier.value_dim
    assert restored.dtype == carrier.dtype
    assert restored.active_sink == carrier.active_sink
    assert restored.active_frontier == carrier.active_frontier
    assert restored.carrier_tokens == carrier.carrier_tokens
    assert restored.total_tokens_seen == carrier.total_tokens_seen
    assert restored.config.carrier_decay == pytest.approx(cfg.carrier_decay)
    assert restored.config.top1_mass_threshold == pytest.approx(cfg.top1_mass_threshold)
    assert restored.exact_bytes() == carrier.exact_bytes()

    assert torch.equal(restored.sink_k, carrier.sink_k)
    assert torch.equal(restored.sink_v, carrier.sink_v)
    assert torch.equal(restored.frontier_k, carrier.frontier_k)
    assert torch.equal(restored.frontier_v, carrier.frontier_v)
    assert torch.equal(restored.kv_state, carrier.kv_state)
    assert torch.equal(restored.k_norm_state, carrier.k_norm_state)

    q = torch.randn(1, h, 4, d_k, dtype=dtype)
    assert torch.equal(restored.attend(q), carrier.attend(q))


def test_crystallized_model_state_serialization_bit_identical_query() -> None:
    """CrystallizedModelState.to_bytes() / from_bytes() produces bit-identical query logits."""
    torch.manual_seed(707)
    model_cfg = Qwen4HybridMiniConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
    )
    model = Qwen4HybridMiniModel(model_cfg).eval()
    cryst_cfg = CrystallizedConfig(
        pin_sink_tokens=2,
        frontier_tokens=16,
        ward_atoms=16,
        sharpness_threshold=0.35,
        carrier_decay=1.0,
    )

    ctx_ids = torch.randint(0, model_cfg.vocab_size, (1, 96))
    query_ids = torch.randint(0, model_cfg.vocab_size, (1, 10))

    state = crystallize_model_prefill(model, ctx_ids, config=cryst_cfg, chunk_size=32)
    payload = state.to_bytes()
    restored = CrystallizedModelState.from_bytes(payload)

    assert restored.total_tokens_seen == state.total_tokens_seen
    assert restored.exact_bytes() == state.exact_bytes()
    assert set(restored.full_attn_layers.keys()) == set(state.full_attn_layers.keys())
    assert set(restored.linear_attn_states.keys()) == set(state.linear_attn_states.keys())
    assert restored.config.carrier_decay == pytest.approx(cryst_cfg.carrier_decay)

    logits_orig = crystallize_model_query(model, state, query_ids)
    logits_restored = crystallize_model_query(model, restored, query_ids)
    assert torch.equal(logits_orig, logits_restored)


# ---------------------------------------------------------------------------
# 12. Incremental Streaming Continuation (crystallize_model_append)
# ---------------------------------------------------------------------------


def test_crystallize_model_append_immutability_and_exact_parity() -> None:
    """crystallize_model_append preserves base state immutably and matches single-pass prefill within capacity."""
    torch.manual_seed(808)
    # 1. Hybrid 3:1 linear + full attention model (aligned chunk boundary)
    model_cfg = Qwen4HybridMiniConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
    )
    model = Qwen4HybridMiniModel(model_cfg).eval()

    # S=2, F=24, R=40 => S+F+R = 66 >= len(ctx1) + len(ctx2) = 56; sharpness_threshold=1.0 => all sharp
    cryst_cfg = CrystallizedConfig(
        pin_sink_tokens=2,
        frontier_tokens=24,
        ward_atoms=40,
        sharpness_threshold=1.0,
    )
    ctx1 = torch.randint(0, model_cfg.vocab_size, (1, 32))
    ctx2 = torch.randint(0, model_cfg.vocab_size, (1, 24))
    query_ids = torch.randint(0, model_cfg.vocab_size, (1, 8))

    base_state = crystallize_model_prefill(model, ctx1, config=cryst_cfg, chunk_size=16)
    base_snap = _snapshot_model_state(base_state)

    appended_state = crystallize_model_append(model, base_state, ctx2, chunk_size=16)
    # Base state must remain strictly immutable
    _assert_state_unchanged(base_state, base_snap)

    single_pass_state = crystallize_model_prefill(
        model, torch.cat([ctx1, ctx2], dim=1), config=cryst_cfg, chunk_size=16
    )

    assert appended_state.total_tokens_seen == single_pass_state.total_tokens_seen == 56
    assert appended_state.last_logits is not None
    assert single_pass_state.last_logits is not None
    assert torch.allclose(appended_state.last_logits, single_pass_state.last_logits, atol=1e-4, rtol=1e-4)

    logits_appended = crystallize_model_query(model, appended_state, query_ids)
    logits_single = crystallize_model_query(model, single_pass_state, query_ids)
    assert torch.allclose(logits_appended, logits_single, atol=1e-4, rtol=1e-4)

    # 2. Full-attention model with arbitrary (non-multiple) chunk boundaries
    full_cfg = Qwen4HybridMiniConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        layer_types=("full_attention", "full_attention"),
    )
    full_model = Qwen4HybridMiniModel(full_cfg).eval()
    c1 = torch.randint(0, full_cfg.vocab_size, (1, 27))
    c2 = torch.randint(0, full_cfg.vocab_size, (1, 21))
    s_base = crystallize_model_prefill(full_model, c1, config=cryst_cfg, chunk_size=16)
    s_app = crystallize_model_append(full_model, s_base, c2, chunk_size=16)
    s_one = crystallize_model_prefill(full_model, torch.cat([c1, c2], dim=1), config=cryst_cfg, chunk_size=16)
    assert s_app.total_tokens_seen == s_one.total_tokens_seen == 48
    assert torch.allclose(
        crystallize_model_query(full_model, s_app, query_ids),
        crystallize_model_query(full_model, s_one, query_ids),
        atol=1e-4,
        rtol=1e-4,
    )


# ---------------------------------------------------------------------------
# 13. HuggingFace CausalLM Compatibility (model.model.layers layout)
# ---------------------------------------------------------------------------


class _MockHFConfig:
    def __init__(
        self,
        vocab_size: int = 128,
        hidden_size: int = 64,
        num_hidden_layers: int = 2,
        num_attention_heads: int = 4,
        num_key_value_heads: int = 2,
        intermediate_size: int = 128,
        rope_theta: float = 10000.0,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = hidden_size // num_attention_heads
        self.intermediate_size = intermediate_size
        self.rope_theta = rope_theta


class _MockHFSelfAttn(nn.Module):
    """Standard HF-style self_attn (metadata read from model.config, no custom n_heads attrs)."""

    def __init__(self, cfg: _MockHFConfig) -> None:
        super().__init__()
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size, bias=False)
        self._cfg = cfg

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, None]:
        bsz, seq_len, _ = hidden_states.shape
        n_h = self._cfg.num_attention_heads
        n_kv = self._cfg.num_key_value_heads
        d = self._cfg.head_dim
        q = self.q_proj(hidden_states).view(bsz, seq_len, n_h, d).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, seq_len, n_kv, d).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, n_kv, d).transpose(1, 2)
        q = _apply_rope(q, 0, self._cfg.rope_theta)
        k = _apply_rope(k, 0, self._cfg.rope_theta)
        if n_kv != n_h:
            rep = n_h // n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, n_h * d)
        return self.o_proj(out), None


class _MockHFLayer(nn.Module):
    def __init__(self, cfg: _MockHFConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size)
        self.self_attn = _MockHFSelfAttn(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False),
        )


class _MockHFBackbone(nn.Module):
    def __init__(self, cfg: _MockHFConfig) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([_MockHFLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size)


class _MockHFCausalLM(nn.Module):
    """Minimal HuggingFace-style CausalLM exposing `config`, `model.{embed_tokens,layers,norm}`, and `lm_head`."""

    def __init__(self, cfg: _MockHFConfig) -> None:
        super().__init__()
        self.config = cfg
        self.model = _MockHFBackbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward_full(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            attn_out, _ = layer.self_attn(layer.input_layernorm(x))
            x = x + attn_out
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.lm_head(self.model.norm(x))


def test_hf_causallm_prefill_query_and_append() -> None:
    """Mock HF-style model.model.layers CausalLM works seamlessly with prefill, query, and append."""
    torch.manual_seed(909)
    hf_cfg = _MockHFConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        rope_theta=10000.0,
    )
    hf_model = _MockHFCausalLM(hf_cfg).eval()

    # S=2, F=24, R=32 => S+F+R = 58 >= 20 + 16 + 8 = 44; all sharp for exact match check
    cryst_cfg = CrystallizedConfig(
        pin_sink_tokens=2,
        frontier_tokens=24,
        ward_atoms=32,
        sharpness_threshold=1.0,
    )
    ctx1 = torch.randint(0, hf_cfg.vocab_size, (1, 20))
    ctx2 = torch.randint(0, hf_cfg.vocab_size, (1, 16))
    query_ids = torch.randint(0, hf_cfg.vocab_size, (1, 8))
    full_ids = torch.cat([ctx1, ctx2, query_ids], dim=1)

    with torch.no_grad():
        ref_logits = hf_model.forward_full(full_ids)[:, -query_ids.shape[1] :, :]

    state1 = crystallize_model_prefill(hf_model, ctx1, config=cryst_cfg, chunk_size=12)
    assert state1.total_tokens_seen == 20
    assert len(state1.full_attn_layers) == 2
    assert len(state1.linear_attn_states) == 0

    state2 = crystallize_model_append(hf_model, state1, ctx2, chunk_size=12)
    assert state1.total_tokens_seen == 20
    assert state2.total_tokens_seen == 36

    logits = crystallize_model_query(hf_model, state2, query_ids)
    assert logits.shape == ref_logits.shape
    assert torch.allclose(logits, ref_logits, atol=1e-4, rtol=1e-4)

    # Also verify binary round-trip on the HF CausalLM state
    restored = CrystallizedModelState.from_bytes(state2.to_bytes())
    assert torch.equal(crystallize_model_query(hf_model, restored, query_ids), logits)


# ---------------------------------------------------------------------------
# 14. v1.4.0: Pre-RoPE Ward Keys (Exactness & Anti-Phase Preservation)
# ---------------------------------------------------------------------------


def test_pre_rope_ward_exactness_and_phase_preservation() -> None:
    """Pre-RoPE Ward matches Full KV within capacity (atol=1e-4) and prevents RoPE phase cancellation on merge."""
    torch.manual_seed(1401)
    # 1. Model-level exactness vs Full KV with use_pre_rope_ward=True
    model_cfg = Qwen4HybridMiniConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        rope_theta=10000.0,
        layer_types=("full_attention", "full_attention"),
    )
    model = Qwen4HybridMiniModel(model_cfg).eval()
    cryst_cfg = CrystallizedConfig(
        pin_sink_tokens=2,
        frontier_tokens=20,
        ward_atoms=32,
        sharpness_threshold=1.0,
        use_pre_rope_ward=True,
    )
    ctx_ids = torch.randint(0, model_cfg.vocab_size, (1, 34))
    query_ids = torch.randint(0, model_cfg.vocab_size, (1, 8))
    full_ids = torch.cat([ctx_ids, query_ids], dim=1)

    with torch.no_grad():
        ref_logits, _ = model.forward_with_kv(full_ids)
        ref_query_logits = ref_logits[:, -query_ids.shape[1] :, :]

    state = crystallize_model_prefill(model, ctx_ids, config=cryst_cfg, chunk_size=12)
    for layer_state in state.full_attn_layers.values():
        assert layer_state.rope_theta == pytest.approx(10000.0)
        assert layer_state.ward_archive is not None
        assert layer_state.ward_archive.rope_theta == pytest.approx(10000.0)

    logits = crystallize_model_query(model, state, query_ids)
    assert torch.allclose(logits, ref_query_logits, atol=1e-4, rtol=1e-4)

    # Serialization must preserve rope_theta and produce bit-identical logits
    restored = CrystallizedModelState.from_bytes(state.to_bytes())
    for layer_state in restored.full_attn_layers.values():
        assert layer_state.rope_theta == pytest.approx(10000.0)
        assert layer_state.ward_archive is not None
        assert layer_state.ward_archive.rope_theta == pytest.approx(10000.0)
    assert torch.equal(crystallize_model_query(model, restored, query_ids), logits)

    # 2. Anti-phase cancellation test: merging identical pre-RoPE keys across positions 0..5 (~2*pi rad
    # for dim pair 0 where inv_freq = 1.0). Post-RoPE averaging cancels the vector norm (< 0.5),
    # whereas pre-RoPE Ward preserves the exact key norm (4.0) and rotates cleanly at the mean position!
    h, d = 1, 8
    theta = 10000.0
    k_base = torch.zeros(1, h, 1, d)
    k_base[:, :, :, 0] = 4.0
    cfg_pre = CrystallizedConfig(pin_sink_tokens=0, frontier_tokens=0, ward_atoms=1, use_pre_rope_ward=True)
    cfg_post = CrystallizedConfig(pin_sink_tokens=0, frontier_tokens=0, ward_atoms=1, use_pre_rope_ward=False)

    k_ident_pre = k_base.expand(1, h, 6, d).clone()
    k_ident_post = _apply_rope(k_ident_pre, 0, theta)
    v_ident = torch.ones(1, h, 6, d)

    arch_pre = PinnedSinkWardArchive(num_heads=h, head_dim=d, config=cfg_pre, rope_theta=theta)
    arch_post = PinnedSinkWardArchive(num_heads=h, head_dim=d, config=cfg_post, rope_theta=None)

    arch_pre.update(k_ident_pre, v_ident)
    arch_post.update(k_ident_post, v_ident)

    # Pre-RoPE atom retains exact norm 4.0, whereas post-RoPE atom norm collapses (< 0.5) due to phase cancellation
    pre_norm = float(arch_pre.atom_k[0, 0].norm().item())
    post_norm = float(arch_post.atom_k[0, 0].norm().item())
    assert pre_norm == pytest.approx(4.0, abs=1e-4)
    assert post_norm < 0.5
    assert arch_pre.atom_pos[0, 0].item() == pytest.approx(2.5, abs=1e-4)


# ---------------------------------------------------------------------------
# 15. v1.4.0: Noise-Gated Crystallized Streaming (noise_mask)
# ---------------------------------------------------------------------------


def test_noise_mask_skips_pure_noise_and_filters_mixed_chunks() -> None:
    """noise_mask skips state updates on pure noise chunks and filters noise tokens in mixed chunks."""
    torch.manual_seed(1402)
    model_cfg = Qwen4HybridMiniConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
    )
    model = Qwen4HybridMiniModel(model_cfg).eval()
    cryst_cfg = CrystallizedConfig(
        pin_sink_tokens=2,
        frontier_tokens=16,
        ward_atoms=16,
        sharpness_threshold=0.35,
    )

    clean_ctx = torch.randint(0, model_cfg.vocab_size, (1, 32))
    noise_ctx = torch.randint(0, model_cfg.vocab_size, (1, 40))
    query_ids = torch.randint(0, model_cfg.vocab_size, (1, 6))

    base_state = crystallize_model_prefill(model, clean_ctx, config=cryst_cfg, chunk_size=16)
    snap = _snapshot_model_state(base_state)
    logits_before = crystallize_model_query(model, base_state, query_ids)

    # 1. Pure noise append: state tensors and total_tokens_seen must remain untouched; noise_tokens_skipped == 40
    pure_noise_mask = torch.ones(40, dtype=torch.bool)
    after_noise = crystallize_model_append(
        model, base_state, noise_ctx, chunk_size=16, noise_mask=pure_noise_mask
    )
    assert after_noise.noise_tokens_skipped == 40
    _assert_state_unchanged(after_noise, snap)
    logits_after = crystallize_model_query(model, after_noise, query_ids)
    assert torch.equal(logits_before, logits_after)

    # 2. Mixed chunk prefill: 12 signal + 20 noise tokens in 32-token stream
    mixed_ids = torch.randint(0, model_cfg.vocab_size, (1, 32))
    mixed_mask = torch.zeros(32, dtype=torch.bool)
    mixed_mask[8:16] = True   # 8 noise in first 16-token chunk (mixed)
    mixed_mask[16:28] = True  # 12 noise in second 16-token chunk (mixed)
    mixed_state = crystallize_model_prefill(model, mixed_ids, config=cryst_cfg, chunk_size=16, noise_mask=mixed_mask)
    assert mixed_state.noise_tokens_skipped == 20
    assert mixed_state.total_tokens_seen == 12
    for layer_state in mixed_state.full_attn_layers.values():
        assert layer_state.total_tokens_seen == 12

    # Serialization preserves noise_tokens_skipped
    restored = CrystallizedModelState.from_bytes(mixed_state.to_bytes())
    assert restored.noise_tokens_skipped == 20
    assert restored.total_tokens_seen == 12


# ---------------------------------------------------------------------------
# 16. v1.4.0: Cold Ward Atom Quantization (INT8 & INT4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [8, 4])
def test_cold_ward_atom_quantization_roundtrip(bits: int) -> None:
    """INT8 and INT4 cold Ward atom quantization shrinks payload size while keeping sink/frontier exact and logits close."""
    torch.manual_seed(1403)
    model_cfg = Qwen4HybridMiniConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
    )
    model = Qwen4HybridMiniModel(model_cfg).eval()
    cryst_cfg = CrystallizedConfig(
        pin_sink_tokens=2,
        frontier_tokens=16,
        ward_atoms=32,
        sharpness_threshold=1.0,  # ensure Ward archive is populated
    )
    ctx_ids = torch.randint(0, model_cfg.vocab_size, (1, 128))
    query_ids = torch.randint(0, model_cfg.vocab_size, (1, 8))

    state = crystallize_model_prefill(model, ctx_ids, config=cryst_cfg, chunk_size=32)
    raw_bytes = state.to_bytes()
    quant_bytes = state.to_bytes(quantize_atoms_bits=bits)
    assert len(quant_bytes) < len(raw_bytes)

    if bits == 4:
        int8_bytes = state.to_bytes(quantize_atoms_bits=8)
        assert len(quant_bytes) < len(int8_bytes) < len(raw_bytes)

    restored = CrystallizedModelState.from_bytes(quant_bytes)
    assert restored.total_tokens_seen == state.total_tokens_seen

    # Sink and frontier must remain bitwise exact
    for idx, orig_layer in state.full_attn_layers.items():
        rest_layer = restored.full_attn_layers[idx]
        assert orig_layer.ward_archive is not None and rest_layer.ward_archive is not None
        assert torch.equal(rest_layer.ward_archive.sink_k, orig_layer.ward_archive.sink_k)
        assert torch.equal(rest_layer.ward_archive.sink_v, orig_layer.ward_archive.sink_v)
        assert torch.equal(rest_layer.ward_archive.frontier_k, orig_layer.ward_archive.frontier_k)
        assert torch.equal(rest_layer.ward_archive.frontier_v, orig_layer.ward_archive.frontier_v)
        assert torch.equal(rest_layer.ward_archive.atom_counts, orig_layer.ward_archive.atom_counts)
        assert torch.equal(rest_layer.ward_archive.atom_pos, orig_layer.ward_archive.atom_pos)

    logits_orig = crystallize_model_query(model, state, query_ids)
    logits_quant = crystallize_model_query(model, restored, query_ids)
    max_diff = float((logits_orig - logits_quant).abs().max().item())
    tol = 0.05 if bits == 8 else 0.35
    assert max_diff < tol, f"Quantized ({bits}-bit) logits drifted too far: max_diff={max_diff}"


# ---------------------------------------------------------------------------
# 17. v1.4.0: Per-Repo HMAC-SHA256 Authentication (CMSA Envelope)
# ---------------------------------------------------------------------------


def test_crystallized_model_state_hmac_auth_and_cross_repo_rejection() -> None:
    """CMSA HMAC-SHA256 envelope detects tampering, missing/wrong keys, and cross-repo substitution."""
    torch.manual_seed(1404)
    model_cfg = Qwen4HybridMiniConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
    )
    model = Qwen4HybridMiniModel(model_cfg).eval()
    cryst_cfg = CrystallizedConfig(pin_sink_tokens=2, frontier_tokens=16, ward_atoms=16)
    ctx_ids = torch.randint(0, model_cfg.vocab_size, (1, 48))
    query_ids = torch.randint(0, model_cfg.vocab_size, (1, 6))

    state = crystallize_model_prefill(model, ctx_ids, config=cryst_cfg, chunk_size=16)
    key = b"test-hmac-secret-key-2026"
    signed = state.to_bytes(repo_id="org/repo-alpha", hmac_key=key)
    assert signed[:4] == b"CMSA"

    # Valid round-trip with matching repo_id and key
    restored = CrystallizedModelState.from_bytes(signed, expected_repo_id="org/repo-alpha", hmac_key=key)
    assert torch.equal(
        crystallize_model_query(model, state, query_ids),
        crystallize_model_query(model, restored, query_ids),
    )

    # Missing hmac_key rejected
    with pytest.raises(ValueError, match="hmac_key"):
        CrystallizedModelState.from_bytes(signed)

    # Wrong hmac_key rejected
    with pytest.raises(ValueError, match="HMAC"):
        CrystallizedModelState.from_bytes(signed, expected_repo_id="org/repo-alpha", hmac_key=b"wrong-key")

    # Cross-repo substitution rejected
    with pytest.raises(ValueError, match="Repository ID mismatch"):
        CrystallizedModelState.from_bytes(signed, expected_repo_id="org/repo-beta", hmac_key=key)

    # Bit-flip tampering in payload rejected
    tampered = bytearray(signed)
    tampered[-1] ^= 0x01
    with pytest.raises(ValueError, match="HMAC"):
        CrystallizedModelState.from_bytes(bytes(tampered), expected_repo_id="org/repo-alpha", hmac_key=key)

    # Unsigned CMST remains 100% backwards-compatible
    unsigned = state.to_bytes()
    assert unsigned[:4] == b"CMST"
    restored_unsigned = CrystallizedModelState.from_bytes(unsigned)
    assert restored_unsigned.total_tokens_seen == state.total_tokens_seen


# ---------------------------------------------------------------------------
# 18. v1.4.0: Batched Queries (B >= 1) in crystallize_model_query
# ---------------------------------------------------------------------------


def test_crystallize_model_query_batched_parity_and_non_mutating() -> None:
    """Batched B=4 crystallize_model_query matches B=1 elementwise (atol=1e-5) without mutating state."""
    torch.manual_seed(1405)
    model_cfg = Qwen4HybridMiniConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
    )
    model = Qwen4HybridMiniModel(model_cfg).eval()
    cryst_cfg = CrystallizedConfig(
        pin_sink_tokens=2,
        frontier_tokens=16,
        ward_atoms=16,
        sharpness_threshold=0.35,
    )

    ctx_ids = torch.randint(0, model_cfg.vocab_size, (1, 80))
    batch_queries = torch.randint(0, model_cfg.vocab_size, (4, 10))

    state = crystallize_model_prefill(model, ctx_ids, config=cryst_cfg, chunk_size=32)
    snap = _snapshot_model_state(state)

    logits_batched = crystallize_model_query(model, state, batch_queries)
    assert logits_batched.shape == (4, 10, model_cfg.vocab_size)
    assert torch.isfinite(logits_batched).all()
    _assert_state_unchanged(state, snap)

    for b in range(4):
        logits_single = crystallize_model_query(model, state, batch_queries[b : b + 1])
        assert torch.allclose(logits_batched[b : b + 1], logits_single, atol=1e-5, rtol=1e-5)
    _assert_state_unchanged(state, snap)


# ---------------------------------------------------------------------------
# 19. v1.5.0: 2nd-Order Cumulant Variance Correction (Delta_b)
# ---------------------------------------------------------------------------


def test_ward_cumulant_delta_reduces_error_on_high_variance_clusters() -> None:
    """2nd-order cumulant delta_b reduces error on high-variance clusters while preserving exactness & round-trip."""
    torch.manual_seed(1501)
    h, d = 2, 16
    n_cluster = 32

    # Build two clusters with identical mean key (0) and equal count (32), separated in value space
    # so Ward merges all A tokens into 1 atom and all B tokens into 1 atom:
    #   Cluster A: high variance along dim 0 (+1.5 / -1.5 -> mean=0, var=2.25), v=+10
    #   Cluster B: zero variance (all 0.0 -> mean=0, var=0.0), v=-10
    k_sink = torch.zeros(h, 1, d)
    v_sink = torch.zeros(h, 1, d)

    k_a = torch.zeros(h, n_cluster, d)
    signs = torch.where(torch.arange(n_cluster) % 2 == 0, 1.5, -1.5)
    k_a[:, :, 0] = signs.unsqueeze(0)
    v_a = torch.full((h, n_cluster, d), 10.0)

    k_b = torch.zeros(h, n_cluster, d)
    v_b = torch.full((h, n_cluster, d), -10.0)

    k_front = torch.zeros(h, 2, d)
    v_front = torch.zeros(h, 2, d)

    k_all = torch.cat([k_sink, k_a, k_b, k_front], dim=1)
    v_all = torch.cat([v_sink, v_a, v_b, v_front], dim=1)

    cfg_delta = CrystallizedConfig(
        pin_sink_tokens=1, frontier_tokens=2, ward_atoms=2, use_cumulant_delta=True
    )
    cfg_no_delta = CrystallizedConfig(
        pin_sink_tokens=1, frontier_tokens=2, ward_atoms=2, use_cumulant_delta=False
    )

    arch_delta = PinnedSinkWardArchive(num_heads=h, head_dim=d, config=cfg_delta)
    arch_no_delta = PinnedSinkWardArchive(num_heads=h, head_dim=d, config=cfg_no_delta)
    arch_delta.update(k_all, v_all)
    arch_no_delta.update(k_all, v_all)

    # Query aligned with high-variance dimension 0
    q = torch.zeros(1, h, 1, d)
    q[:, :, :, 0] = 3.0

    ref_out = F.scaled_dot_product_attention(q, k_all.unsqueeze(0), v_all.unsqueeze(0), is_causal=False)
    out_delta = arch_delta.attend(q)
    out_no_delta = arch_no_delta.attend(q)

    err_delta = float((out_delta - ref_out).abs().max().item())
    err_no_delta = float((out_no_delta - ref_out).abs().max().item())
    assert err_delta < err_no_delta * 0.25, f"Expected cumulant delta to cut error: {err_delta} vs {err_no_delta}"

    # Verify attend_with_query_kv also benefits identically
    k_q = torch.zeros(1, h, 1, d)
    v_q = torch.zeros(1, h, 1, d)
    ref_q = F.scaled_dot_product_attention(
        q,
        torch.cat([k_all.unsqueeze(0), k_q], dim=2),
        torch.cat([v_all.unsqueeze(0), v_q], dim=2),
        is_causal=False,
    )
    out_q_delta = arch_delta.attend_with_query_kv(q, k_q, v_q)
    out_q_no_delta = arch_no_delta.attend_with_query_kv(q, k_q, v_q)
    assert float((out_q_delta - ref_q).abs().max().item()) < float((out_q_no_delta - ref_q).abs().max().item()) * 0.25

    # Verify pre-RoPE rotated diagonal variance path with rope_theta=10000.0
    # Use a low-frequency dim pair (dim = d // 2 - 1) so intra-cluster RoPE phase spread is negligible
    theta = 10000.0
    k_rope_all = k_all.clone()
    k_rope_all[:, :, 0] = 0.0
    low_dim = d // 2 - 1
    k_rope_all[:, 1 : 1 + n_cluster, low_dim] = signs.unsqueeze(0)
    arch_rope_delta = PinnedSinkWardArchive(num_heads=h, head_dim=d, config=cfg_delta, rope_theta=theta)
    arch_rope_no_delta = PinnedSinkWardArchive(num_heads=h, head_dim=d, config=cfg_no_delta, rope_theta=theta)
    arch_rope_delta.update(k_rope_all, v_all)
    arch_rope_no_delta.update(k_rope_all, v_all)

    q_pre = torch.zeros(1, h, 1, d)
    q_pre[:, :, :, low_dim] = 3.0
    q_rot = _apply_rope(q_pre, k_rope_all.shape[1], theta)
    k_rot_ref = _apply_rope(k_rope_all.unsqueeze(0), 0, theta)
    ref_rope = F.scaled_dot_product_attention(q_rot, k_rot_ref, v_all.unsqueeze(0), is_causal=False)
    err_rope_delta = float((arch_rope_delta.attend(q_rot) - ref_rope).abs().max().item())
    err_rope_no_delta = float((arch_rope_no_delta.attend(q_rot) - ref_rope).abs().max().item())
    assert err_rope_delta < err_rope_no_delta * 0.25

    # Exactness (atol=1e-5) for unmerged tokens (L <= S + F + R): var_k == 0 -> delta_b == 0
    l_unmerged = 24
    cfg_exact = CrystallizedConfig(
        pin_sink_tokens=2, frontier_tokens=10, ward_atoms=16, use_cumulant_delta=True
    )
    k_ex = torch.randn(1, h, l_unmerged, d)
    v_ex = torch.randn(1, h, l_unmerged, d)
    q_ex = torch.randn(1, h, l_unmerged, d)
    arch_exact = PinnedSinkWardArchive(num_heads=h, head_dim=d, config=cfg_exact)
    arch_exact.update(k_ex, v_ex)
    var_unmerged = (
        arch_exact.atom_k2[:, : arch_exact.active_atoms]
        - arch_exact.atom_k[:, : arch_exact.active_atoms].float().pow(2)
    ).abs().max().item()
    assert var_unmerged < 1e-6
    out_exact = arch_exact.attend(q_ex, query_pos=torch.arange(l_unmerged, dtype=torch.float32))
    ref_exact = F.scaled_dot_product_attention(q_ex, k_ex, v_ex, is_causal=True)
    assert torch.allclose(out_exact, ref_exact, atol=1e-5, rtol=1e-5)

    # Serialization v3 round-trip & clone parity preserve atom_k2, use_cumulant_delta, and outputs bitwise
    restored = PinnedSinkWardArchive.from_bytes(arch_delta.to_bytes())
    assert restored.config.use_cumulant_delta is True
    assert restored.exact_bytes() == arch_delta.exact_bytes()
    assert torch.equal(restored.atom_k2, arch_delta.atom_k2)
    assert torch.equal(restored.attend(q), out_delta)

    restored_off = PinnedSinkWardArchive.from_bytes(arch_no_delta.to_bytes())
    assert restored_off.config.use_cumulant_delta is False
    assert torch.equal(restored_off.attend(q), out_no_delta)

    cloned = arch_delta.clone()
    assert torch.equal(cloned.atom_k2, arch_delta.atom_k2)
    assert torch.equal(cloned.attend(q), out_delta)


