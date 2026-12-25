# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Comprehensive tests for Crystallized Attention (O(1) Fixed-State Carriers & Pinned-Sink Ward Archives)."""

from __future__ import annotations

import math

import pytest
import torch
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
    crystallize_model_prefill,
    crystallize_model_query,
)
from hybrid_cls_v2.engine import CLSV2Engine
from hybrid_cls_v2.model_compat import Qwen4HybridMiniConfig, Qwen4HybridMiniModel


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
    assert restored.exact_bytes() == archive.exact_bytes()

    assert torch.equal(restored.sink_k, archive.sink_k)
    assert torch.equal(restored.sink_v, archive.sink_v)
    assert torch.equal(restored.atom_k, archive.atom_k)
    assert torch.equal(restored.atom_v, archive.atom_v)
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
    assert hybrid_cls_v2.__version__ == "1.3.0"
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
