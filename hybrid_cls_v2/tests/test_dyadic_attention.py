# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Comprehensive tests for 2nd-Order Dyadic Cumulant + Low-Frequency Pi_B Block-Retrieved Attention."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from hybrid_cls_v2.dyadic_attention import (
    DyadicAttentionConfig,
    DyadicBlockArchive,
    DyadicModelState,
    apply_rope_delta,
    dyadic_model_append,
    dyadic_model_prefill,
    dyadic_model_query,
    low_freq_subspace_mask,
    uniform_quantize,
)
from hybrid_cls_v2.model_compat import (
    Qwen4HybridMiniConfig,
    Qwen4HybridMiniModel,
    _apply_rope,
)


def _exact_causal_rope_attention(
    q_raw: torch.Tensor,  # [B, H_q, D] pre-RoPE at t_pos
    k_raw: torch.Tensor,  # [H_kv, T, D] pre-RoPE for positions 0..T-1
    v: torch.Tensor,      # [H_kv, T, D]
    t_pos: int,
    theta: float = 10000.0,
) -> torch.Tensor:
    """Reference exact causal RoPE softmax attention for a single query at `t_pos`."""
    bsz, h_q, d = q_raw.shape
    h_kv, t_len, _ = k_raw.shape
    n_rep = h_q // h_kv
    valid_t = min(t_len, t_pos + 1)

    k_sub = k_raw[:, :valid_t, :]
    v_sub = v[:, :valid_t, :]
    k_pos = torch.arange(0, valid_t, device=q_raw.device, dtype=torch.float32)

    q_rot = apply_rope_delta(q_raw, float(t_pos), theta=theta).float()  # [B, H_q, D]
    k_rot = apply_rope_delta(k_sub, k_pos, theta=theta).float()         # [H_kv, valid_t, D]
    if n_rep > 1:
        k_rot = k_rot.repeat_interleave(n_rep, dim=0)
        v_sub = v_sub.repeat_interleave(n_rep, dim=0)

    logits = torch.einsum("bhd,htd->bht", q_rot, k_rot) / math.sqrt(float(d))
    weights = F.softmax(logits, dim=-1)
    out = torch.einsum("bht,htd->bhd", weights, v_sub.float())
    return out.to(dtype=q_raw.dtype)


# ---------------------------------------------------------------------------
# 1. Exact Mathematical Primitives
# ---------------------------------------------------------------------------


def test_apply_rope_delta_group_properties_and_compat():
    torch.manual_seed(42)
    x = torch.randn(2, 4, 13, 32)
    pos_offset = 7
    positions = torch.arange(pos_offset, pos_offset + 13, dtype=torch.float32)

    # Exact match with model_compat._apply_rope
    ref = _apply_rope(x, pos_offset=pos_offset, theta=10000.0)
    got = apply_rope_delta(x, positions, theta=10000.0)
    assert torch.allclose(got, ref, atol=1e-6)

    # Exact inverse: R(-p) R(p) = I
    inv = apply_rope_delta(got, -positions, theta=10000.0)
    assert torch.allclose(inv, x, atol=1e-5)

    # Group homomorphism: R(a) R(b) = R(a + b)
    a, b = 11.25, -4.75
    ab_seq = apply_rope_delta(apply_rope_delta(x, b, theta=10000.0), a, theta=10000.0)
    ab_direct = apply_rope_delta(x, a + b, theta=10000.0)
    assert torch.allclose(ab_seq, ab_direct, atol=1e-5)

    # Relative inner-product invariance: <R(a) q, R(b) k> == <R(a - b) q, k>
    q = torch.randn(4, 32)
    k = torch.randn(4, 32)
    lhs = (apply_rope_delta(q, a) * apply_rope_delta(k, b)).sum(dim=-1)
    rhs = (apply_rope_delta(q, a - b) * k).sum(dim=-1)
    assert torch.allclose(lhs, rhs, atol=1e-5)


def test_uniform_quantize_exact_and_constant_vector():
    torch.manual_seed(0)
    x = torch.randn(8, 32)
    q3 = uniform_quantize(x, bits=3)
    q4 = uniform_quantize(x, bits=4)

    assert q3.shape == x.shape
    assert torch.isfinite(q3).all()
    assert torch.isfinite(q4).all()
    # Higher bit width strictly reduces quantization MSE
    err3 = (x - q3).pow(2).mean().item()
    err4 = (x - q4).pow(2).mean().item()
    assert err4 < err3

    # Constant vectors must reconstruct exactly without NaN
    const = torch.full((4, 16), 3.14159)
    const_q = uniform_quantize(const, bits=3)
    assert torch.isfinite(const_q).all()
    assert torch.allclose(const_q, const, atol=1e-6)

    zeros = torch.zeros(3, 16)
    zeros_q = uniform_quantize(zeros, bits=4)
    assert torch.isfinite(zeros_q).all()
    assert torch.equal(zeros_q, zeros)


def test_low_freq_subspace_mask():
    head_dim = 64
    block_size = 16
    theta = 10000.0
    mask = low_freq_subspace_mask(head_dim, block_size, theta=theta)
    assert mask.shape == (head_dim,)
    assert mask.dtype == torch.bool
    # Paired symmetry (m, m + d/2)
    half = head_dim // 2
    assert torch.equal(mask[:half], mask[half:])
    # Highest frequency m=0 has theta_0=1.0 -> 1.0 * 15 >= pi/2 -> False
    assert not bool(mask[0].item())
    # Lowest frequency m=half-1 has theta ~ 1e-4 -> True
    assert bool(mask[half - 1].item())
    # Larger block_size -> subset of low-frequency coordinates
    mask_large = low_freq_subspace_mask(head_dim, block_size=64, theta=theta)
    assert int(mask_large.sum().item()) <= int(mask.sum().item())
    assert bool(((~mask) & mask_large).any().item()) is False


# ---------------------------------------------------------------------------
# 2. Token Conservation & Dyadic Carry-Chain Bound
# ---------------------------------------------------------------------------


def test_token_conservation_and_dyadic_bound():
    torch.manual_seed(7)
    cfg = DyadicAttentionConfig(
        sink_tokens=4,
        block_size=8,
        hot_blocks=3,
        top_k_blocks=4,
        enable_cumulant_delta=True,
        use_quantized_cold=True,
    )
    archive = DyadicBlockArchive(num_heads=4, num_kv_heads=2, head_dim=32, config=cfg)

    # Stream 280 tokens (produces > 30 cold blocks, exercising repeated dyadic merges)
    total_len = 280
    k_all = torch.randn(2, total_len, 32)
    v_all = torch.randn(2, total_len, 32)
    q_all = torch.randn(1, 4, total_len, 32)

    checkpoints = {0, 3, 4, 15, 27, 28, 35, 36, 44, 60, 91, 92, 155, 156, 200, 279}
    for t in range(total_len):
        archive.append(k_all[:, t : t + 1, :], v_all[:, t : t + 1, :], is_pre_rope=True)
        if t in checkpoints:
            _, info = archive.attend_query(q_all[:, :, t, :], t_pos=t)
            stats = archive.token_conservation_stats(info["retrieved_blocks"])
            assert stats["exact_conservation"], f"Failed conservation at t={t}: {stats}"
            assert stats["conserved_total"] == t + 1
            assert stats["dyadic_bound_satisfied"], f"Dyadic bound violated at t={t}: {stats}"

            # Also verify |M_t| == popcount(num_cold_blocks) <= floor(log2(s_t - S)) + 1
            m_blocks = archive.num_cold_blocks
            assert info["dyadic_node_count"] == m_blocks.bit_count()
            if m_blocks > 0:
                s_t_minus_S = archive.s_t - cfg.sink_tokens
                assert info["dyadic_node_count"] <= int(math.floor(math.log2(s_t_minus_S))) + 1

            # Also test conservation with arbitrary manual retrieved_blocks subsets
            if m_blocks >= 3:
                manual_stats = archive.token_conservation_stats([0, m_blocks // 2, m_blocks - 1])
                assert manual_stats["exact_conservation"]
                assert manual_stats["conserved_total"] == t + 1


# ---------------------------------------------------------------------------
# 3. Virtual Position Invariants
# ---------------------------------------------------------------------------


def test_virtual_position_invariants():
    torch.manual_seed(11)
    cfg = DyadicAttentionConfig(
        sink_tokens=4,
        block_size=16,
        hot_blocks=4,
        top_k_blocks=3,
    )
    S, B, W_B, k = cfg.sink_tokens, cfg.block_size, cfg.hot_blocks, cfg.top_k_blocks
    bound = S + (k + W_B) * B

    archive = DyadicBlockArchive(num_heads=4, num_kv_heads=2, head_dim=32, config=cfg)
    total_len = 220
    k_all = torch.randn(2, total_len, 32)
    v_all = torch.randn(2, total_len, 32)
    q = torch.randn(1, 4, 32)

    for t in range(total_len):
        archive.append(k_all[:, t : t + 1, :], v_all[:, t : t + 1, :], is_pre_rope=True)
        if t in (0, 3, 4, 67, 68, 83, 84, 150, 219):
            _, info = archive.attend_query(q, t_pos=t)
            assert info["virtual_pos_bound"] == bound
            assert info["max_virtual_pos"] < bound, (
                f"max_virtual_pos={info['max_virtual_pos']} >= bound={bound} at t={t}"
            )
            # Verify relative position invariant p_tilde(t) - p_tilde(j) == t - j for all j in [s_t, t]
            s_t = archive.s_t
            if t >= S:
                for ret_ids in info["retrieved_blocks"]:
                    num_ret = len(ret_ids)
                    p_t = S + num_ret * B + (t - s_t)
                    assert p_t < bound
                    for j in range(s_t, t + 1):
                        p_j = S + num_ret * B + (j - s_t)
                        assert p_t - p_j == t - j
                        assert p_j < bound


# ---------------------------------------------------------------------------
# 4. Exact Numerical Match Within Hot Window (t < S + W_B * B)
# ---------------------------------------------------------------------------


def test_exact_match_within_hot_window():
    torch.manual_seed(123)
    cfg = DyadicAttentionConfig(
        sink_tokens=4,
        block_size=8,
        hot_blocks=4,
        top_k_blocks=2,
        rope_theta=10000.0,
    )
    hot_limit = cfg.sink_tokens + cfg.hot_blocks * cfg.block_size  # 36
    h_q, h_kv, d = 4, 2, 32

    k_raw = torch.randn(h_kv, hot_limit, d)
    v = torch.randn(h_kv, hot_limit, d)
    q_raw = torch.randn(2, h_q, hot_limit, d)

    # Test both pre-RoPE ingestion and post-RoPE ingestion (is_pre_rope=False)
    archive_pre = DyadicBlockArchive(h_q, h_kv, d, config=cfg)
    archive_post = DyadicBlockArchive(h_q, h_kv, d, config=cfg)

    pos_all = torch.arange(0, hot_limit, dtype=torch.float32)
    k_post = apply_rope_delta(k_raw, pos_all, theta=cfg.rope_theta)

    for t in range(hot_limit):
        archive_pre.append(k_raw[:, t : t + 1, :], v[:, t : t + 1, :], is_pre_rope=True)
        archive_post.append(k_post[:, t : t + 1, :], v[:, t : t + 1, :], is_pre_rope=False)
        assert archive_pre.num_cold_blocks == 0

        if t in (0, 3, 4, 15, hot_limit - 1):
            ref = _exact_causal_rope_attention(q_raw[:, :, t, :], k_raw, v, t_pos=t, theta=cfg.rope_theta)
            got_pre, _ = archive_pre.attend_query(q_raw[:, :, t, :], t_pos=t)
            got_post, _ = archive_post.attend_query(q_raw[:, :, t, :], t_pos=t)
            assert torch.allclose(got_pre, ref, atol=1e-5), (
                f"Pre-RoPE mismatch at t={t}: max_err={(got_pre - ref).abs().max().item()}"
            )
            assert torch.allclose(got_post, ref, atol=1e-5), (
                f"Post-RoPE mismatch at t={t}: max_err={(got_post - ref).abs().max().item()}"
            )

    # Also test 4D attend_query([B, H_q, T_q, D])
    q_multi = q_raw[:, :, hot_limit - 3 : hot_limit, :]
    got_4d, _ = archive_pre.attend_query(q_multi, t_pos=hot_limit - 3)
    assert got_4d.shape == q_multi.shape
    for i in range(3):
        t = hot_limit - 3 + i
        ref_i = _exact_causal_rope_attention(q_raw[:, :, t, :], k_raw, v, t_pos=t, theta=cfg.rope_theta)
        assert torch.allclose(got_4d[:, :, i, :], ref_i, atol=1e-5)


# ---------------------------------------------------------------------------
# 5. 2nd-Order Cumulant Correction Strictly Reduces Error on High-Variance Clusters
# ---------------------------------------------------------------------------


def test_cumulant_delta_reduces_error_on_high_variance_clusters():
    torch.manual_seed(99)
    # Construct a sequence where merged cold blocks have high key variance along
    # the low-frequency dimensions (so R(j) is nearly constant within each block,
    # isolating the exact Jensen / 2nd-order cumulant gap) and distinct values
    # vs the hot window.
    S, B, W_B = 2, 16, 1
    d = 32
    cfg_on = DyadicAttentionConfig(
        sink_tokens=S,
        block_size=B,
        hot_blocks=W_B,
        top_k_blocks=0,  # Force all cold blocks to remain in M_t
        rope_theta=1e6,  # High theta so low-freq variance dominates cleanly
        enable_cumulant_delta=True,
        use_quantized_cold=False,
    )
    cfg_off = DyadicAttentionConfig(
        sink_tokens=S,
        block_size=B,
        hot_blocks=W_B,
        top_k_blocks=0,
        rope_theta=1e6,
        enable_cumulant_delta=False,
        use_quantized_cold=False,
    )

    arch_on = DyadicBlockArchive(num_heads=2, num_kv_heads=1, head_dim=d, config=cfg_on)
    arch_off = DyadicBlockArchive(num_heads=2, num_kv_heads=1, head_dim=d, config=cfg_off)

    # 2 sinks + 4 cold blocks (64 tokens, merged into 1 dyadic node of 64) + 16 hot tokens = 82
    n_cold_toks = 4 * B
    n_hot_toks = B
    total_len = S + n_cold_toks + n_hot_toks

    k_all = torch.zeros(1, total_len, d)
    v_all = torch.zeros(1, total_len, d)

    # Sinks & hot tokens: low-variance keys near 0, value = +e_0
    k_all[:, :S, :] = 0.05 * torch.randn(1, S, d)
    v_all[:, :S, 0] = 1.0
    k_all[:, S + n_cold_toks :, :] = 0.05 * torch.randn(1, n_hot_toks, d)
    v_all[:, S + n_cold_toks :, 0] = 1.0

    # Cold cluster: zero-mean HIGH-variance Gaussian keys, value = +e_1
    k_cold = 2.0 * torch.randn(1, n_cold_toks, d)
    k_cold = k_cold - k_cold.mean(dim=1, keepdim=True)  # exact zero mean, high variance
    k_all[:, S : S + n_cold_toks, :] = k_cold
    v_all[:, S : S + n_cold_toks, 1] = 1.0

    arch_on.append(k_all, v_all, is_pre_rope=True)
    arch_off.append(k_all, v_all, is_pre_rope=True)
    assert arch_on.num_cold_blocks == 4

    # Evaluate across 16 random queries at t = total_len - 1
    t_pos = total_len - 1
    queries = torch.randn(16, 2, d)
    ref = _exact_causal_rope_attention(queries, k_all, v_all, t_pos=t_pos, theta=cfg_on.rope_theta)
    out_on, _ = arch_on.attend_query(queries, t_pos=t_pos)
    out_off, _ = arch_off.attend_query(queries, t_pos=t_pos)

    err_on = (out_on - ref).pow(2).mean().item()
    err_off = (out_off - ref).pow(2).mean().item()
    assert err_on < err_off, (
        f"Expected 2nd-order cumulant Delta_b to reduce error: err_on={err_on:.6f} vs err_off={err_off:.6f}"
    )


# ---------------------------------------------------------------------------
# 6. Pi_B + Q_4 Routing Retrieves Buried Needle Block at 100% Recall
# ---------------------------------------------------------------------------


def test_pi_b_q4_routing_needle_recall():
    torch.manual_seed(2026)
    cfg = DyadicAttentionConfig(
        sink_tokens=4,
        block_size=16,
        hot_blocks=2,
        top_k_blocks=1,
        rope_theta=10000.0,
        use_quantized_cold=True,
    )
    h_q, h_kv, d = 4, 2, 64
    pi_b = low_freq_subspace_mask(d, cfg.block_size, theta=cfg.rope_theta)
    assert int(pi_b.sum().item()) > 0

    num_cold_target = 24
    needle_block = 7
    total_len = cfg.sink_tokens + (num_cold_target + cfg.hot_blocks) * cfg.block_size

    hits = 0
    trials = 5
    for trial in range(trials):
        torch.manual_seed(500 + trial)
        archive = DyadicBlockArchive(h_q, h_kv, d, config=cfg)

        # Background noise keys
        k_all = 0.25 * torch.randn(h_kv, total_len, d)
        v_all = torch.randn(h_kv, total_len, d)

        # Plant a strong low-frequency needle signature in `needle_block`
        needle_dir = torch.randn(h_kv, d) * pi_b.float()
        needle_dir = needle_dir / needle_dir.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        b_start = cfg.sink_tokens + needle_block * cfg.block_size
        b_end = b_start + cfg.block_size
        k_all[:, b_start:b_end, :] = (
            4.0 * needle_dir.unsqueeze(1) + 0.1 * torch.randn(h_kv, cfg.block_size, d)
        )

        archive.append(k_all, v_all, is_pre_rope=True)
        assert archive.num_cold_blocks >= num_cold_target

        # Query aligned with needle_dir in one query head per GQA group
        q = torch.zeros(1, h_q, d)
        for h in range(h_kv):
            q[0, h * (h_q // h_kv), :] = needle_dir[h] * 3.0

        _, info = archive.attend_query(q, t_pos=total_len - 1)
        if all(needle_block in ret for ret in info["retrieved_blocks"]):
            hits += 1

    assert hits == trials, f"Expected 100% needle recall, got {hits}/{trials}"


# ---------------------------------------------------------------------------
# 7. Quantized Cold Storage Memory Reduction
# ---------------------------------------------------------------------------


def test_quantized_cold_exact_bytes_smaller():
    torch.manual_seed(17)
    cfg_q = DyadicAttentionConfig(
        sink_tokens=4, block_size=16, hot_blocks=2, top_k_blocks=2, use_quantized_cold=True
    )
    cfg_fp = DyadicAttentionConfig(
        sink_tokens=4, block_size=16, hot_blocks=2, top_k_blocks=2, use_quantized_cold=False
    )
    arch_q = DyadicBlockArchive(4, 2, 64, config=cfg_q)
    arch_fp = DyadicBlockArchive(4, 2, 64, config=cfg_fp)

    k = torch.randn(2, 200, 64)
    v = torch.randn(2, 200, 64)
    arch_q.append(k, v)
    arch_fp.append(k, v)

    assert arch_q.num_cold_blocks > 0
    assert arch_q.exact_bytes() > 0
    assert arch_q.exact_bytes() < arch_fp.exact_bytes()


# ---------------------------------------------------------------------------
# 8. End-to-End Model-Level Helpers (Qwen4HybridMiniModel + HF wrapper)
# ---------------------------------------------------------------------------


def test_dyadic_model_prefill_and_query_exact_within_hot_window():
    torch.manual_seed(42)
    mcfg = Qwen4HybridMiniConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        num_experts=2,
        num_experts_per_tok=1,
    )
    model = Qwen4HybridMiniModel(mcfg).eval()

    dcfg = DyadicAttentionConfig(
        sink_tokens=4,
        block_size=16,
        hot_blocks=4,
        top_k_blocks=2,
    )
    # L + Q = 32 + 6 = 38 <= S + W_B * B = 68 (strictly inside hot window)
    prefill_ids = torch.randint(0, mcfg.vocab_size, (1, 32))
    query_ids = torch.randint(0, mcfg.vocab_size, (1, 6))

    with torch.no_grad():
        ref_prefill_logits, ref_kv = model.forward_with_kv(prefill_ids)
        ref_query_logits, _ = model.forward_with_kv(query_ids, past_kv=ref_kv, pos_offset=32)

    state = dyadic_model_prefill(model, prefill_ids, config=dcfg, chunk_size=64)
    assert isinstance(state, DyadicModelState)
    assert state.total_tokens_seen == 32
    assert state.last_logits is not None
    assert torch.allclose(state.last_logits, ref_prefill_logits[:, -1:, :], atol=1e-5)

    got_query_logits = dyadic_model_query(model, state, query_ids)
    assert got_query_logits.shape == ref_query_logits.shape
    assert torch.allclose(got_query_logits, ref_query_logits, atol=1e-5)
    # Non-mutating check
    assert state.total_tokens_seen == 32


def test_dyadic_model_long_prefill_and_batched_query_parity():
    torch.manual_seed(77)
    mcfg = Qwen4HybridMiniConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        num_experts=2,
        num_experts_per_tok=1,
    )
    model = Qwen4HybridMiniModel(mcfg).eval()

    dcfg = DyadicAttentionConfig(
        sink_tokens=4,
        block_size=8,
        hot_blocks=2,
        top_k_blocks=2,
        enable_cumulant_delta=True,
        use_quantized_cold=True,
    )
    # 90 tokens > S + W_B * B = 20 -> triggers cold blocks + dyadic carry-chain merges
    prefill_ids = torch.randint(0, mcfg.vocab_size, (1, 90))
    state = dyadic_model_prefill(model, prefill_ids, config=dcfg, chunk_size=32)

    assert state.total_tokens_seen == 90
    assert state.exact_bytes() > 0
    assert len(state.full_attn_layers) == 1  # layer 3 in 3:1 hybrid
    archive = next(iter(state.full_attn_layers.values()))
    assert archive.num_cold_blocks > 0
    stats = archive.token_conservation_stats()
    assert stats["exact_conservation"]
    assert stats["dyadic_bound_satisfied"]

    bytes_before = state.exact_bytes()

    # Batched B=3 query parity vs single-item queries
    batch_q = torch.randint(0, mcfg.vocab_size, (3, 5))
    batched_logits = dyadic_model_query(model, state, batch_q)
    assert batched_logits.shape == (3, 5, mcfg.vocab_size)
    assert torch.isfinite(batched_logits).all()

    for b in range(3):
        single_logits = dyadic_model_query(model, state, batch_q[b : b + 1])
        assert torch.allclose(batched_logits[b], single_logits[0], atol=1e-5)

    # Confirm state was not mutated by any query
    assert state.total_tokens_seen == 90
    assert state.exact_bytes() == bytes_before


def test_dyadic_model_hf_style_backbone_wrapper():
    """Verify compatibility with HuggingFace `model.model.{embed_tokens, layers, norm}` layout."""
    torch.manual_seed(55)
    mcfg = Qwen4HybridMiniConfig(vocab_size=32, hidden_size=32, num_hidden_layers=4)
    inner = Qwen4HybridMiniModel(mcfg).eval()

    class _HFWrapper(nn.Module):
        def __init__(self, core: Qwen4HybridMiniModel) -> None:
            super().__init__()
            self.config = core.config
            self.model = nn.Module()
            self.model.embed_tokens = core.embed_tokens
            self.model.layers = core.layers
            self.model.norm = core.norm
            self.lm_head = core.lm_head

    wrapped = _HFWrapper(inner).eval()
    cfg = DyadicAttentionConfig(sink_tokens=2, block_size=8, hot_blocks=2, top_k_blocks=2)
    tokens = torch.randint(0, 32, (40,))
    query = torch.randint(0, 32, (2, 4))

    s_direct = dyadic_model_prefill(inner, tokens, config=cfg, chunk_size=16)
    s_wrap = dyadic_model_prefill(wrapped, tokens, config=cfg, chunk_size=16)
    q_direct = dyadic_model_query(inner, s_direct, query)
    q_wrap = dyadic_model_query(wrapped, s_wrap, query)

    assert torch.allclose(q_direct, q_wrap, atol=1e-6)


# ---------------------------------------------------------------------------
# 9. v1.5.1: Vectorized Batched Attention Parity & 3-Bit Cold Packing
# ---------------------------------------------------------------------------


def test_vectorized_attend_query_matches_single_step_reference():
    torch.manual_seed(314)
    cfg = DyadicAttentionConfig(
        sink_tokens=4,
        block_size=8,
        hot_blocks=2,
        top_k_blocks=2,
        enable_cumulant_delta=True,
        use_quantized_cold=True,
    )
    h_q, h_kv, d = 4, 2, 32
    archive = DyadicBlockArchive(h_q, h_kv, d, config=cfg)

    # Stream 100 tokens -> 10 cold blocks + dyadic carry-chain + hot window
    k_all = torch.randn(h_kv, 100, d)
    v_all = torch.randn(h_kv, 100, d)
    archive.append(k_all, v_all, is_pre_rope=True)
    assert archive.num_cold_blocks >= 8

    # Query a batch B=2, T_q=6 starting at t_pos=94 (inside the hot window, testing causal mask + cold retrieval)
    q_4d = torch.randn(2, h_q, 6, d)
    out_vec, _ = archive.attend_query(q_4d, t_pos=94)

    for b in range(2):
        for i in range(6):
            out_ref_bi, _ = archive._attend_single_step(q_4d[b, :, i, :], t_pos=94 + i)
            assert torch.allclose(out_vec[b, :, i, :], out_ref_bi, atol=1e-5), (
                f"Vectorized vs single-step mismatch at b={b}, step={i}: "
                f"max_err={(out_vec[b, :, i, :] - out_ref_bi).abs().max().item()}"
            )

    # Verify 3-bit packed cold storage is strictly smaller than half of FP32 storage
    cfg_fp = DyadicAttentionConfig(
        sink_tokens=4,
        block_size=8,
        hot_blocks=2,
        top_k_blocks=2,
        enable_cumulant_delta=True,
        use_quantized_cold=False,
    )
    archive_fp = DyadicBlockArchive(h_q, h_kv, d, config=cfg_fp)
    archive_fp.append(k_all, v_all, is_pre_rope=True)
    assert archive.exact_bytes() < 0.5 * archive_fp.exact_bytes()


# ---------------------------------------------------------------------------
# 10. v1.6.0: max_cold_blocks O(log L) Cap, dyadic_model_append, Binary + HMAC
# ---------------------------------------------------------------------------


def test_max_cold_blocks_validation():
    with pytest.raises(ValueError, match="max_cold_blocks"):
        DyadicAttentionConfig(max_cold_blocks=-1)
    # 0 and positive integers are valid
    assert DyadicAttentionConfig(max_cold_blocks=0).max_cold_blocks == 0
    assert DyadicAttentionConfig(max_cold_blocks=4).max_cold_blocks == 4


def test_max_cold_blocks_four_bounded_memory_and_conservation():
    torch.manual_seed(1601)
    cfg_cap = DyadicAttentionConfig(
        sink_tokens=4,
        block_size=8,
        hot_blocks=2,
        top_k_blocks=2,
        enable_cumulant_delta=True,
        use_quantized_cold=True,
        max_cold_blocks=4,
    )
    cfg_uncap = DyadicAttentionConfig(
        sink_tokens=4,
        block_size=8,
        hot_blocks=2,
        top_k_blocks=2,
        enable_cumulant_delta=True,
        use_quantized_cold=True,
        max_cold_blocks=None,
    )
    h_q, h_kv, d = 4, 2, 32
    arch_cap = DyadicBlockArchive(h_q, h_kv, d, config=cfg_cap)
    arch_uncap = DyadicBlockArchive(h_q, h_kv, d, config=cfg_uncap)

    # Stream in stages up to L=1024 and verify memory stays strictly O(log L)
    stage_sizes = [128, 256, 384, 256]  # total 1024 tokens (>120 cold blocks)
    bytes_history: list[int] = []
    for seg_len in stage_sizes:
        k_seg = torch.randn(h_kv, seg_len, d)
        v_seg = torch.randn(h_kv, seg_len, d)
        arch_cap.append(k_seg, v_seg, is_pre_rope=True)
        arch_uncap.append(k_seg, v_seg, is_pre_rope=True)
        bytes_history.append(arch_cap.exact_bytes())

        assert len(arch_cap._cold_blocks) <= 4
        assert arch_cap.num_cold_blocks == arch_uncap.num_cold_blocks
        assert arch_cap.s_t == arch_uncap.s_t

        t_pos = arch_cap.total_tokens_seen - 1
        q = torch.randn(2, h_q, 4, d)
        out_vec, info = arch_cap.attend_query(q, t_pos=t_pos - 3)
        assert torch.isfinite(out_vec).all()
        assert info["num_cold_blocks"] == arch_cap.num_cold_blocks

        # Retrieved block IDs must be valid global IDs in the retained window
        lo = arch_cap._evicted_cold_blocks
        hi = arch_cap.num_cold_blocks
        for head_ret in info["retrieved_blocks"]:
            assert len(head_ret) == 2
            assert all(lo <= b_id < hi for b_id in head_ret)

        stats = arch_cap.token_conservation_stats(info["retrieved_blocks"])
        assert stats["exact_conservation"]
        assert stats["dyadic_bound_satisfied"]
        assert stats["retained_cold_blocks"] == len(arch_cap._cold_blocks) == 4
        assert stats["evicted_cold_blocks"] == arch_cap.num_cold_blocks - 4
        assert stats["evicted_cold_blocks"] > 0

        # Vectorized path must match single-step reference to atol=1e-5
        for b in range(2):
            for i in range(4):
                out_ref, _ = arch_cap._attend_single_step(q[b, :, i, :], t_pos=t_pos - 3 + i)
                assert torch.allclose(out_vec[b, :, i, :], out_ref, atol=1e-5)

    # Strict O(log L) memory: capped archive is dramatically smaller than uncapped,
    # and growth from L=128 to L=1024 is tiny (only O(log L) dyadic nodes)
    assert arch_cap.exact_bytes() < 0.25 * arch_uncap.exact_bytes()
    assert bytes_history[-1] < bytes_history[0] * 1.5

    # End-to-end model prefill + query with max_cold_blocks=4
    mcfg = Qwen4HybridMiniConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        num_experts=2,
        num_experts_per_tok=1,
    )
    model = Qwen4HybridMiniModel(mcfg).eval()
    prefill_ids = torch.randint(0, mcfg.vocab_size, (1, 120))
    query_ids = torch.randint(0, mcfg.vocab_size, (2, 5))
    state = dyadic_model_prefill(model, prefill_ids, config=cfg_cap, chunk_size=32)
    archive = next(iter(state.full_attn_layers.values()))
    assert len(archive._cold_blocks) == 4
    assert archive._evicted_cold_blocks > 0
    assert archive.token_conservation_stats()["exact_conservation"]
    logits = dyadic_model_query(model, state, query_ids)
    assert logits.shape == (2, 5, mcfg.vocab_size)
    assert torch.isfinite(logits).all()


def test_max_cold_blocks_zero_pure_dyadic_stack():
    torch.manual_seed(1602)
    cfg_zero = DyadicAttentionConfig(
        sink_tokens=4,
        block_size=8,
        hot_blocks=2,
        top_k_blocks=3,
        enable_cumulant_delta=True,
        use_quantized_cold=True,
        max_cold_blocks=0,
    )
    h_q, h_kv, d = 4, 2, 32
    archive = DyadicBlockArchive(h_q, h_kv, d, config=cfg_zero)

    k_all = torch.randn(h_kv, 300, d)
    v_all = torch.randn(h_kv, 300, d)
    archive.append(k_all, v_all, is_pre_rope=True)

    assert len(archive._cold_blocks) == 0
    assert archive.num_cold_blocks > 30
    assert archive._evicted_cold_blocks == archive.num_cold_blocks
    assert archive.s_t == cfg_zero.sink_tokens + archive.num_cold_blocks * cfg_zero.block_size

    q = torch.randn(2, h_q, 4, d)
    out_vec, info = archive.attend_query(q, t_pos=296)
    assert torch.isfinite(out_vec).all()
    assert info["retrieved_blocks"] == [[] for _ in range(h_kv)]
    assert info["num_cold_blocks"] == archive.num_cold_blocks
    assert info["dyadic_node_count"] == archive.num_cold_blocks.bit_count()

    stats = archive.token_conservation_stats(info["retrieved_blocks"])
    assert stats["exact_conservation"]
    assert stats["dyadic_bound_satisfied"]
    assert stats["retained_cold_blocks"] == 0
    assert stats["evicted_cold_blocks"] == archive.num_cold_blocks

    # Vectorized vs single-step parity when max_cold_blocks == 0
    for b in range(2):
        for i in range(4):
            out_ref, _ = archive._attend_single_step(q[b, :, i, :], t_pos=296 + i)
            assert torch.allclose(out_vec[b, :, i, :], out_ref, atol=1e-5)

    # End-to-end model prefill + query with max_cold_blocks=0
    mcfg = Qwen4HybridMiniConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        num_experts=2,
        num_experts_per_tok=1,
    )
    model = Qwen4HybridMiniModel(mcfg).eval()
    prefill_ids = torch.randint(0, mcfg.vocab_size, (1, 100))
    query_ids = torch.randint(0, mcfg.vocab_size, (2, 4))
    state = dyadic_model_prefill(model, prefill_ids, config=cfg_zero, chunk_size=32)
    layer_arch = next(iter(state.full_attn_layers.values()))
    assert len(layer_arch._cold_blocks) == 0
    assert layer_arch.token_conservation_stats()["exact_conservation"]
    logits = dyadic_model_query(model, state, query_ids)
    assert logits.shape == (2, 4, mcfg.vocab_size)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("max_cold", [None, 4, 0])
def test_dyadic_model_append_matches_single_pass_prefill(max_cold):
    torch.manual_seed(1603)
    mcfg = Qwen4HybridMiniConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        num_experts=2,
        num_experts_per_tok=1,
    )
    model = Qwen4HybridMiniModel(mcfg).eval()

    dcfg = DyadicAttentionConfig(
        sink_tokens=4,
        block_size=8,
        hot_blocks=2,
        top_k_blocks=2,
        enable_cumulant_delta=True,
        use_quantized_cold=True,
        max_cold_blocks=max_cold,
    )
    all_tokens = torch.randint(0, mcfg.vocab_size, (1, 95))
    query_ids = torch.randint(0, mcfg.vocab_size, (2, 6))

    # Single-pass reference
    ref_state = dyadic_model_prefill(model, all_tokens, config=dcfg, chunk_size=16)
    ref_logits = dyadic_model_query(model, ref_state, query_ids)

    # Multi-split incremental append crossing hot_cap=20 and cold-block boundaries (28, 36, 44, 52, ...)
    s0 = dyadic_model_prefill(model, all_tokens[:, :16], config=dcfg, chunk_size=16)
    s0_tokens_before = s0.total_tokens_seen
    s0_bytes_before = s0.exact_bytes()
    s0_query_before = dyadic_model_query(model, s0, query_ids)

    # Empty append must be a clean non-mutating no-op
    s0_empty = dyadic_model_append(model, s0, torch.empty((1, 0), dtype=torch.long), chunk_size=16)
    assert s0_empty is not s0
    assert s0_empty.total_tokens_seen == s0_tokens_before
    assert s0_empty.exact_bytes() == s0_bytes_before
    assert torch.allclose(dyadic_model_query(model, s0_empty, query_ids), s0_query_before, atol=1e-6)

    s1 = dyadic_model_append(model, s0, all_tokens[:, 16:48], chunk_size=16)
    s2 = dyadic_model_append(model, s1, all_tokens[:, 48:], chunk_size=16)

    # Original state must never be mutated
    assert s0.total_tokens_seen == s0_tokens_before
    assert s0.exact_bytes() == s0_bytes_before
    assert torch.allclose(dyadic_model_query(model, s0, query_ids), s0_query_before, atol=1e-6)

    # Final appended state must match single-pass prefill to atol=1e-5
    assert s2.total_tokens_seen == ref_state.total_tokens_seen == 95
    assert s2.exact_bytes() == ref_state.exact_bytes()
    assert s2.last_logits is not None and ref_state.last_logits is not None
    assert torch.allclose(s2.last_logits, ref_state.last_logits, atol=1e-5)

    got_logits = dyadic_model_query(model, s2, query_ids)
    assert torch.allclose(got_logits, ref_logits, atol=1e-5)


def test_dyadic_archive_and_model_state_binary_serialization_and_hmac():
    torch.manual_seed(1604)
    mcfg = Qwen4HybridMiniConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        num_experts=2,
        num_experts_per_tok=1,
    )
    model = Qwen4HybridMiniModel(mcfg).eval()
    prefill_ids = torch.randint(0, mcfg.vocab_size, (1, 105))
    query_ids = torch.randint(0, mcfg.vocab_size, (2, 5))

    for use_quant, max_cold in [(True, None), (True, 4), (True, 0), (False, 3)]:
        dcfg = DyadicAttentionConfig(
            sink_tokens=4,
            block_size=8,
            hot_blocks=2,
            top_k_blocks=2,
            enable_cumulant_delta=True,
            use_quantized_cold=use_quant,
            max_cold_blocks=max_cold,
        )
        state = dyadic_model_prefill(model, prefill_ids, config=dcfg, chunk_size=32)
        ref_logits = dyadic_model_query(model, state, query_ids)

        # 1. Direct DyadicBlockArchive DYBA round-trip
        layer_idx, archive = next(iter(state.full_attn_layers.items()))
        arch_blob = archive.to_bytes()
        assert arch_blob[:4] == b"DYBA"
        arch_rt = DyadicBlockArchive.from_bytes(arch_blob)
        assert arch_rt.exact_bytes() == archive.exact_bytes()
        assert arch_rt.total_tokens_seen == archive.total_tokens_seen
        assert arch_rt.num_cold_blocks == archive.num_cold_blocks
        assert arch_rt._evicted_cold_blocks == archive._evicted_cold_blocks
        assert arch_rt.config == archive.config
        q_probe = torch.randn(2, archive.num_heads, 3, archive.head_dim)
        out_orig, _ = archive.attend_query(q_probe, t_pos=archive.total_tokens_seen - 1)
        out_rt, _ = arch_rt.attend_query(q_probe, t_pos=arch_rt.total_tokens_seen - 1)
        assert torch.allclose(out_orig, out_rt, atol=1e-6)

        # 2. Unsigned DyadicModelState DYMS round-trip
        raw_blob = state.to_bytes()
        assert raw_blob[:4] == b"DYMS"
        rt_unsigned = DyadicModelState.from_bytes(raw_blob)
        assert rt_unsigned.config == state.config
        assert rt_unsigned.total_tokens_seen == state.total_tokens_seen
        assert rt_unsigned.exact_bytes() == state.exact_bytes()
        assert rt_unsigned.last_logits is not None and state.last_logits is not None
        assert torch.equal(rt_unsigned.last_logits, state.last_logits)
        assert torch.allclose(dyadic_model_query(model, rt_unsigned, query_ids), ref_logits, atol=1e-6)

        # 3. Signed DyadicModelState DYMA HMAC-SHA256 round-trip
        key = b"super-secret-dyadic-hmac-key-32b"
        repo_id = "org/hybrid-cls-v2-dyadic-repo"
        signed_blob = state.to_bytes(hmac_key=key, repo_id=repo_id)
        assert signed_blob[:4] == b"DYMA"
        rt_signed = DyadicModelState.from_bytes(
            signed_blob, hmac_key=key, expected_repo_id=repo_id
        )
        assert rt_signed.config == state.config
        assert rt_signed.total_tokens_seen == state.total_tokens_seen
        assert rt_signed.exact_bytes() == state.exact_bytes()
        assert rt_signed.last_logits is not None and state.last_logits is not None
        assert torch.equal(rt_signed.last_logits, state.last_logits)
        assert torch.allclose(dyadic_model_query(model, rt_signed, query_ids), ref_logits, atol=1e-6)

    # 4. Fail-closed checks on signed DYMA envelope
    key = b"super-secret-dyadic-hmac-key-32b"
    repo_id = "org/hybrid-cls-v2-dyadic-repo"
    state = dyadic_model_prefill(
        model,
        prefill_ids,
        config=DyadicAttentionConfig(sink_tokens=4, block_size=8, hot_blocks=2, top_k_blocks=2, max_cold_blocks=4),
        chunk_size=32,
    )
    signed_blob = state.to_bytes(hmac_key=key, repo_id=repo_id)

    # Missing key
    with pytest.raises(ValueError, match="hmac_key"):
        DyadicModelState.from_bytes(signed_blob)

    # Empty key
    with pytest.raises(ValueError, match="hmac_key"):
        DyadicModelState.from_bytes(signed_blob, hmac_key=b"")

    # Wrong key
    with pytest.raises(ValueError, match="HMAC-SHA256"):
        DyadicModelState.from_bytes(signed_blob, hmac_key=b"wrong-key")

    # Tampered payload byte
    tampered = bytearray(signed_blob)
    tampered[-1] ^= 0x01
    with pytest.raises(ValueError, match="HMAC-SHA256"):
        DyadicModelState.from_bytes(bytes(tampered), hmac_key=key, expected_repo_id=repo_id)

    # Wrong expected_repo_id
    with pytest.raises(ValueError, match="Repository ID mismatch"):
        DyadicModelState.from_bytes(signed_blob, hmac_key=key, expected_repo_id="org/other-repo")


