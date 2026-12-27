# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""v1.6.0 Integration Tests: Dyadic mode in CLSV2Config, CLSV2Engine, HybridServingRouter, and HMAC round-trip."""

from __future__ import annotations

import pytest
import torch

import hybrid_cls_v2
from hybrid_cls_v2 import (
    CLSV2Config,
    CLSV2Engine,
    DyadicAttentionConfig,
    DyadicModelState,
    HybridServingRouter,
    Qwen4HybridMiniConfig,
    Qwen4HybridMiniModel,
    ServingRouterConfig,
    dyadic_model_append,
)


def _make_mini_model(seed: int = 1600) -> Qwen4HybridMiniModel:
    torch.manual_seed(seed)
    cfg = Qwen4HybridMiniConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
    )
    return Qwen4HybridMiniModel(cfg).eval()


# ---------------------------------------------------------------------------
# 1. CLSV2Config Dyadic Validation & Package Exports
# ---------------------------------------------------------------------------


def test_v160_version_and_exports() -> None:
    assert hybrid_cls_v2.__version__ == "1.6.1"
    assert "dyadic_model_append" in hybrid_cls_v2.__all__
    assert callable(dyadic_model_append)


def test_clsv2_config_dyadic_validation() -> None:
    cfg = CLSV2Config(
        attention_mode="dyadic",
        dyadic_sink_tokens=4,
        dyadic_block_size=16,
        dyadic_hot_blocks=2,
        dyadic_top_k_blocks=3,
        dyadic_enable_cumulant_delta=True,
        dyadic_use_quantized_cold=True,
        dyadic_max_cold_blocks=8,
    )
    assert cfg.attention_mode == "dyadic"
    assert cfg.dyadic_sink_tokens == 4
    assert cfg.dyadic_block_size == 16
    assert cfg.dyadic_hot_blocks == 2
    assert cfg.dyadic_top_k_blocks == 3
    assert cfg.dyadic_enable_cumulant_delta is True
    assert cfg.dyadic_use_quantized_cold is True
    assert cfg.dyadic_max_cold_blocks == 8

    # Edge valid values: top_k_blocks=0, max_cold_blocks=0, max_cold_blocks=None
    cfg_zero = CLSV2Config(
        attention_mode="dyadic",
        dyadic_sink_tokens=1,
        dyadic_block_size=1,
        dyadic_hot_blocks=1,
        dyadic_top_k_blocks=0,
        dyadic_max_cold_blocks=0,
    )
    assert cfg_zero.dyadic_top_k_blocks == 0
    assert cfg_zero.dyadic_max_cold_blocks == 0

    cfg_unbounded = CLSV2Config(attention_mode="dyadic", dyadic_max_cold_blocks=None)
    assert cfg_unbounded.dyadic_max_cold_blocks is None

    # Invalid values rejected
    with pytest.raises(ValueError, match="attention_mode"):
        CLSV2Config(attention_mode="unknown_mode")
    with pytest.raises(ValueError, match="dyadic_sink_tokens"):
        CLSV2Config(attention_mode="dyadic", dyadic_sink_tokens=0)
    with pytest.raises(ValueError, match="dyadic_block_size"):
        CLSV2Config(attention_mode="dyadic", dyadic_block_size=0)
    with pytest.raises(ValueError, match="dyadic_hot_blocks"):
        CLSV2Config(attention_mode="dyadic", dyadic_hot_blocks=0)
    with pytest.raises(ValueError, match="dyadic_top_k_blocks"):
        CLSV2Config(attention_mode="dyadic", dyadic_top_k_blocks=-1)
    with pytest.raises(ValueError, match="dyadic_max_cold_blocks"):
        CLSV2Config(attention_mode="dyadic", dyadic_max_cold_blocks=-1)


# ---------------------------------------------------------------------------
# 2. CLSV2Engine: prefill_dyadic, append_dyadic, query_dyadic (batched + cap)
# ---------------------------------------------------------------------------


def test_engine_dyadic_prefill_append_query_and_max_cold_blocks() -> None:
    model = _make_mini_model(seed=1601)
    cfg = CLSV2Config(
        attention_mode="dyadic",
        chunk_size=32,
        dyadic_sink_tokens=4,
        dyadic_block_size=8,
        dyadic_hot_blocks=2,
        dyadic_top_k_blocks=2,
        dyadic_enable_cumulant_delta=True,
        dyadic_use_quantized_cold=True,
        dyadic_max_cold_blocks=4,
    )
    engine = CLSV2Engine(cfg)

    gen = torch.Generator().manual_seed(1602)
    ctx_ids = torch.randint(0, model.config.vocab_size, (1, 96), generator=gen)
    append_ids = torch.randint(0, model.config.vocab_size, (1, 24), generator=gen)
    q_batch = torch.randint(0, model.config.vocab_size, (2, 10), generator=gen)

    state = engine.prefill_dyadic(model, ctx_ids)
    assert isinstance(state, DyadicModelState)
    assert state.total_tokens_seen == 96
    assert state.config.sink_tokens == 4
    assert state.config.block_size == 8
    assert state.config.hot_blocks == 2
    assert state.config.top_k_blocks == 2
    assert state.config.max_cold_blocks == 4

    # Verify max_cold_blocks cap is enforced on every full-attention archive
    assert len(state.full_attn_layers) > 0
    for archive in state.full_attn_layers.values():
        assert len(archive._cold_blocks) <= 4

    # Batched B=2 query matches B=1 elementwise and does not mutate state
    tokens_before = state.total_tokens_seen
    logits_batch, ms_batch = engine.query_dyadic(model, state, q_batch)
    assert logits_batch.shape == (2, 10, model.config.vocab_size)
    assert torch.isfinite(logits_batch).all()
    assert ms_batch >= 0.0
    assert state.total_tokens_seen == tokens_before

    for b in range(2):
        logits_single, _ = engine.query_dyadic(model, state, q_batch[b : b + 1])
        assert torch.allclose(logits_batch[b : b + 1], logits_single, atol=1e-5, rtol=1e-5)

    # Incremental append_dyadic advances token count and preserves cold-block bound
    state_appended = engine.append_dyadic(model, state, append_ids, chunk_size=16)
    assert state_appended.total_tokens_seen == 120
    for archive in state_appended.full_attn_layers.values():
        assert len(archive._cold_blocks) <= 4

    logits_after, _ = engine.query_dyadic(model, state_appended, q_batch)
    assert logits_after.shape == (2, 10, model.config.vocab_size)
    assert torch.isfinite(logits_after).all()

    # Zero gradients created on model
    for name, param in model.named_parameters():
        assert param.grad is None, f"Unexpected gradient on {name}"


# ---------------------------------------------------------------------------
# 3. HybridServingRouter in Dyadic Mode (auto, forced, LRU, apply_diff)
# ---------------------------------------------------------------------------


def test_serving_router_dyadic_auto_forced_lru_and_diff() -> None:
    model = _make_mini_model(seed=1603)
    gen = torch.Generator().manual_seed(1604)
    ctx_ids = torch.randint(0, model.config.vocab_size, (1, 72), generator=gen)
    q_ids = torch.randint(0, model.config.vocab_size, (1, 8), generator=gen)
    diff_ids = torch.randint(0, model.config.vocab_size, (1, 16), generator=gen)

    # A) Forced dyadic mode
    forced_router = HybridServingRouter(
        cls_config=CLSV2Config(
            chunk_size=32,
            dyadic_sink_tokens=4,
            dyadic_block_size=8,
            dyadic_hot_blocks=2,
            dyadic_top_k_blocks=2,
        ),
        router_config=ServingRouterConfig(
            force_mode="dyadic",
            max_cached_sessions=2,
        ),
    )
    d_forced = forced_router.decide_route(context_tokens=12, expected_queries=1, session_key="d1")
    assert d_forced.backend == "dyadic"
    assert d_forced.reason == "forced_dyadic"
    assert d_forced.cache_hit is False

    out_forced_1 = forced_router.query_context(
        model=model,
        context_ids=ctx_ids,
        query_ids=q_ids,
        session_key="d1",
    )
    assert out_forced_1.backend_used == "dyadic"
    assert out_forced_1.escalated_from_spill is False
    assert out_forced_1.logits.shape == (1, 8, model.config.vocab_size)
    assert forced_router.has_cached_session("d1")

    # Warm cache hit produces identical logits
    out_forced_2 = forced_router.query_context(
        model=model,
        context_ids=ctx_ids,
        query_ids=q_ids,
        session_key="d1",
    )
    assert out_forced_2.backend_used == "dyadic"
    assert out_forced_2.route.cache_hit is True
    assert torch.allclose(out_forced_1.logits, out_forced_2.logits, atol=1e-6)

    # B) Auto mode with attention_mode="dyadic"
    auto_router = HybridServingRouter(
        cls_config=CLSV2Config(
            attention_mode="dyadic",
            chunk_size=32,
            dyadic_sink_tokens=4,
            dyadic_block_size=8,
            dyadic_hot_blocks=2,
            dyadic_top_k_blocks=2,
        ),
        router_config=ServingRouterConfig(
            force_mode="auto",
            min_cls_tokens=64,
            min_reuse_queries=2,
            max_cached_sessions=2,
        ),
    )

    # Short single-shot -> standard_kv
    d_short = auto_router.decide_route(context_tokens=16, expected_queries=1)
    assert d_short.backend == "standard_kv"

    # Long context -> dyadic
    d_long = auto_router.decide_route(context_tokens=128, expected_queries=1)
    assert d_long.backend == "dyadic"
    assert d_long.reason == "long_context_dyadic"

    # Multi-query -> dyadic
    d_multi = auto_router.decide_route(context_tokens=16, expected_queries=2)
    assert d_multi.backend == "dyadic"
    assert d_multi.reason == "multi_query_dyadic"

    # Populate LRU session "s1"
    out_s1 = auto_router.query_context(
        model=model,
        context_ids=ctx_ids,
        query_ids=q_ids,
        session_key="s1",
        expected_queries=2,
    )
    assert out_s1.backend_used == "dyadic"
    assert auto_router.has_cached_session("s1")

    # Warm cache hit even on short single-shot request
    d_warm = auto_router.decide_route(context_tokens=16, expected_queries=1, session_key="s1")
    assert d_warm.backend == "dyadic"
    assert d_warm.reason == "warm_dyadic_cache_hit"
    assert d_warm.cache_hit is True

    # Stateless query (session_key=None) routes cleanly without caching
    out_stateless = auto_router.query_context(
        model=model,
        context_ids=ctx_ids,
        query_ids=q_ids,
        session_key=None,
        expected_queries=2,
    )
    assert out_stateless.backend_used == "dyadic"
    assert auto_router.cached_session_count == 1

    # apply_diff() increments cached DyadicModelState via append_dyadic
    tokens_before = auto_router._dyadic_sessions["s1"].total_tokens_seen
    updated = auto_router.apply_diff(model=model, session_key="s1", diff_token_ids=diff_ids)
    assert updated.total_tokens_seen == tokens_before + diff_ids.shape[1]

    out_after_diff = auto_router.query_context(
        model=model,
        context_ids=ctx_ids,
        query_ids=q_ids,
        session_key="s1",
    )
    assert out_after_diff.backend_used == "dyadic"
    assert torch.isfinite(out_after_diff.logits).all()

    # LRU eviction with max_cached_sessions=2
    auto_router.query_context(
        model=model, context_ids=ctx_ids, query_ids=q_ids, session_key="s2", expected_queries=2
    )
    auto_router.query_context(
        model=model, context_ids=ctx_ids, query_ids=q_ids, session_key="s3", expected_queries=2
    )
    assert auto_router.cached_session_count == 2
    assert not auto_router.has_cached_session("s1")
    assert auto_router.has_cached_session("s2")
    assert auto_router.has_cached_session("s3")

    assert auto_router.evict_session("s2") is True
    assert not auto_router.has_cached_session("s2")
    auto_router.clear_sessions()
    assert auto_router.cached_session_count == 0


# ---------------------------------------------------------------------------
# 4. DyadicModelState HMAC Round-Trip via CLSV2Engine.prefill_dyadic()
# ---------------------------------------------------------------------------


def test_engine_dyadic_hmac_serialization_roundtrip() -> None:
    model = _make_mini_model(seed=1605)
    key = b"v160-dyadic-hmac-secret-key"
    cfg = CLSV2Config(
        attention_mode="dyadic",
        chunk_size=32,
        dyadic_sink_tokens=4,
        dyadic_block_size=8,
        dyadic_hot_blocks=2,
        dyadic_top_k_blocks=2,
        dyadic_max_cold_blocks=6,
    )
    engine = CLSV2Engine(cfg)

    gen = torch.Generator().manual_seed(1606)
    ctx_ids = torch.randint(0, model.config.vocab_size, (1, 80), generator=gen)
    q_ids = torch.randint(0, model.config.vocab_size, (1, 10), generator=gen)

    state = engine.prefill_dyadic(model, ctx_ids)
    logits_orig, _ = engine.query_dyadic(model, state, q_ids)

    signed_blob = state.to_bytes(hmac_key=key, repo_id="org/repo-dyadic-a")
    restored = DyadicModelState.from_bytes(
        signed_blob,
        hmac_key=key,
        expected_repo_id="org/repo-dyadic-a",
    )
    assert restored.total_tokens_seen == state.total_tokens_seen
    logits_restored, _ = engine.query_dyadic(model, restored, q_ids)
    assert torch.allclose(logits_orig, logits_restored, atol=1e-5, rtol=1e-5)

    # Wrong key rejected
    with pytest.raises(ValueError):
        DyadicModelState.from_bytes(
            signed_blob,
            hmac_key=b"wrong-key",
            expected_repo_id="org/repo-dyadic-a",
        )

    # Cross-repo substitution rejected
    with pytest.raises(ValueError):
        DyadicModelState.from_bytes(
            signed_blob,
            hmac_key=key,
            expected_repo_id="org/repo-dyadic-b",
        )

    # Tampered payload rejected
    tampered = bytearray(signed_blob)
    tampered[-1] ^= 0x01
    with pytest.raises(ValueError):
        DyadicModelState.from_bytes(
            bytes(tampered),
            hmac_key=key,
            expected_repo_id="org/repo-dyadic-a",
        )
