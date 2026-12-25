# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Focused test suite verifying v1.4.0 features:

1. Batched `CLSV2Engine.query()` (`B=3` matches `B=1` elementwise within `atol=1e-5`, zero session mutation).
2. Noise-gated `hybrid_crystallized` prefill shedding sustained random noise while preserving clean code.
3. `HybridServingRouter` routing, LRU caching, and `apply_diff()` in `hybrid_crystallized` mode
   (both `attention_mode="hybrid_crystallized"` auto-routing and `force_mode="hybrid_crystallized"`).
4. Batched `CLSV2Engine.query_crystallized()` (`B=3` matches `B=1` elementwise within `atol=1e-5`).
"""

from __future__ import annotations

import pytest
import torch

from hybrid_cls_v2 import (
    CLSV2Config,
    CLSV2Engine,
    HybridServingRouter,
    Qwen4HybridMiniConfig,
    Qwen4HybridMiniModel,
    ServingRouterConfig,
)


def _make_mini_model(seed: int = 140) -> Qwen4HybridMiniModel:
    torch.manual_seed(seed)
    cfg = Qwen4HybridMiniConfig(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        num_experts=2,
        num_experts_per_tok=1,
    )
    return Qwen4HybridMiniModel(cfg).eval()


def _encode_bytes(text: str) -> torch.Tensor:
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long).unsqueeze(0)


def _sample_code_doc(repeats: int = 8) -> str:
    blocks = []
    for i in range(repeats):
        blocks.append(
            f"def compute_metric_{i}(x: int, y: int) -> int:\n"
            f"    if x > {i + 1}:\n"
            f"        return (x * 3 + y) ^ {i}\n"
            f"    return x + y\n\n"
        )
    return "".join(blocks)


# ---------------------------------------------------------------------------
# 1. Batched CLSV2Engine.query()
# ---------------------------------------------------------------------------


def test_engine_query_batched_matches_single_and_does_not_mutate_session() -> None:
    model = _make_mini_model(seed=1401)
    cfg = CLSV2Config(
        budget_bytes=2 * 1024 * 1024,
        chunk_size=128,
        ttt_steps=1,
        session_cache_kv=True,
    )
    engine = CLSV2Engine(cfg)

    doc = _sample_code_doc(repeats=6)
    ctx_ids = _encode_bytes(doc)
    register = engine.prefill(model, ctx_ids, source_text=doc, repo_id="repo-batched-v140")
    session = engine.materialize_session(model, register)

    assert session.hippocampus_token_count > 0
    prefill_calls_before = session.hippocampus_prefill_calls
    kv_bytes_before = session.session_kv_bytes()
    kv_snapshot_before = [
        (k.clone(), v.clone())
        for k, v in session.hippocampus_kv.materialize_for_query(device=ctx_ids.device)
    ]

    q_len = 16
    gen = torch.Generator().manual_seed(1402)
    q_batch = torch.randint(32, 126, (3, q_len), generator=gen, dtype=torch.long)

    res_batch = engine.query(model, session, q_batch)
    assert res_batch.logits.shape == (3, q_len, model.config.vocab_size)
    assert res_batch.used_session_kv_cache is True

    for b in range(3):
        res_single = engine.query(model, session, q_batch[b : b + 1])
        assert res_single.logits.shape == (1, q_len, model.config.vocab_size)
        assert torch.allclose(res_batch.logits[b], res_single.logits[0], atol=1e-5), (
            f"Batch element {b} diverged from B=1 query: "
            f"max_diff={(res_batch.logits[b] - res_single.logits[0]).abs().max().item():.3e}"
        )

    # Session cache must remain read-only and unmutated
    assert session.hippocampus_prefill_calls == prefill_calls_before
    assert session.session_kv_bytes() == kv_bytes_before
    kv_snapshot_after = session.hippocampus_kv.materialize_for_query(device=ctx_ids.device)
    assert len(kv_snapshot_after) == len(kv_snapshot_before)
    for (k0, v0), (k1, v1) in zip(kv_snapshot_before, kv_snapshot_after):
        assert torch.equal(k0, k1)
        assert torch.equal(v0, v1)


# ---------------------------------------------------------------------------
# 2. Noise-Gated hybrid_crystallized Prefill
# ---------------------------------------------------------------------------


def test_hybrid_crystallized_prefill_sheds_noise_and_preserves_clean_code() -> None:
    model = _make_mini_model(seed=1403)
    cfg = CLSV2Config(
        attention_mode="hybrid_crystallized",
        chunk_size=128,
        crystallized_frontier_tokens=64,
        crystallized_ward_atoms=32,
        pin_sink_tokens=1,
    )
    engine = CLSV2Engine(cfg)

    clean_prefix = _sample_code_doc(repeats=8)
    clean_suffix = _sample_code_doc(repeats=6)
    clean_prefix_ids = _encode_bytes(clean_prefix)
    clean_suffix_ids = _encode_bytes(clean_suffix)

    gen = torch.Generator().manual_seed(1404)
    noise_ids = torch.randint(0, 256, (1, 1024), generator=gen, dtype=torch.long)

    # 1) Pure clean code: 0% false shedding
    clean_mask = engine._compute_fast_noise_mask(clean_prefix_ids, source_text=clean_prefix)
    assert clean_mask.shape == (clean_prefix_ids.shape[1],)
    assert int(clean_mask.sum().item()) == 0

    state_clean = engine.prefill_crystallized(model, clean_prefix_ids, source_text=clean_prefix)
    assert state_clean.total_tokens_seen == clean_prefix_ids.shape[1]
    assert len(state_clean.full_attn_layers) > 0
    for layer_state in state_clean.full_attn_layers.values():
        assert layer_state.total_tokens_seen == clean_prefix_ids.shape[1]

    # 2) Mixed clean + sustained random noise + clean: noise mask flags sustained noise, preserves clean code
    mixed_ids = torch.cat([clean_prefix_ids, noise_ids, clean_suffix_ids], dim=1)
    mixed_mask = engine._compute_fast_noise_mask(mixed_ids)
    n_pre = int(clean_prefix_ids.shape[1])
    n_noise = int(noise_ids.shape[1])

    # Sustained interior of the random block must be flagged as noise
    noise_shed_frac = float(mixed_mask[n_pre : n_pre + n_noise].float().mean().item())
    clean_pre_false_frac = float(mixed_mask[: max(1, n_pre - 64)].float().mean().item())
    assert noise_shed_frac >= 0.80, f"Expected >=80% noise shedding, got {noise_shed_frac:.2%}"
    assert clean_pre_false_frac == 0.0, f"Expected 0% false shedding on clean code, got {clean_pre_false_frac:.2%}"

    # 3) hybrid_crystallized prefill applies noise_mask to shed sustained noise from crystallized attention layers
    state_hybrid = engine.prefill_crystallized(model, mixed_ids)
    state_plain = engine.prefill_crystallized(model, mixed_ids, use_noise_gate=False)

    assert len(state_hybrid.full_attn_layers) == len(state_plain.full_attn_layers)
    for idx, layer_hybrid in state_hybrid.full_attn_layers.items():
        layer_plain = state_plain.full_attn_layers[idx]
        assert layer_hybrid.total_tokens_seen < layer_plain.total_tokens_seen, (
            f"Layer {idx} did not shed noise tokens: hybrid={layer_hybrid.total_tokens_seen}, "
            f"plain={layer_plain.total_tokens_seen}"
        )


# ---------------------------------------------------------------------------
# 3. HybridServingRouter in hybrid_crystallized Mode (auto, forced, LRU, apply_diff)
# ---------------------------------------------------------------------------


def test_serving_router_hybrid_crystallized_auto_and_forced_lru_and_diff() -> None:
    model = _make_mini_model(seed=1405)

    # A) Forced mode: force_mode="hybrid_crystallized"
    forced_router = HybridServingRouter(
        cls_config=CLSV2Config(
            chunk_size=64,
            crystallized_frontier_tokens=32,
            crystallized_ward_atoms=16,
        ),
        router_config=ServingRouterConfig(
            force_mode="hybrid_crystallized",
            max_cached_sessions=2,
        ),
    )
    decision_forced = forced_router.decide_route(context_tokens=16, expected_queries=1, session_key="f1")
    assert decision_forced.backend == "hybrid_crystallized"
    assert decision_forced.reason == "forced_hybrid_crystallized"
    assert decision_forced.cache_hit is False

    doc = _sample_code_doc(repeats=3)
    ctx_ids = _encode_bytes(doc)
    q_ids = _encode_bytes("return x + y\n")

    out_forced = forced_router.query_context(
        model=model,
        context_ids=ctx_ids,
        query_ids=q_ids,
        session_key="f1",
        source_text=doc,
    )
    assert out_forced.backend_used == "hybrid_crystallized"
    assert out_forced.escalated_from_spill is False
    assert out_forced.logits.shape == (1, q_ids.shape[1], model.config.vocab_size)
    assert forced_router.has_cached_session("f1")

    # Second query hits warm LRU cache
    out_forced_2 = forced_router.query_context(
        model=model,
        context_ids=ctx_ids,
        query_ids=q_ids,
        session_key="f1",
        source_text=doc,
    )
    assert out_forced_2.backend_used == "hybrid_crystallized"
    assert out_forced_2.route.cache_hit is True
    assert torch.allclose(out_forced.logits, out_forced_2.logits, atol=1e-6)

    # B) Auto mode with attention_mode="hybrid_crystallized"
    auto_router = HybridServingRouter(
        cls_config=CLSV2Config(
            attention_mode="hybrid_crystallized",
            chunk_size=64,
            crystallized_frontier_tokens=32,
            crystallized_ward_atoms=16,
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

    # Long context -> hybrid_crystallized
    d_long = auto_router.decide_route(context_tokens=128, expected_queries=1)
    assert d_long.backend == "hybrid_crystallized"
    assert "hybrid_crystallized" in d_long.reason

    # Multi-query -> hybrid_crystallized
    d_multi = auto_router.decide_route(context_tokens=16, expected_queries=2)
    assert d_multi.backend == "hybrid_crystallized"
    assert "hybrid_crystallized" in d_multi.reason

    # Populate LRU session "s1"
    out_s1 = auto_router.query_context(
        model=model,
        context_ids=ctx_ids,
        query_ids=q_ids,
        session_key="s1",
        expected_queries=2,
        source_text=doc,
    )
    assert out_s1.backend_used == "hybrid_crystallized"
    assert auto_router.has_cached_session("s1")

    # Warm cache hit even with short context & single query
    d_warm = auto_router.decide_route(context_tokens=16, expected_queries=1, session_key="s1")
    assert d_warm.backend == "hybrid_crystallized"
    assert d_warm.cache_hit is True

    # apply_diff() increments cached crystallized state cleanly
    state_before = auto_router._crystallized_sessions["s1"]
    tokens_before = state_before.total_tokens_seen
    diff_ids = _encode_bytes("def added_fn(z: int) -> int:\n    return z * 2\n")
    updated_state = auto_router.apply_diff(model=model, session_key="s1", diff_token_ids=diff_ids)
    assert updated_state.total_tokens_seen == tokens_before + diff_ids.shape[1]

    out_after_diff = auto_router.query_context(
        model=model,
        context_ids=ctx_ids,
        query_ids=q_ids,
        session_key="s1",
    )
    assert out_after_diff.backend_used == "hybrid_crystallized"
    assert out_after_diff.logits.shape == (1, q_ids.shape[1], model.config.vocab_size)

    # LRU eviction with max_cached_sessions=2
    auto_router.query_context(model=model, context_ids=ctx_ids, query_ids=q_ids, session_key="s2", expected_queries=2)
    auto_router.query_context(model=model, context_ids=ctx_ids, query_ids=q_ids, session_key="s3", expected_queries=2)
    assert auto_router.cached_session_count == 2
    assert not auto_router.has_cached_session("s1")
    assert auto_router.has_cached_session("s2")
    assert auto_router.has_cached_session("s3")


# ---------------------------------------------------------------------------
# 4. Batched CLSV2Engine.query_crystallized()
# ---------------------------------------------------------------------------


def test_engine_query_crystallized_batched_matches_single() -> None:
    model = _make_mini_model(seed=1406)
    cfg = CLSV2Config(
        attention_mode="crystallized",
        chunk_size=64,
        crystallized_frontier_tokens=32,
        crystallized_ward_atoms=16,
        pin_sink_tokens=1,
    )
    engine = CLSV2Engine(cfg)

    doc = _sample_code_doc(repeats=5)
    ctx_ids = _encode_bytes(doc)
    state = engine.prefill_crystallized(model, ctx_ids)
    tokens_before = state.total_tokens_seen

    q_len = 14
    gen = torch.Generator().manual_seed(1407)
    q_batch = torch.randint(32, 126, (3, q_len), generator=gen, dtype=torch.long)

    logits_batch, ms_batch = engine.query_crystallized(model, state, q_batch)
    assert logits_batch.shape == (3, q_len, model.config.vocab_size)
    assert ms_batch >= 0.0
    assert state.total_tokens_seen == tokens_before

    for b in range(3):
        logits_single, _ = engine.query_crystallized(model, state, q_batch[b : b + 1])
        assert logits_single.shape == (1, q_len, model.config.vocab_size)
        assert torch.allclose(logits_batch[b], logits_single[0], atol=1e-5), (
            f"Crystallized batch element {b} diverged from B=1 query: "
            f"max_diff={(logits_batch[b] - logits_single[0]).abs().max().item():.3e}"
        )
