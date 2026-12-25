# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Focused test suite verifying v1.3.0 / Wave 1 improvements.

Covers:
  1. CLSV2Config v0.4.0 trust-region/habituation + sink/crystallized fields & validation.
  2. Real neocortex_dtype="fp8" packing, unpacking, uint8 E4M3FN storage, and serialization round-trip.
  3. CLSV2Register v2 HMAC tamper detection on cfg_blob and meta_blob + full config round-trip.
  4. Pinned Token-0 attention sink retention in HippocampusEpisodicStore.
  5. Fail-closed merge_diff_pack() base-truncation tracking in WholeSymbolSpillBoundary.
  6. HuggingFace DynamicCache-like INT4/INT8 quantization & fresh reconstruction in quantize_kv_cache().
  7. CLSV2Session.resolved_modules pre-resolution & reuse across repeated queries with identical logits.
"""

from __future__ import annotations

import struct
from typing import List

import pytest
import torch
import torch.nn as nn

from hybrid_cls_v2 import (
    CLSV2Config,
    CLSV2Engine,
    CLSV2Register,
    HippocampusEpisodicStore,
    Qwen4HybridMiniConfig,
    Qwen4HybridMiniModel,
    measure_physical_tensor_bytes,
    quantize_kv_cache,
)
from hybrid_cls_v2.router import CandidateSpan, RoutingProfile


def _make_mini_model(seed: int = 130) -> Qwen4HybridMiniModel:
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
    model = Qwen4HybridMiniModel(cfg).eval()
    return model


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
# 1. CLSV2Config v0.4.0 trust-region/habituation + sink/crystallized fields
# ---------------------------------------------------------------------------


def test_config_exposes_all_v130_fields_and_validates() -> None:
    cfg = CLSV2Config()

    # 5 v0.4.0 trust-region / habituation fields
    assert cfg.ttt_ref_chunks == pytest.approx(4.0)
    assert cfg.ttt_trust_region_max_norm == pytest.approx(0.15)
    assert cfg.ttt_habituation_skip_nll == pytest.approx(0.35)
    assert cfg.ttt_habituation_tok_nll == pytest.approx(0.55)
    assert cfg.ttt_habituation_min_novelty == pytest.approx(0.08)

    # 5 attention-sink / crystallized fields
    assert cfg.pin_sink_tokens == 1
    assert cfg.attention_mode == "cls_v2"
    assert cfg.crystallized_frontier_tokens == 128
    assert cfg.crystallized_ward_atoms == 128
    assert cfg.crystallized_sharpness_threshold == pytest.approx(0.35)

    # Valid non-default combinations
    custom = CLSV2Config(
        ttt_ref_chunks=8.0,
        ttt_trust_region_max_norm=0.0,
        ttt_habituation_skip_nll=0.0,
        ttt_habituation_tok_nll=0.0,
        ttt_habituation_min_novelty=1.0,
        pin_sink_tokens=0,
        attention_mode="hybrid_crystallized",
        crystallized_frontier_tokens=8,
        crystallized_ward_atoms=8,
        crystallized_sharpness_threshold=0.5,
    )
    assert custom.attention_mode == "hybrid_crystallized"

    # Invalid values must raise ValueError
    invalid_kwargs = [
        {"ttt_ref_chunks": 0.0},
        {"ttt_ref_chunks": -1.0},
        {"ttt_trust_region_max_norm": -0.01},
        {"ttt_habituation_skip_nll": -0.1},
        {"ttt_habituation_tok_nll": -0.1},
        {"ttt_habituation_min_novelty": -0.05},
        {"ttt_habituation_min_novelty": 1.05},
        {"pin_sink_tokens": -1},
        {"attention_mode": "invalid_mode"},
        {"crystallized_frontier_tokens": 7},
        {"crystallized_ward_atoms": 4},
        {"crystallized_sharpness_threshold": 0.0},
        {"crystallized_sharpness_threshold": 1.0},
        {"crystallized_sharpness_threshold": -0.2},
    ]
    for bad in invalid_kwargs:
        with pytest.raises(ValueError):
            CLSV2Config(**bad)


# ---------------------------------------------------------------------------
# 2. Real neocortex_dtype="fp8" packing / unpacking / serialization round-trip
# ---------------------------------------------------------------------------


def test_fp8_neocortex_pack_unpack_and_roundtrip() -> None:
    model = _make_mini_model(seed=42)
    doc = _sample_code_doc(repeats=4)
    tok_ids = _encode_bytes(doc)
    query_ids = _encode_bytes("def compute_metric_0(")

    cfg = CLSV2Config(
        budget_bytes=32 * 1024,
        neocortex_dtype="fp8",
        ttt_steps=1,
        chunk_size=64,
        chunk_overlap=8,
        use_hypernet_init=True,
    )
    engine = CLSV2Engine(cfg)
    reg = engine.prefill(model, tok_ids, source_text=doc, repo_id="repo-fp8")

    assert reg.neocortex.plan.dtype == "fp8"
    assert reg.neocortex.plan.rank > 0
    assert reg.exact_bytes() == measure_physical_tensor_bytes(reg)
    assert reg.exact_bytes() <= cfg.budget_bytes

    if hasattr(torch, "float8_e4m3fn"):
        assert reg.neocortex.q_weights.dtype == torch.uint8

    # Serialization round-trip
    blob = reg.serialize()
    reg2 = CLSV2Register.deserialize(
        blob, expected_repo_id="repo-fp8", hmac_key=cfg.isolation_hmac_key
    )
    assert reg2.neocortex.plan.dtype == "fp8"
    assert reg2.exact_bytes() == measure_physical_tensor_bytes(reg2)
    assert reg2.exact_bytes() == reg.exact_bytes()
    assert reg2.neocortex.q_weights.dtype == reg.neocortex.q_weights.dtype
    assert torch.equal(reg2.neocortex.q_weights, reg.neocortex.q_weights)
    assert torch.equal(reg2.neocortex.scales, reg.neocortex.scales)

    # Unpack + query produce finite identical logits
    sess1 = engine.materialize_session(model, reg)
    sess2 = engine.materialize_session(model, reg2)
    out1 = engine.query(model, sess1, query_ids)
    out2 = engine.query(model, sess2, query_ids)

    assert torch.isfinite(out1.logits).all()
    assert torch.isfinite(out2.logits).all()
    assert torch.allclose(out1.logits, out2.logits, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. CLSV2Register v2 HMAC tamper detection & full config round-trip
# ---------------------------------------------------------------------------


def test_register_v2_hmac_tamper_detection_and_config_roundtrip() -> None:
    model = _make_mini_model(seed=77)
    doc = _sample_code_doc(repeats=3)
    tok_ids = _encode_bytes(doc)
    secret_key = b"unit-test-hmac-key-v2-isolation"

    cfg = CLSV2Config(
        budget_bytes=24 * 1024,
        salience_mode="intrinsic",
        ttt_steps=1,
        ttt_ref_chunks=6.0,
        ttt_trust_region_max_norm=0.22,
        ttt_habituation_skip_nll=0.41,
        ttt_habituation_tok_nll=0.63,
        ttt_habituation_min_novelty=0.14,
        pin_sink_tokens=2,
        attention_mode="hybrid_crystallized",
        crystallized_frontier_tokens=64,
        crystallized_ward_atoms=96,
        crystallized_sharpness_threshold=0.42,
        neocortex_dtype="fp8",
        chunk_size=64,
        chunk_overlap=8,
        isolation_hmac_key=secret_key,
    )
    engine = CLSV2Engine(cfg)
    reg = engine.prefill(model, tok_ids, source_text=doc, repo_id="org/v2-hmac-repo")
    blob = reg.serialize(hmac_key=secret_key)

    # Parse v2 header to find exact byte spans of cfg_blob and meta_blob
    hdr_fmt = "<8sI32s32sIIIII"
    hdr_size = struct.calcsize(hdr_fmt)
    magic, version, _rh, _tag, repo_len, cfg_len, meta_len, _neo_len, _hip_len = (
        struct.unpack_from(hdr_fmt, blob, 0)
    )
    assert magic == b"CLSV2REG"
    assert version == 2
    assert cfg_len > 0 and meta_len > 0

    cfg_start = hdr_size + repo_len
    meta_start = cfg_start + cfg_len

    # Tamper 1 byte inside cfg_blob -> must fail HMAC verification
    tampered_cfg = bytearray(blob)
    tampered_cfg[cfg_start + cfg_len // 2] ^= 0x01
    with pytest.raises(ValueError, match="HMAC"):
        CLSV2Register.deserialize(
            bytes(tampered_cfg),
            expected_repo_id="org/v2-hmac-repo",
            hmac_key=secret_key,
        )

    # Tamper 1 byte inside meta_blob -> must fail HMAC verification
    tampered_meta = bytearray(blob)
    tampered_meta[meta_start + meta_len // 2] ^= 0x01
    with pytest.raises(ValueError, match="HMAC"):
        CLSV2Register.deserialize(
            bytes(tampered_meta),
            expected_repo_id="org/v2-hmac-repo",
            hmac_key=secret_key,
        )

    # Untampered round-trip preserves all config fields
    restored = CLSV2Register.deserialize(
        blob, expected_repo_id="org/v2-hmac-repo", hmac_key=secret_key
    )
    assert restored.verify_isolation("org/v2-hmac-repo", hmac_key=secret_key)
    rc = restored.config
    assert rc.salience_mode == "intrinsic"
    assert rc.ttt_ref_chunks == pytest.approx(6.0)
    assert rc.ttt_trust_region_max_norm == pytest.approx(0.22)
    assert rc.ttt_habituation_skip_nll == pytest.approx(0.41)
    assert rc.ttt_habituation_tok_nll == pytest.approx(0.63)
    assert rc.ttt_habituation_min_novelty == pytest.approx(0.14)
    assert rc.pin_sink_tokens == 2
    assert rc.attention_mode == "hybrid_crystallized"
    assert rc.crystallized_frontier_tokens == 64
    assert rc.crystallized_ward_atoms == 96
    assert rc.crystallized_sharpness_threshold == pytest.approx(0.42)
    assert rc.neocortex_dtype == "fp8"


# ---------------------------------------------------------------------------
# 4. Pinned Token-0 attention sink in HippocampusEpisodicStore
# ---------------------------------------------------------------------------


def test_hippocampus_pins_token_zero_attention_sink() -> None:
    model = _make_mini_model(seed=11)
    # Use a unique leading token ('~' = 126) that never appears anywhere else in the doc
    doc = "~" + _sample_code_doc(repeats=10)
    assert "~" not in doc[1:]

    tok_ids = _encode_bytes(doc)
    token_0 = int(tok_ids[0, 0].item())

    cfg = CLSV2Config(
        budget_bytes=16 * 1024,
        max_hippocampus_tokens=128,
        pin_sink_tokens=1,
        ttt_steps=0,
        use_hypernet_init=False,
        chunk_size=64,
        chunk_overlap=8,
    )
    assert int(tok_ids.shape[1]) > cfg.max_hippocampus_tokens

    engine = CLSV2Engine(cfg)
    reg = engine.prefill(model, tok_ids, source_text=doc, repo_id="sink-test")

    hippo_toks = reg.hippocampus_token_ids()
    assert int(hippo_toks.numel()) > 0
    assert int(hippo_toks.numel()) <= reg.hippocampus.token_capacity
    assert int(hippo_toks[0].item()) == token_0


# ---------------------------------------------------------------------------
# 5. Fail-closed merge_diff_pack() base-truncation tracking
# ---------------------------------------------------------------------------


def _make_routing_profile(length: int, candidate_spans: List[CandidateSpan]) -> RoutingProfile:
    return RoutingProfile(
        surprisal_bits=torch.full((length,), 2.0),
        entropy_bits=torch.full((length,), 2.0),
        ambient_bpb=torch.full((length,), 2.0),
        spike_bits=torch.zeros(length),
        window_excess_bits=torch.zeros(length),
        is_noise=torch.zeros(length, dtype=torch.bool),
        neo_gate=torch.ones(length),
        regime_fracs={
            "regime1_structured": 1.0,
            "regime2_episodic_spike": 0.0,
            "regime3_noise_shed": 0.0,
        },
        candidate_spans=candidate_spans,
        site_records=[],
        flops=0.0,
        noise_shed_ratio=0.0,
    )


def test_merge_diff_pack_tracks_base_truncation_fail_closed() -> None:
    cfg = CLSV2Config(
        budget_bytes=16 * 1024,
        max_hippocampus_tokens=64,
        pin_sink_tokens=1,
    )
    store = HippocampusEpisodicStore(cfg)

    # Base document fills the 64-token Hippocampus completely
    base_text = "A" * 64
    base_ids = _encode_bytes(base_text)
    base_len = int(base_ids.shape[1])
    base_profile = _make_routing_profile(base_len, candidate_spans=[])
    base_packed, _ = store.select_and_pack(base_ids, base_profile, vocab_size=256)
    assert base_packed.num_valid_tokens == 64
    assert base_packed.spill_boundary.evicted_symbol_count == 0

    # Critical diff of 48 tokens forces base truncation because 64 + 1 + 48 > 64
    diff_text = "SECRET_TOKEN = 'sk-critical-99887766554433221100'"
    diff_ids = _encode_bytes(diff_text)
    diff_len = int(diff_ids.shape[1])
    critical_span = CandidateSpan(
        start_tok=0,
        end_tok=diff_len,
        score=100.0,
        excess_bits=64.0,
        symbol="SECRET_TOKEN",
        kind="secret_assignment",
        is_critical=True,
    )
    diff_profile = _make_routing_profile(diff_len, candidate_spans=[critical_span])

    merged, _ = store.merge_diff_pack(
        base_packed=base_packed,
        diff_token_ids=diff_ids,
        diff_profile=diff_profile,
        vocab_size=256,
    )
    assert merged.num_valid_tokens <= 64
    assert merged.spill_boundary.evicted_symbol_count > 0
    assert merged.spill_boundary.excess_dropped_bits > 0.0


# ---------------------------------------------------------------------------
# 6. HF DynamicCache-like INT4 / INT8 quantization in quantize_kv_cache()
# ---------------------------------------------------------------------------


class _MockDynamicCache:
    """Minimal HuggingFace 4.x DynamicCache stand-in with .key_cache / .value_cache."""

    def __init__(self) -> None:
        self.key_cache: List[torch.Tensor] = []
        self.value_cache: List[torch.Tensor] = []
        self._seen_tokens: int = 0


@pytest.mark.parametrize("bits", [4, 8])
def test_quantize_kv_cache_hf_dynamic_cache_like(bits: int) -> None:
    torch.manual_seed(99)
    cache = _MockDynamicCache()
    n_layers = 4
    num_tokens = 32
    shape = (1, 2, num_tokens, 16)
    for _ in range(n_layers):
        cache.key_cache.append(torch.randn(shape, dtype=torch.float32))
        cache.value_cache.append(torch.randn(shape, dtype=torch.float32))
    cache._seen_tokens = num_tokens

    raw_bytes = sum(
        int(t.untyped_storage().nbytes())
        for t in (cache.key_cache + cache.value_cache)
    )

    session_kv = quantize_kv_cache(cache, num_tokens=num_tokens, bits=bits)
    assert session_kv.layers is not None
    assert len(session_kv.layers) == n_layers
    assert session_kv.raw_fallback_cache is None
    assert session_kv.exact_bytes() < raw_bytes

    mat1 = session_kv.materialize_for_query(device=torch.device("cpu"))
    mat2 = session_kv.materialize_for_query(device=torch.device("cpu"))

    assert isinstance(mat1, _MockDynamicCache)
    assert isinstance(mat2, _MockDynamicCache)
    assert mat1 is not cache
    assert mat2 is not mat1
    assert len(mat1.key_cache) == n_layers
    assert len(mat1.value_cache) == n_layers
    assert mat1._seen_tokens == num_tokens

    tol = 0.65 if bits == 4 else 0.05
    for idx in range(n_layers):
        assert mat1.key_cache[idx].shape == shape
        assert mat1.value_cache[idx].shape == shape
        assert torch.allclose(mat1.key_cache[idx], cache.key_cache[idx], atol=tol)
        assert torch.allclose(mat1.value_cache[idx], cache.value_cache[idx], atol=tol)


# ---------------------------------------------------------------------------
# 7. CLSV2Session.resolved_modules populated and reused across queries
# ---------------------------------------------------------------------------


def test_session_resolved_modules_populated_and_reused_across_queries() -> None:
    model = _make_mini_model(seed=2026)
    doc = _sample_code_doc(repeats=4)
    tok_ids = _encode_bytes(doc)
    query_ids = _encode_bytes("return (x * 3 + y)")

    cfg = CLSV2Config(
        budget_bytes=24 * 1024,
        ttt_steps=1,
        use_hypernet_init=True,
        chunk_size=64,
        chunk_overlap=8,
    )
    engine = CLSV2Engine(cfg)
    reg = engine.prefill(model, tok_ids, source_text=doc, repo_id="resolved-mod-test")
    session = engine.materialize_session(model, reg)

    assert session.resolved_modules is not None
    assert len(session.resolved_modules) > 0
    assert set(session.resolved_modules.keys()) == set(session.neocortex_adapters.keys())
    named_mods = dict(model.named_modules())
    for mod_name, mod in session.resolved_modules.items():
        assert isinstance(mod, nn.Module)
        assert mod is named_mods[mod_name]

    res1 = engine.query(model, session, query_ids)
    res2 = engine.query(model, session, query_ids)

    assert torch.isfinite(res1.logits).all()
    assert torch.allclose(res1.logits, res2.logits, atol=1e-6)
    assert session.query_count == 2
    assert session.hippocampus_prefill_calls == 1

    # Verify identical logits when resolved_modules is cleared (fallback resolution)
    session.resolved_modules = None
    res3 = engine.query(model, session, query_ids)
    assert torch.allclose(res1.logits, res3.logits, atol=1e-6)


# ---------------------------------------------------------------------------
# 8. HybridServingRouter crystallized mode: routing, LRU cache, and apply_diff
# ---------------------------------------------------------------------------


def test_serving_router_crystallized_mode_lru_and_diff() -> None:
    from hybrid_cls_v2 import HybridServingRouter, ServingRouterConfig

    model = _make_mini_model(seed=31415)
    doc = _sample_code_doc(repeats=3)
    base_ids = _encode_bytes(doc)
    base_len = int(base_ids.shape[1])
    query_ids = _encode_bytes("def compute_metric_0(")
    diff_ids = _encode_bytes("def added_helper(z: int) -> int:\n    return z * 2\n")
    diff_len = int(diff_ids.shape[1])

    # 1. Auto mode with CLSV2Config(attention_mode="crystallized")
    cls_cfg = CLSV2Config(
        attention_mode="crystallized",
        crystallized_frontier_tokens=32,
        crystallized_ward_atoms=32,
        chunk_size=32,
        pin_sink_tokens=1,
    )
    router = HybridServingRouter(
        cls_config=cls_cfg,
        router_config=ServingRouterConfig(
            min_cls_tokens=4096,
            min_reuse_queries=2,
            max_cached_sessions=2,
            force_mode="auto",
        ),
    )

    # Short single-shot stays on standard_kv
    out_short = router.query_context(model, base_ids, query_ids, expected_queries=1)
    assert out_short.backend_used == "standard_kv"
    assert router.cached_session_count == 0

    # Multi-query routes to crystallized and caches in LRU
    out1 = router.query_context(
        model,
        base_ids,
        query_ids,
        session_key="cryst-repo-alpha",
        expected_queries=3,
    )
    assert out1.backend_used == "crystallized"
    assert out1.route.reason == "multi_query_crystallized"
    assert out1.route.cache_hit is False
    assert out1.escalated_from_spill is False
    assert out1.cls_result is None
    assert torch.isfinite(out1.logits).all()
    assert router.cached_session_count == 1
    assert router.has_cached_session("cryst-repo-alpha") is True

    # 2nd query hits warm crystallized LRU cache with identical logits
    out2 = router.query_context(
        model,
        base_ids,
        query_ids,
        session_key="cryst-repo-alpha",
        expected_queries=1,
    )
    assert out2.backend_used == "crystallized"
    assert out2.route.reason == "warm_crystallized_cache_hit"
    assert out2.route.cache_hit is True
    assert router.cached_session_count == 1
    assert torch.allclose(out1.logits, out2.logits, atol=1e-6)

    # Incremental diff via apply_diff updates total_tokens_seen without re-prefilling
    state_after = router.apply_diff(
        model,
        session_key="cryst-repo-alpha",
        diff_token_ids=diff_ids,
    )
    assert state_after.total_tokens_seen == base_len + diff_len
    assert router.cached_session_count == 1

    out3 = router.query_context(
        model,
        base_ids,
        query_ids,
        session_key="cryst-repo-alpha",
        expected_queries=1,
    )
    assert out3.backend_used == "crystallized"
    assert out3.route.cache_hit is True
    assert torch.isfinite(out3.logits).all()

    assert router.evict_session("cryst-repo-alpha") is True
    assert router.cached_session_count == 0
    assert router.has_cached_session("cryst-repo-alpha") is False

    # 2. Explicit force_mode="crystallized"
    forced_router = HybridServingRouter(
        cls_config=CLSV2Config(
            crystallized_frontier_tokens=32,
            crystallized_ward_atoms=32,
            chunk_size=32,
        ),
        router_config=ServingRouterConfig(force_mode="crystallized", max_cached_sessions=2),
    )
    fout1 = forced_router.query_context(
        model,
        base_ids,
        query_ids,
        session_key="forced-cryst",
        expected_queries=1,
    )
    assert fout1.backend_used == "crystallized"
    assert fout1.route.reason == "forced_crystallized"
    assert fout1.route.cache_hit is False
    assert forced_router.cached_session_count == 1

    fout2 = forced_router.query_context(
        model,
        base_ids,
        query_ids,
        session_key="forced-cryst",
        expected_queries=1,
    )
    assert fout2.backend_used == "crystallized"
    assert fout2.route.cache_hit is True
    assert torch.allclose(fout1.logits, fout2.logits, atol=1e-6)

    forced_router.clear_sessions()
    assert forced_router.cached_session_count == 0
