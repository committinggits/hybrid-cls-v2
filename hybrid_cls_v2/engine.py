# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Unified Hybrid CLS-v2 Engine: O(1) Constant-Memory Prefill, Session Materialization & Query.

Wires all 4 stages cleanly:
  - Stage 1: `AmbientSurprisalRouter` + `SiteTableExtractor` (O(L) 3-regime noise shedding + window-integral spans)
  - Stage 2: `NeocortexFastWeights` (>= 90% of B INT8/FP8 Delta W across 7 hybrid targets + FP32 router guard)
  - Stage 3: `HippocampusEpisodicStore` (<= 10% of B episodic store + once-per-session INT4/INT8 KV cache)
  - Stage 4: `WholeSymbolSpillBoundary` (>= 64 B whole-symbol Bloom + excess_dropped_bits + saturation fuse)
"""

from __future__ import annotations

import hashlib
import hmac
import inspect
import json
import struct
import time
from dataclasses import dataclass, field, fields
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .config import CLSV2Config
from .crystallized import (
    CrystallizedConfig,
    CrystallizedModelState,
    crystallize_model_prefill,
    crystallize_model_query,
)
from .hippocampus import HippocampusEpisodicStore, PackedHippocampus, SessionKVCache
from .model_compat import infer_vocab_size, model_forward
from .neocortex import (
    NeocortexFastWeights,
    PackedNeocortex,
    enforce_fp32_routers,
    resolve_adapter_modules,
)
from .router import AmbientSurprisalRouter
from .spill_boundary import SpillDecision

_SER_MAGIC = b"CLSV2REG"
_SER_VERSION = 2


def _hash_repo_id(repo_id: Optional[str]) -> bytes:
    raw = (repo_id or "").encode("utf-8")
    return hashlib.sha256(raw).digest()


def _serialize_cfg_meta(config: CLSV2Config, meta: Dict[str, float]) -> Tuple[bytes, bytes]:
    """Deterministically serialize all CLSV2Config fields (excluding isolation_hmac_key) and meta."""
    cfg_dict: Dict[str, Any] = {}
    for f in fields(config):
        if f.name == "isolation_hmac_key":
            continue
        val = getattr(config, f.name)
        if isinstance(val, tuple):
            val = list(val)
        cfg_dict[f.name] = val
    cfg_blob = json.dumps(cfg_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    meta_blob = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return cfg_blob, meta_blob


def _compute_isolation_tag(
    repo_id_hash: bytes,
    neocortex_blob: bytes,
    hippocampus_blob: bytes,
    hmac_key: bytes,
    cfg_blob: bytes = b"",
    meta_blob: bytes = b"",
    version: int = _SER_VERSION,
) -> bytes:
    mac = hmac.new(hmac_key, digestmod=hashlib.sha256)
    mac.update(_SER_MAGIC)
    if version >= 2:
        mac.update(struct.pack("<I", version))
        mac.update(repo_id_hash)
        mac.update(
            struct.pack(
                "<IIII",
                len(cfg_blob),
                len(meta_blob),
                len(neocortex_blob),
                len(hippocampus_blob),
            )
        )
        mac.update(cfg_blob)
        mac.update(meta_blob)
        mac.update(neocortex_blob)
        mac.update(hippocampus_blob)
    else:
        mac.update(repo_id_hash)
        mac.update(struct.pack("<II", len(neocortex_blob), len(hippocampus_blob)))
        mac.update(neocortex_blob)
        mac.update(hippocampus_blob)
    return mac.digest()


def measure_physical_tensor_bytes(obj: Any) -> int:
    """Recursively measure deduplicated physical `untyped_storage().nbytes()` of all tensors in `obj`."""
    seen_objs: set[int] = set()
    seen_storages: set[Tuple[int, int]] = set()
    total = 0

    def _walk(x: Any) -> None:
        nonlocal total
        oid = id(x)
        if oid in seen_objs:
            return
        seen_objs.add(oid)

        if isinstance(x, torch.Tensor):
            st = x.untyped_storage()
            key = (st.data_ptr(), int(st.nbytes()))
            if key not in seen_storages:
                seen_storages.add(key)
                total += int(st.nbytes())
            return
        if isinstance(x, dict):
            for k, v in x.items():
                _walk(k)
                _walk(v)
            return
        if isinstance(x, (list, tuple, set)):
            for item in x:
                _walk(item)
            return
        if hasattr(x, "__dict__"):
            for v in vars(x).values():
                _walk(v)

    _walk(obj)
    return total


@dataclass
class CLSV2Register:
    """Strictly O(1) cold register representing a prefilled repository / context window.

    Holds ONLY fixed-budget detached tensors (Neocortex >= 90% of B, Hippocampus + SpillBoundary <= 10% of B),
    O(1) scalar telemetry, and cryptographic per-repo HMAC isolation tags.
    NEVER holds O(L) tokens, source text, surprisal profiles, or autograd graphs.
    """

    config: CLSV2Config
    neocortex: PackedNeocortex
    hippocampus: PackedHippocampus
    repo_id: Optional[str]
    repo_id_hash: bytes
    isolation_tag: bytes
    meta: Dict[str, float] = field(default_factory=dict)

    def neocortex_bytes(self) -> int:
        return self.neocortex.exact_bytes()

    def hippocampus_bytes(self) -> int:
        """Exact physical bytes of Hippocampus tokens + metadata + WholeSymbolSpillBoundary."""
        return self.hippocampus.exact_bytes()

    def exact_bytes(self) -> int:
        """Exact deduplicated physical storage bytes across the entire register (strictly <= B)."""
        return self.neocortex_bytes() + self.hippocampus_bytes()

    def spill_summary(
        self, query_symbols: Optional[Sequence[str]] = None
    ) -> SpillDecision:
        """Evaluate Stage-4 WholeSymbolSpillBoundary against optional query symbols."""
        return self.hippocampus.spill_boundary.evaluate(query_symbols=query_symbols)

    def hippocampus_token_ids(self) -> torch.Tensor:
        """Return active bounded Hippocampus token IDs (strictly <= token_capacity)."""
        return self.hippocampus.active_tokens()

    def contains_text_span(self, needle: str, tokenizer: Any = None) -> bool:
        """Check whether `needle` is retained inside the bounded O(1) Hippocampus token buffer."""
        if not needle:
            return False
        toks = self.hippocampus_token_ids().tolist()
        if not toks:
            return False
        if tokenizer is not None and hasattr(tokenizer, "decode"):
            decoded = tokenizer.decode(toks)
            return needle in decoded
        # Byte-level decoding when vocab_byte_width == 1 or all tokens < 256
        if self.hippocampus.vocab_byte_width == 1 or max(toks) < 256:
            decoded = bytes(t & 0xFF for t in toks).decode("utf-8", errors="ignore")
            return needle in decoded
        return False

    def verify_isolation(
        self,
        expected_repo_id: Optional[str],
        hmac_key: Optional[bytes] = None,
    ) -> bool:
        """Verify strict per-repo HMAC-SHA256 isolation tag and repo identity."""
        key = hmac_key if hmac_key is not None else self.config.isolation_hmac_key
        exp_hash = _hash_repo_id(expected_repo_id)
        if not hmac.compare_digest(self.repo_id_hash, exp_hash):
            return False
        cfg_blob, meta_blob = _serialize_cfg_meta(self.config, self.meta)
        neo_blob = self.neocortex.to_bytes()
        hip_blob = self.hippocampus.to_bytes()
        expected_tag = _compute_isolation_tag(
            exp_hash,
            neo_blob,
            hip_blob,
            key,
            cfg_blob=cfg_blob,
            meta_blob=meta_blob,
            version=_SER_VERSION,
        )
        return hmac.compare_digest(self.isolation_tag, expected_tag)

    def serialize(self, hmac_key: Optional[bytes] = None) -> bytes:
        """Serialize register with strict per-repo HMAC-SHA256 authentication tag."""
        key = hmac_key if hmac_key is not None else self.config.isolation_hmac_key
        cfg_blob, meta_blob = _serialize_cfg_meta(self.config, self.meta)
        repo_blob = (self.repo_id or "").encode("utf-8")[:256]
        neo_blob = self.neocortex.to_bytes()
        hip_blob = self.hippocampus.to_bytes()

        tag = _compute_isolation_tag(
            self.repo_id_hash,
            neo_blob,
            hip_blob,
            key,
            cfg_blob=cfg_blob,
            meta_blob=meta_blob,
            version=_SER_VERSION,
        )
        header = struct.pack(
            "<8sI32s32sIIIII",
            _SER_MAGIC,
            _SER_VERSION,
            self.repo_id_hash,
            tag,
            len(repo_blob),
            len(cfg_blob),
            len(meta_blob),
            len(neo_blob),
            len(hip_blob),
        )
        return header + repo_blob + cfg_blob + meta_blob + neo_blob + hip_blob

    @classmethod
    def deserialize(
        cls,
        data: bytes,
        expected_repo_id: Optional[str] = None,
        hmac_key: Optional[bytes] = None,
    ) -> "CLSV2Register":
        """Deserialize register and strictly enforce HMAC-SHA256 & per-repo isolation."""
        hdr_size = struct.calcsize("<8sI32s32sIIIII")
        if len(data) < hdr_size:
            raise ValueError("Truncated CLSV2Register payload")

        (
            magic,
            version,
            repo_id_hash,
            tag,
            repo_len,
            cfg_len,
            meta_len,
            neo_len,
            hip_len,
        ) = struct.unpack_from("<8sI32s32sIIIII", data, 0)

        if magic != _SER_MAGIC or version not in (1, _SER_VERSION):
            raise ValueError(f"Invalid CLSV2Register header: magic={magic!r}, version={version}")

        pos = hdr_size
        repo_blob = data[pos : pos + repo_len]
        pos += repo_len
        cfg_blob = data[pos : pos + cfg_len]
        pos += cfg_len
        meta_blob = data[pos : pos + meta_len]
        pos += meta_len
        neo_blob = data[pos : pos + neo_len]
        pos += neo_len
        hip_blob = data[pos : pos + hip_len]
        pos += hip_len

        if pos != len(data):
            raise ValueError("Corrupt CLSV2Register byte length")

        key = hmac_key if hmac_key is not None else CLSV2Config().isolation_hmac_key

        # Verify HMAC integrity first (before parsing untrusted JSON payloads)
        expected_tag = _compute_isolation_tag(
            repo_id_hash,
            neo_blob,
            hip_blob,
            key,
            cfg_blob=cfg_blob,
            meta_blob=meta_blob,
            version=version,
        )
        if not hmac.compare_digest(tag, expected_tag):
            raise ValueError("CLSV2Register HMAC integrity/isolation verification failed")

        # Enforce strict per-repo identity if caller provided expected_repo_id
        if expected_repo_id is not None:
            exp_hash = _hash_repo_id(expected_repo_id)
            if not hmac.compare_digest(repo_id_hash, exp_hash):
                raise ValueError("CLSV2Register cross-repo isolation mismatch")

        cfg_dict = json.loads(cfg_blob.decode("utf-8"))
        if "lora_targets" in cfg_dict and isinstance(cfg_dict["lora_targets"], list):
            cfg_dict["lora_targets"] = tuple(cfg_dict["lora_targets"])
        valid_fields = {f.name for f in fields(CLSV2Config) if f.name != "isolation_hmac_key"}
        filtered_cfg = {k: v for k, v in cfg_dict.items() if k in valid_fields}
        filtered_cfg["isolation_hmac_key"] = key
        config = CLSV2Config(**filtered_cfg)

        repo_id = repo_blob.decode("utf-8") if repo_len > 0 else None
        meta = json.loads(meta_blob.decode("utf-8"))
        neo = PackedNeocortex.from_bytes(neo_blob)
        hip = PackedHippocampus.from_bytes(hip_blob)

        # Upgrade verified v1 registers to v2 isolation_tag so verify_isolation()/serialize() agree
        if version == 1:
            v2_cfg_blob, v2_meta_blob = _serialize_cfg_meta(config, meta)
            tag = _compute_isolation_tag(
                repo_id_hash,
                neo_blob,
                hip_blob,
                key,
                cfg_blob=v2_cfg_blob,
                meta_blob=v2_meta_blob,
                version=_SER_VERSION,
            )

        return cls(
            config=config,
            neocortex=neo,
            hippocampus=hip,
            repo_id=repo_id,
            repo_id_hash=repo_id_hash,
            isolation_tag=tag,
            meta=meta,
        )


@dataclass
class CLSV2Session:
    """Active materialized session holding unpacked Neocortex Delta W & once-materialized INT4/INT8 KV.

    Eliminates per-query Hippocampus raw-token replay: `hippocampus_prefill_calls` stays 1
    across all queries in the session!
    """

    register: CLSV2Register
    neocortex_adapters: Dict[str, Tuple[torch.Tensor, torch.Tensor]]
    hippocampus_kv: SessionKVCache
    hippocampus_token_count: int
    device: torch.device
    materialization_ms: float
    materialization_count: int = 1
    hippocampus_prefill_calls: int = 1
    query_count: int = 0
    resolved_modules: Optional[Dict[str, nn.Module]] = None
    crystallized_state: Optional[Any] = None
    dyadic_state: Optional[Any] = None

    @property
    def repo_id(self) -> Optional[str]:
        return self.register.repo_id

    @property
    def isolation_tag(self) -> bytes:
        return self.register.isolation_tag

    def session_kv_bytes(self) -> int:
        return self.hippocampus_kv.exact_bytes()

    def query_stats(self) -> Dict[str, Any]:
        return {
            "materialization_count": self.materialization_count,
            "hippocampus_prefill_calls": self.hippocampus_prefill_calls,
            "query_count": self.query_count,
            "hippocampus_token_count": self.hippocampus_token_count,
            "materialization_ms": self.materialization_ms,
            "session_kv_bytes": self.session_kv_bytes(),
        }


@dataclass
class CLSV2QueryResult:
    """Result returned by `CLSV2Engine.query()`."""

    logits: torch.Tensor
    spill: SpillDecision
    query_ms: float
    used_session_kv_cache: bool
    hippocampus_tokens_attended: int
    session_hit_index: int
    repo_id: Optional[str]

    @property
    def should_escalate_to_ol(self) -> bool:
        return self.spill.should_escalate_to_ol


class CLSV2Engine:
    """Production Hybrid CLS-v2 O(1) Constant-Memory Serving Engine."""

    def __init__(self, config: Optional[CLSV2Config] = None) -> None:
        self.config = config or CLSV2Config()
        self.router = AmbientSurprisalRouter(self.config)
        self.neocortex = NeocortexFastWeights(self.config)
        self.hippocampus = HippocampusEpisodicStore(self.config)

    def prefill(
        self,
        model: nn.Module,
        token_ids: torch.Tensor,
        source_text: Optional[str] = None,
        site_table: Optional[Sequence[Any]] = None,
        repo_id: Optional[str] = None,
        offset_mapping: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> CLSV2Register:
        """Compress an arbitrarily long context x_{1:L} into a strictly O(1) CLSV2Register in O(L) time."""
        t0 = time.perf_counter()

        if token_ids.ndim == 1:
            token_ids = token_ids.unsqueeze(0)
        if token_ids.ndim != 2 or token_ids.shape[0] != 1:
            raise ValueError(f"Expected token_ids shape [1, L] or [L], got {tuple(token_ids.shape)}")

        if self.config.fp32_router_guard:
            enforce_fp32_routers(model, strict=False)

        L = int(token_ids.shape[1])
        vocab_size = infer_vocab_size(model)

        # Stage 1: O(L) 3-Regime Ambient Surprisal + Window-Integral + AST SiteTable routing
        profile = self.router.route(
            model=model,
            token_ids=token_ids,
            source_text=source_text,
            site_table=site_table,
            collect_hidden_summary=self.config.use_hypernet_init,
            offset_mapping=offset_mapping,
        )

        # Stage 2: >= 90% Neocortex Fast Weights (Hypernet Delta W_0 + 1-step Online-TTT, noise-gated)
        packed_neo, neo_stats = self.neocortex.prefill(
            model=model,
            token_ids=token_ids,
            neo_gate=profile.neo_gate,
            hidden_summary=profile.chunk_hidden_summary,
        )

        # Stage 3 + Stage 4: <= 10% Hippocampus Episodic Store + WholeSymbolSpillBoundary
        packed_hip, hip_stats = self.hippocampus.select_and_pack(
            token_ids=token_ids,
            profile=profile,
            vocab_size=vocab_size,
        )

        prefill_ms = (time.perf_counter() - t0) * 1000.0
        total_flops = float(profile.flops + neo_stats.get("neocortex_flops", 0.0))

        # Strictly O(1) scalar-only telemetry (zero raw secrets, zero O(L) buffers!)
        meta: Dict[str, float] = {
            "prefix_len": float(L),
            "prefill_ms": float(prefill_ms),
            "prefill_flops": total_flops,
            "prefill_flops_per_tok": total_flops / max(L, 1),
            "noise_shed_ratio": float(profile.noise_shed_ratio),
            "regime1_frac": float(profile.regime_fracs["regime1_structured"]),
            "regime2_frac": float(profile.regime_fracs["regime2_episodic_spike"]),
            "regime3_frac": float(profile.regime_fracs["regime3_noise_shed"]),
            "retained_spans": float(hip_stats["retained_spans"]),
            "evicted_candidates": float(hip_stats["evicted_candidates"]),
            "hippocampus_valid_tokens": float(packed_hip.num_valid_tokens),
            "ttt_steps_run": float(neo_stats.get("ttt_steps_run", 0.0)),
            "ttt_chunks_skipped_noise": float(neo_stats.get("ttt_chunks_skipped_noise", 0.0)),
            "lora_rank": float(neo_stats.get("lora_rank", 0.0)),
            "lora_target_count": float(neo_stats.get("lora_target_count", 0.0)),
        }

        # Cryptographic per-repo isolation binding (v2 authenticates cfg + meta + neo + hip)
        repo_hash = _hash_repo_id(repo_id)
        cfg_blob, meta_blob = _serialize_cfg_meta(self.config, meta)
        neo_blob = packed_neo.to_bytes()
        hip_blob = packed_hip.to_bytes()
        iso_tag = _compute_isolation_tag(
            repo_hash,
            neo_blob,
            hip_blob,
            self.config.isolation_hmac_key,
            cfg_blob=cfg_blob,
            meta_blob=meta_blob,
            version=_SER_VERSION,
        )

        register = CLSV2Register(
            config=self.config,
            neocortex=packed_neo,
            hippocampus=packed_hip,
            repo_id=repo_id,
            repo_id_hash=repo_hash,
            isolation_tag=iso_tag,
            meta=meta,
        )

        # Hard O(1) memory budget enforcement
        if register.hippocampus_bytes() > self.config.hippocampus_budget_bytes:
            raise RuntimeError(
                f"Hippocampus bytes ({register.hippocampus_bytes()}) > 10% budget "
                f"({self.config.hippocampus_budget_bytes})"
            )
        if register.exact_bytes() > self.config.budget_bytes:
            raise RuntimeError(
                f"Register bytes ({register.exact_bytes()}) > budget ({self.config.budget_bytes})"
            )

        return register

    def update_diff(
        self,
        model: nn.Module,
        base_register: CLSV2Register,
        diff_token_ids: torch.Tensor,
        diff_text: Optional[str] = None,
        diff_site_table: Optional[Sequence[Any]] = None,
        offset_mapping: Optional[Sequence[Tuple[int, int]]] = None,
        retention_decay: float = 0.96,
    ) -> CLSV2Register:
        """Incrementally update an existing O(1) CLSV2Register on a git diff in O(|diff|) time.

        Avoids full-repository re-prefill on every commit while preserving strict O(1) register
        bytes (<= B, Hippocampus <= 10% B), per-repo HMAC isolation, Regime-3 noise immunity,
        and fail-closed WholeSymbolSpillBoundary semantics.
        """
        t0 = time.perf_counter()

        if diff_token_ids.ndim == 1:
            diff_token_ids = diff_token_ids.unsqueeze(0)
        if diff_token_ids.ndim != 2 or diff_token_ids.shape[0] != 1:
            raise ValueError(
                f"Expected diff_token_ids shape [1, D] or [D], got {tuple(diff_token_ids.shape)}"
            )

        if not base_register.verify_isolation(
            base_register.repo_id, hmac_key=self.config.isolation_hmac_key
        ):
            raise ValueError("base_register failed HMAC-SHA256 isolation check before update_diff()")

        if self.config.fp32_router_guard:
            enforce_fp32_routers(model, strict=False)

        D = int(diff_token_ids.shape[1])
        vocab_size = infer_vocab_size(model)

        # Stage 1: O(|diff|) 3-Regime routing + SiteTable extraction on diff only
        diff_profile = self.router.route(
            model=model,
            token_ids=diff_token_ids,
            source_text=diff_text,
            site_table=diff_site_table,
            collect_hidden_summary=False,
            offset_mapping=offset_mapping,
        )

        # Stage 2: Warm-started O(|diff|) Neocortex update with retention decay
        packed_neo, neo_stats = self.neocortex.prefill(
            model=model,
            token_ids=diff_token_ids,
            neo_gate=diff_profile.neo_gate,
            hidden_summary=None,
            base_packed=base_register.neocortex,
            retention_decay=retention_decay,
        )

        # Stage 3 + Stage 4: Incremental Hippocampus span merge + conservative SpillBoundary merge
        packed_hip, hip_stats = self.hippocampus.merge_diff_pack(
            base_packed=base_register.hippocampus,
            diff_token_ids=diff_token_ids,
            diff_profile=diff_profile,
            vocab_size=vocab_size,
        )

        update_ms = (time.perf_counter() - t0) * 1000.0
        diff_flops = float(diff_profile.flops + neo_stats.get("neocortex_flops", 0.0))

        prev_meta = dict(base_register.meta)
        meta: Dict[str, float] = {
            "prefix_len": float(prev_meta.get("prefix_len", 0.0)) + float(D),
            "last_diff_len": float(D),
            "last_diff_update_ms": float(update_ms),
            "last_diff_flops": diff_flops,
            "diff_updates_applied": float(prev_meta.get("diff_updates_applied", 0.0)) + 1.0,
            "prefill_ms": float(prev_meta.get("prefill_ms", 0.0)),
            "prefill_flops": float(prev_meta.get("prefill_flops", 0.0)) + diff_flops,
            "noise_shed_ratio": float(diff_profile.noise_shed_ratio),
            "retained_spans": float(hip_stats.get("retained_spans", 0)),
            "evicted_candidates": float(hip_stats.get("evicted_candidates", 0)),
            "hippocampus_valid_tokens": float(packed_hip.num_valid_tokens),
            "ttt_steps_run": float(neo_stats.get("ttt_steps_run", 0.0)),
            "ttt_chunks_skipped_noise": float(neo_stats.get("ttt_chunks_skipped_noise", 0.0)),
            "lora_rank": float(neo_stats.get("lora_rank", prev_meta.get("lora_rank", 0.0))),
            "lora_target_count": float(
                neo_stats.get("lora_target_count", prev_meta.get("lora_target_count", 0.0))
            ),
        }

        repo_id = base_register.repo_id
        repo_hash = base_register.repo_id_hash
        cfg_blob, meta_blob = _serialize_cfg_meta(self.config, meta)
        neo_blob = packed_neo.to_bytes()
        hip_blob = packed_hip.to_bytes()
        iso_tag = _compute_isolation_tag(
            repo_hash,
            neo_blob,
            hip_blob,
            self.config.isolation_hmac_key,
            cfg_blob=cfg_blob,
            meta_blob=meta_blob,
            version=_SER_VERSION,
        )

        updated = CLSV2Register(
            config=self.config,
            neocortex=packed_neo,
            hippocampus=packed_hip,
            repo_id=repo_id,
            repo_id_hash=repo_hash,
            isolation_tag=iso_tag,
            meta=meta,
        )

        if updated.hippocampus_bytes() > self.config.hippocampus_budget_bytes:
            raise RuntimeError(
                f"Updated Hippocampus bytes ({updated.hippocampus_bytes()}) > 10% budget "
                f"({self.config.hippocampus_budget_bytes})"
            )
        if updated.exact_bytes() > self.config.budget_bytes:
            raise RuntimeError(
                f"Updated Register bytes ({updated.exact_bytes()}) > budget ({self.config.budget_bytes})"
            )
        return updated

    @torch.no_grad()
    def materialize_session(
        self,
        model: nn.Module,
        register: CLSV2Register,
        device: Optional[torch.device] = None,
    ) -> CLSV2Session:
        """Materialize unpacked Neocortex Delta W & INT4/INT8 Hippocampus KV ONCE per session."""
        t0 = time.perf_counter()

        if self.config.fp32_router_guard:
            enforce_fp32_routers(model, strict=False)

        if device is None:
            try:
                device = next(model.parameters()).device
            except StopIteration:
                device = torch.device("cpu")

        # Unpack Neocortex Delta W once (match CUDA bf16 compute dtype to avoid per-hook casts)
        adapter_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        adapters = register.neocortex.unpack(device=device, dtype=adapter_dtype)
        resolved_modules = resolve_adapter_modules(model, adapters.keys())

        # Run ONE forward pass over bounded Hippocampus tokens with Delta W applied -> INT4/INT8 KV
        with self.neocortex.apply_adapters(
            model, adapters, scale=1.0, resolved_modules=resolved_modules
        ):
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    session_kv = self.hippocampus.materialize_session_kv(
                        model=model,
                        packed=register.hippocampus,
                        device=device,
                    )
            else:
                session_kv = self.hippocampus.materialize_session_kv(
                    model=model,
                    packed=register.hippocampus,
                    device=device,
                )

        mat_ms = (time.perf_counter() - t0) * 1000.0
        prefill_calls = 1 if (register.hippocampus.num_valid_tokens > 0 and self.config.session_cache_kv) else 0

        return CLSV2Session(
            register=register,
            neocortex_adapters=adapters,
            hippocampus_kv=session_kv,
            hippocampus_token_count=register.hippocampus.num_valid_tokens,
            device=device,
            materialization_ms=mat_ms,
            materialization_count=1,
            hippocampus_prefill_calls=prefill_calls,
            query_count=0,
            resolved_modules=resolved_modules,
        )

    @torch.no_grad()
    def query(
        self,
        model: nn.Module,
        session: CLSV2Session,
        query_ids: torch.Tensor,
        query_symbols: Optional[Sequence[str]] = None,
    ) -> CLSV2QueryResult:
        """Serve a query `[B, Q]` (B >= 1) or `[Q]` from a materialized CLSV2Session with ZERO Hippocampus raw-token replay."""
        t0 = time.perf_counter()

        if query_ids.ndim == 1:
            query_ids = query_ids.unsqueeze(0)
        if query_ids.ndim != 2 or query_ids.shape[0] < 1:
            raise ValueError(
                f"Expected query_ids shape [B, Q] (B >= 1) or [Q], got {tuple(query_ids.shape)}"
            )
        bsz = int(query_ids.shape[0])

        device = query_ids.device
        spill = session.register.spill_summary(query_symbols=query_symbols)

        used_kv_cache = False
        past_kv = None
        pos_offset = 0
        if self.config.session_cache_kv and session.hippocampus_token_count > 0:
            past_kv = session.hippocampus_kv.materialize_for_query(device=device)
            if past_kv is not None:
                if bsz > 1 and isinstance(past_kv, (list, tuple)):
                    expanded_kv = []
                    for pair in past_kv:
                        if (
                            isinstance(pair, tuple)
                            and len(pair) == 2
                            and isinstance(pair[0], torch.Tensor)
                            and isinstance(pair[1], torch.Tensor)
                        ):
                            k, v = pair
                            if k.ndim >= 1 and k.shape[0] == 1:
                                k = k.expand(bsz, *k.shape[1:])
                            if v.ndim >= 1 and v.shape[0] == 1:
                                v = v.expand(bsz, *v.shape[1:])
                            expanded_kv.append((k, v))
                        else:
                            expanded_kv.append(pair)
                    past_kv = expanded_kv if isinstance(past_kv, list) else tuple(expanded_kv)
                used_kv_cache = True
                pos_offset = session.hippocampus_token_count

        with self.neocortex.apply_adapters(
            model,
            session.neocortex_adapters,
            scale=1.0,
            resolved_modules=session.resolved_modules,
        ):
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, _, _ = model_forward(
                        model,
                        query_ids,
                        past_kv=past_kv,
                        pos_offset=pos_offset,
                        use_cache=used_kv_cache,
                        return_hidden=False,
                    )
            else:
                logits, _, _ = model_forward(
                    model,
                    query_ids,
                    past_kv=past_kv,
                    pos_offset=pos_offset,
                    use_cache=False,
                    return_hidden=False,
                )

        session.query_count += 1
        query_ms = (time.perf_counter() - t0) * 1000.0

        return CLSV2QueryResult(
            logits=logits,
            spill=spill,
            query_ms=query_ms,
            used_session_kv_cache=used_kv_cache,
            hippocampus_tokens_attended=session.hippocampus_token_count if used_kv_cache else 0,
            session_hit_index=session.query_count,
            repo_id=session.repo_id,
        )

    def _compute_fast_noise_mask(
        self,
        token_ids: torch.Tensor,
        source_text: Optional[str] = None,
    ) -> torch.Tensor:
        """Compute an O(L) CPU-only Regime-3 sustained noise mask with zero model forward passes."""
        from .router import _compute_empirical_bpb, _detect_structural_noise_char_mask
        from .semantic_salience import compute_flanking_ambient

        ids_1d = token_ids[0] if token_ids.ndim == 2 else token_ids
        L = int(ids_1d.shape[0])
        if L == 0:
            return torch.zeros(0, dtype=torch.bool)

        tok_list = ids_1d.detach().cpu().tolist()
        inferred_text = source_text
        source_bytes: Optional[bytes] = None
        if source_text is not None:
            source_bytes = source_text.encode("utf-8", errors="ignore")
        elif max(tok_list) < 256:
            source_bytes = bytes(tok_list)
            printable = sum(
                1 for b in source_bytes[: min(L, 4096)] if (32 <= b <= 126) or b in (9, 10, 13)
            )
            if printable / max(min(L, 4096), 1) >= 0.85:
                inferred_text = source_bytes.decode("utf-8", errors="ignore")

        emp_bpb, _ = _compute_empirical_bpb(tok_list, source_bytes)
        ambient = compute_flanking_ambient(
            emp_bpb,
            flank_inner=int(self.config.flank_inner),
            flank_outer=int(self.config.flank_outer),
        )

        use_plugins = getattr(self.config, "salience_mode", "hybrid") in ("plugins", "hybrid")
        if inferred_text and use_plugins:
            char_noise = _detect_structural_noise_char_mask(inferred_text)
            c_len_txt = len(inferred_text)
            if c_len_txt > 0:
                if c_len_txt == L:
                    struct_noise_tok = torch.tensor(list(char_noise), dtype=torch.uint8) > 0
                else:
                    scale = float(c_len_txt) / float(L)
                    c_pref = [0] * (c_len_txt + 1)
                    acc = 0
                    for idx_c, b_val in enumerate(char_noise):
                        acc += b_val
                        c_pref[idx_c + 1] = acc
                    tok_flags = [False] * L
                    for ti in range(L):
                        c0 = min(c_len_txt, int(ti * scale))
                        c1 = min(c_len_txt, max(c0 + 1, int((ti + 1) * scale)))
                        if (c_pref[c1] - c_pref[c0]) * 2 >= (c1 - c0):
                            tok_flags[ti] = True
                    struct_noise_tok = torch.tensor(tok_flags, dtype=torch.bool)
                ambient = torch.where(
                    struct_noise_tok,
                    torch.maximum(
                        ambient,
                        torch.full_like(ambient, float(self.config.tau_noise_bpb) + 2.0),
                    ),
                    ambient,
                )

        return ambient > float(self.config.tau_noise_bpb)

    @torch.no_grad()
    def prefill_crystallized(
        self,
        model: nn.Module,
        token_ids: torch.Tensor,
        crystallized_config: Optional[CrystallizedConfig] = None,
        chunk_size: Optional[int] = None,
        use_noise_gate: Optional[bool] = None,
        source_text: Optional[str] = None,
    ) -> CrystallizedModelState:
        """Zero-gradient, strictly O(1) Crystallized Attention streaming prefill.

        When `use_noise_gate` is True (or `None` with `attention_mode == "hybrid_crystallized"`),
        computes a zero-forward-pass O(L) Regime-3 noise mask via empirical bpb + flanking ambient
        gating and passes it to `crystallize_model_prefill(..., noise_mask=noise_mask)`.
        """
        if self.config.fp32_router_guard:
            enforce_fp32_routers(model, strict=False)

        cfg = crystallized_config
        if cfg is None:
            cfg = CrystallizedConfig(
                frontier_tokens=self.config.crystallized_frontier_tokens,
                ward_atoms=self.config.crystallized_ward_atoms,
                pin_sink_tokens=self.config.pin_sink_tokens,
                sharpness_threshold=self.config.crystallized_sharpness_threshold,
            )

        eff_chunk_size = int(self.config.chunk_size if chunk_size is None else chunk_size)
        noise_gate_enabled = (
            self.config.attention_mode == "hybrid_crystallized"
            if use_noise_gate is None
            else bool(use_noise_gate)
        )
        noise_mask: Optional[torch.Tensor] = None
        if noise_gate_enabled:
            noise_mask = self._compute_fast_noise_mask(token_ids, source_text=source_text)

        if (
            noise_mask is not None
            and "noise_mask" in inspect.signature(crystallize_model_prefill).parameters
        ):
            return crystallize_model_prefill(
                model=model,
                token_ids=token_ids,
                config=cfg,
                chunk_size=eff_chunk_size,
                noise_mask=noise_mask,
            )
        return crystallize_model_prefill(
            model=model,
            token_ids=token_ids,
            config=cfg,
            chunk_size=eff_chunk_size,
        )

    @torch.no_grad()
    def query_crystallized(
        self,
        model: nn.Module,
        state: CrystallizedModelState,
        query_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, float]:
        """Serve a non-mutating query `[B, Q]` (B >= 1) or `[Q]` against a `CrystallizedModelState`, returning `(logits, query_ms)`."""
        t0 = time.perf_counter()
        if query_ids.ndim == 1:
            query_ids = query_ids.unsqueeze(0)
        if query_ids.ndim != 2 or query_ids.shape[0] < 1:
            raise ValueError(
                f"Expected query_ids shape [B, Q] (B >= 1) or [Q], got {tuple(query_ids.shape)}"
            )
        logits = crystallize_model_query(
            model=model,
            state=state,
            query_ids=query_ids,
        )
        query_ms = (time.perf_counter() - t0) * 1000.0
        return logits, query_ms

    @torch.no_grad()
    def append_crystallized(
        self,
        model: nn.Module,
        state: Any,
        new_token_ids: torch.Tensor,
        chunk_size: Optional[int] = None,
    ) -> Any:
        """Incrementally append tokens to an existing `CrystallizedModelState` in O(|new_tokens|) time."""
        from .crystallized import crystallize_model_append

        if self.config.fp32_router_guard:
            enforce_fp32_routers(model, strict=False)

        eff_chunk_size = int(chunk_size or self.config.chunk_size)
        return crystallize_model_append(
            model,
            state,
            new_token_ids,
            chunk_size=eff_chunk_size,
        )

    @torch.no_grad()
    def prefill_dyadic(
        self,
        model: nn.Module,
        token_ids: torch.Tensor,
        dyadic_config: Optional[Any] = None,
        chunk_size: Optional[int] = None,
    ) -> Any:
        """Zero-gradient 2nd-order cumulant Dyadic Attention streaming prefill."""
        from .dyadic_attention import DyadicAttentionConfig, dyadic_model_prefill

        if self.config.fp32_router_guard:
            enforce_fp32_routers(model, strict=False)

        cfg = dyadic_config
        if cfg is None:
            cfg_kwargs: Dict[str, Any] = {
                "sink_tokens": self.config.dyadic_sink_tokens,
                "block_size": self.config.dyadic_block_size,
                "hot_blocks": self.config.dyadic_hot_blocks,
                "top_k_blocks": self.config.dyadic_top_k_blocks,
                "enable_cumulant_delta": self.config.dyadic_enable_cumulant_delta,
                "use_quantized_cold": self.config.dyadic_use_quantized_cold,
            }
            if "max_cold_blocks" in inspect.signature(DyadicAttentionConfig).parameters:
                cfg_kwargs["max_cold_blocks"] = self.config.dyadic_max_cold_blocks
            cfg = DyadicAttentionConfig(**cfg_kwargs)

        eff_chunk_size = int(self.config.chunk_size if chunk_size is None else chunk_size)
        return dyadic_model_prefill(
            model=model,
            token_ids=token_ids,
            config=cfg,
            chunk_size=eff_chunk_size,
        )

    @torch.no_grad()
    def query_dyadic(
        self,
        model: nn.Module,
        state: Any,
        query_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, float]:
        """Serve a non-mutating query `[B, Q]` (B >= 1) or `[Q]` against a `DyadicModelState`, returning `(logits, query_ms)`."""
        from .dyadic_attention import dyadic_model_query

        t0 = time.perf_counter()
        if query_ids.ndim == 1:
            query_ids = query_ids.unsqueeze(0)
        if query_ids.ndim != 2 or query_ids.shape[0] < 1:
            raise ValueError(
                f"Expected query_ids shape [B, Q] (B >= 1) or [Q], got {tuple(query_ids.shape)}"
            )
        logits = dyadic_model_query(
            model=model,
            state=state,
            query_ids=query_ids,
        )
        query_ms = (time.perf_counter() - t0) * 1000.0
        return logits, query_ms

    @torch.no_grad()
    def append_dyadic(
        self,
        model: nn.Module,
        state: Any,
        new_token_ids: torch.Tensor,
        chunk_size: Optional[int] = None,
    ) -> Any:
        """Incrementally append tokens to an existing `DyadicModelState` in O(|new_tokens|) time."""
        from .dyadic_attention import dyadic_model_append

        if self.config.fp32_router_guard:
            enforce_fp32_routers(model, strict=False)

        eff_chunk_size = int(self.config.chunk_size if chunk_size is None else chunk_size)
        return dyadic_model_append(
            model,
            state,
            new_token_ids,
            chunk_size=eff_chunk_size,
        )
