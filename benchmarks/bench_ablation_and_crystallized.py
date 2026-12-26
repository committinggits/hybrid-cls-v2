#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Controlled 6-Way Ablation, Crystallized & Dyadic Attention Benchmark (GitHub Issue #1).

Directly addresses GitHub Issue #1 ("Ablations for fast-weight-only recall and
long-horizon capability retention") and compares Crystallized Attention and
2nd-Order Cumulant Dyadic Attention on the exact same `Qwen4HybridMiniModel`
with ZERO SPILL fallback:

  1. `full_kv`          : Native Full KV cache (O(L) reference)
  2. `hippocampus_only` : CLSV2Engine with `ttt_steps=0, use_hypernet_init=False`
  3. `neocortex_only`   : CLSV2Engine with `max_hippocampus_tokens=0` (fast weights only)
  4. `hybrid_cls_v2`    : CLSV2Engine with both Neocortex + Hippocampus enabled
  5. `crystallized`     : Zero-gradient `crystallize_model_prefill` + `crystallize_model_query`
                          (Fixed-State Carriers + Pinned-Sink Ward KV + exact log(count) bias)
  6. `dyadic`           : Zero-gradient `dyadic_model_prefill` + `dyadic_model_query`
                          (2nd-order cumulant Delta_b + binary carry-chain merges + exact subtraction)

Metrics reported (markdown table + optional JSON via `--output`):
  - `next_token_kl_vs_full_kv`  : Mean KL(p_full_kv || p_mode) across in-context queries
  - `top1_agree_vs_full_kv`     : Top-1 next-token agreement vs Full KV
  - `prefill_ms`                : Prefill latency (ms)
  - `query_ms`                  : Mean query latency (ms)
  - `state_bytes`               : Deduplicated physical state footprint (strictly O(1) for non-Full-KV)
  - `unrelated_prompt_drift_kl` : Mean KL(p_base || p_adapted) on held-out unrelated prompts
                                  with the adapted session active vs untouched base model
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

# Allow running directly as `python3 benchmarks/bench_ablation_and_crystallized.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hybrid_cls_v2 import (
    CLSV2Config,
    CLSV2Engine,
    Qwen4HybridMiniConfig,
    Qwen4HybridMiniModel,
    measure_physical_tensor_bytes,
    model_forward,
)
from hybrid_cls_v2.crystallized import (
    CrystallizedConfig,
    crystallize_model_prefill,
)
from hybrid_cls_v2.dyadic_attention import (
    DyadicAttentionConfig,
    dyadic_model_prefill,
    dyadic_model_query,
)

try:
    from hybrid_cls_v2.crystallized import crystallize_model_query as _crystallize_model_query
except ImportError:  # pragma: no cover - graceful fallback if query helper is unavailable
    _crystallize_model_query = None


@dataclass
class AblationRow:
    mode: str
    next_token_kl_vs_full_kv: float
    top1_agree_vs_full_kv: float
    prefill_ms: float
    query_ms: float
    state_bytes: int
    unrelated_prompt_drift_kl: float


def _encode_bytes(text: str, device: torch.device) -> torch.Tensor:
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long, device=device).unsqueeze(0)


def _build_synthetic_corpus(target_length: int) -> Tuple[str, List[str], List[str]]:
    """Build a deterministic structured code corpus of exact byte length `target_length`,
    plus in-context queries and held-out unrelated prompts.
    """
    header = (
        "# Hybrid CLS-v2 Ablation Corpus\n"
        "SERVICE_ID = 'svc-cls-9941'\n"
        "AUTH_GUARD = 'require_mfa_v2'\n\n"
    )
    chunks: List[str] = [header]
    idx = 0
    while sum(len(c) for c in chunks) < target_length:
        chunks.append(
            f"def handler_{idx:03d}(req_id: int, limit: int = {16 + (idx % 32)}) -> int:\n"
            f"    if req_id < 0 or limit <= 0:\n"
            f"        return -1\n"
            f"    return ((req_id * 7 + {idx}) % limit)\n\n"
        )
        idx += 1
    doc = "".join(chunks)[:target_length]

    in_context_queries = [
        "def handler_000(req_id: int, limit: int =",
        "    if req_id < 0 or limit <= 0:\n        return ",
        "SERVICE_ID = '",
    ]
    unrelated_prompts = [
        "The quick brown fox jumps over the lazy dog near the river bank.",
        "SELECT customer_id, SUM(amount) FROM invoices GROUP BY customer_id;",
        "In thermodynamics, entropy measures the number of microscopic configurations.",
    ]
    return doc, in_context_queries, unrelated_prompts


def _next_token_kl(ref_logits: torch.Tensor, cand_logits: torch.Tensor) -> float:
    """Compute KL(p_ref || p_cand) >= 0 in FP32 on the final token logits."""
    p_log = F.log_softmax(ref_logits.detach().float().reshape(-1), dim=-1)
    q_log = F.log_softmax(cand_logits.detach().float().reshape(-1), dim=-1)
    p = p_log.exp()
    kl = torch.sum(p * (p_log - q_log)).clamp(min=0.0)
    return float(kl.item())


def _top1_match(ref_logits: torch.Tensor, cand_logits: torch.Tensor) -> float:
    ref_tok = int(torch.argmax(ref_logits.detach().float().reshape(-1)).item())
    cand_tok = int(torch.argmax(cand_logits.detach().float().reshape(-1)).item())
    return 1.0 if ref_tok == cand_tok else 0.0


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def _measure_base_unrelated_logits(
    model: Qwen4HybridMiniModel,
    unrelated_ids: List[torch.Tensor],
) -> List[torch.Tensor]:
    outs: List[torch.Tensor] = []
    for uids in unrelated_ids:
        logits, _, _ = model_forward(model, uids, past_kv=None, pos_offset=0, use_cache=False)
        outs.append(logits[:, -1, :].detach().clone())
    return outs


@torch.no_grad()
def _measure_adapter_drift_kl(
    model: Qwen4HybridMiniModel,
    engine: CLSV2Engine,
    session,
    unrelated_ids: List[torch.Tensor],
    base_unrelated_logits: List[torch.Tensor],
) -> float:
    """Measure KL(p_base || p_adapted) on held-out unrelated prompts with session adapters active."""
    if not session.neocortex_adapters:
        return 0.0
    kls: List[float] = []
    with engine.neocortex.apply_adapters(
        model,
        session.neocortex_adapters,
        scale=1.0,
        resolved_modules=session.resolved_modules,
    ):
        for uids, ref_l in zip(unrelated_ids, base_unrelated_logits):
            logits, _, _ = model_forward(model, uids, past_kv=None, pos_offset=0, use_cache=False)
            kls.append(_next_token_kl(ref_l, logits[:, -1, :]))
    return sum(kls) / max(len(kls), 1)


def run_benchmark(
    length: int = 512,
    budget_bytes: int = 32 * 1024,
    device_str: str = "auto",
    seed: int = 2026,
) -> Dict[str, object]:
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    torch.manual_seed(seed)
    model_cfg = Qwen4HybridMiniConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        num_experts=4,
        num_experts_per_tok=2,
    )
    model = Qwen4HybridMiniModel(model_cfg).to(device).eval()

    doc, in_ctx_texts, unrelated_texts = _build_synthetic_corpus(length)
    prefix_ids = _encode_bytes(doc, device)
    query_ids_list = [_encode_bytes(q, device) for q in in_ctx_texts]
    unrelated_ids_list = [_encode_bytes(u, device) for u in unrelated_texts]

    base_unrelated_logits = _measure_base_unrelated_logits(model, unrelated_ids_list)

    rows: List[AblationRow] = []

    # ------------------------------------------------------------------
    # 1. Native Full KV (O(L) reference)
    # ------------------------------------------------------------------
    _sync_device(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        _, full_past_kv, _ = model_forward(
            model, prefix_ids, past_kv=None, pos_offset=0, use_cache=True
        )
    _sync_device(device)
    full_prefill_ms = (time.perf_counter() - t0) * 1000.0
    full_state_bytes = measure_physical_tensor_bytes(full_past_kv)

    ref_query_logits: List[torch.Tensor] = []
    q_times: List[float] = []
    with torch.no_grad():
        for qids in query_ids_list:
            _sync_device(device)
            qt0 = time.perf_counter()
            q_logits, _, _ = model_forward(
                model, qids, past_kv=full_past_kv, pos_offset=length, use_cache=False
            )
            _sync_device(device)
            q_times.append((time.perf_counter() - qt0) * 1000.0)
            ref_query_logits.append(q_logits[:, -1, :].detach().clone())

    rows.append(
        AblationRow(
            mode="full_kv",
            next_token_kl_vs_full_kv=0.0,
            top1_agree_vs_full_kv=1.0,
            prefill_ms=full_prefill_ms,
            query_ms=sum(q_times) / max(len(q_times), 1),
            state_bytes=full_state_bytes,
            unrelated_prompt_drift_kl=0.0,
        )
    )

    # Helper to run the 3 CLS-v2 modes with ZERO SPILL fallback
    def _run_clsv2_mode(mode_name: str, cfg: CLSV2Config) -> AblationRow:
        engine = CLSV2Engine(cfg)
        _sync_device(device)
        pt0 = time.perf_counter()
        reg = engine.prefill(model, prefix_ids, source_text=doc, repo_id=f"ablation-{mode_name}")
        session = engine.materialize_session(model, reg, device=device)
        _sync_device(device)
        prefill_ms = (time.perf_counter() - pt0) * 1000.0

        kls: List[float] = []
        agrees: List[float] = []
        mode_q_times: List[float] = []
        for qids, ref_l in zip(query_ids_list, ref_query_logits):
            _sync_device(device)
            qt0 = time.perf_counter()
            res = engine.query(model, session, qids)
            _sync_device(device)
            mode_q_times.append((time.perf_counter() - qt0) * 1000.0)
            cand_l = res.logits[:, -1, :]
            kls.append(_next_token_kl(ref_l, cand_l))
            agrees.append(_top1_match(ref_l, cand_l))

        drift_kl = _measure_adapter_drift_kl(
            model, engine, session, unrelated_ids_list, base_unrelated_logits
        )

        return AblationRow(
            mode=mode_name,
            next_token_kl_vs_full_kv=sum(kls) / max(len(kls), 1),
            top1_agree_vs_full_kv=sum(agrees) / max(len(agrees), 1),
            prefill_ms=prefill_ms,
            query_ms=sum(mode_q_times) / max(len(mode_q_times), 1),
            state_bytes=reg.exact_bytes(),
            unrelated_prompt_drift_kl=drift_kl,
        )

    # ------------------------------------------------------------------
    # 2. Hippocampus-only (ttt_steps=0, no fast weights)
    # ------------------------------------------------------------------
    rows.append(
        _run_clsv2_mode(
            "hippocampus_only",
            CLSV2Config(
                budget_bytes=budget_bytes,
                ttt_steps=0,
                use_hypernet_init=False,
                session_cache_kv=True,
                chunk_size=128,
                chunk_overlap=16,
                pin_sink_tokens=1,
                seed=seed,
            ),
        )
    )

    # ------------------------------------------------------------------
    # 3. Neocortex-only (max_hippocampus_tokens=0, fast weights only)
    # ------------------------------------------------------------------
    rows.append(
        _run_clsv2_mode(
            "neocortex_only",
            CLSV2Config(
                budget_bytes=budget_bytes,
                ttt_steps=1,
                use_hypernet_init=True,
                max_hippocampus_tokens=0,
                session_cache_kv=False,
                chunk_size=128,
                chunk_overlap=16,
                seed=seed,
            ),
        )
    )

    # ------------------------------------------------------------------
    # 4. Hybrid CLS-v2 (Neocortex + Hippocampus)
    # ------------------------------------------------------------------
    rows.append(
        _run_clsv2_mode(
            "hybrid_cls_v2",
            CLSV2Config(
                budget_bytes=budget_bytes,
                ttt_steps=1,
                use_hypernet_init=True,
                session_cache_kv=True,
                chunk_size=128,
                chunk_overlap=16,
                pin_sink_tokens=1,
                seed=seed,
            ),
        )
    )

    # ------------------------------------------------------------------
    # 5. Crystallized Attention (Zero-gradient O(1) Carriers + Ward KV)
    # ------------------------------------------------------------------
    cryst_cfg = CrystallizedConfig(
        frontier_tokens=64,
        ward_atoms=64,
        pin_sink_tokens=1,
        sharpness_threshold=0.35,
        use_log_count_bias=True,
        use_index_correction=True,
    )
    _sync_device(device)
    ct0 = time.perf_counter()
    cryst_state = crystallize_model_prefill(model, prefix_ids, config=cryst_cfg, chunk_size=128)
    _sync_device(device)
    cryst_prefill_ms = (time.perf_counter() - ct0) * 1000.0
    cryst_state_bytes = cryst_state.exact_bytes()

    cryst_kls: List[float] = []
    cryst_agrees: List[float] = []
    cryst_q_times: List[float] = []
    for qids, ref_l in zip(query_ids_list, ref_query_logits):
        _sync_device(device)
        qt0 = time.perf_counter()
        if _crystallize_model_query is not None:
            c_logits = _crystallize_model_query(model, cryst_state, qids)
            cand_l = c_logits[:, -1, :]
        else:
            cand_l = cryst_state.last_logits[:, -1, :]
        _sync_device(device)
        cryst_q_times.append((time.perf_counter() - qt0) * 1000.0)
        cryst_kls.append(_next_token_kl(ref_l, cand_l))
        cryst_agrees.append(_top1_match(ref_l, cand_l))

    # Crystallized Attention is strictly zero-gradient: base model weights are never mutated.
    rows.append(
        AblationRow(
            mode="crystallized",
            next_token_kl_vs_full_kv=sum(cryst_kls) / max(len(cryst_kls), 1),
            top1_agree_vs_full_kv=sum(cryst_agrees) / max(len(cryst_agrees), 1),
            prefill_ms=cryst_prefill_ms,
            query_ms=sum(cryst_q_times) / max(len(cryst_q_times), 1),
            state_bytes=cryst_state_bytes,
            unrelated_prompt_drift_kl=0.0,
        )
    )

    # ------------------------------------------------------------------
    # 6. Dyadic Attention (Zero-gradient 2nd-order cumulant dyadic archive)
    # ------------------------------------------------------------------
    dyadic_cfg = DyadicAttentionConfig()
    _sync_device(device)
    dt0 = time.perf_counter()
    dyadic_state = dyadic_model_prefill(model, prefix_ids, config=dyadic_cfg, chunk_size=128)
    _sync_device(device)
    dyadic_prefill_ms = (time.perf_counter() - dt0) * 1000.0
    dyadic_state_bytes = (
        dyadic_state.exact_bytes()
        if hasattr(dyadic_state, "exact_bytes")
        else measure_physical_tensor_bytes(dyadic_state)
    )

    dyadic_kls: List[float] = []
    dyadic_agrees: List[float] = []
    dyadic_q_times: List[float] = []
    for qids, ref_l in zip(query_ids_list, ref_query_logits):
        _sync_device(device)
        qt0 = time.perf_counter()
        d_logits = dyadic_model_query(model, dyadic_state, qids)
        cand_l = d_logits[:, -1, :]
        _sync_device(device)
        dyadic_q_times.append((time.perf_counter() - qt0) * 1000.0)
        dyadic_kls.append(_next_token_kl(ref_l, cand_l))
        dyadic_agrees.append(_top1_match(ref_l, cand_l))

    # Dyadic Attention is strictly zero-gradient: base model weights are never mutated.
    rows.append(
        AblationRow(
            mode="dyadic",
            next_token_kl_vs_full_kv=sum(dyadic_kls) / max(len(dyadic_kls), 1),
            top1_agree_vs_full_kv=sum(dyadic_agrees) / max(len(dyadic_agrees), 1),
            prefill_ms=dyadic_prefill_ms,
            query_ms=sum(dyadic_q_times) / max(len(dyadic_q_times), 1),
            state_bytes=dyadic_state_bytes,
            unrelated_prompt_drift_kl=0.0,
        )
    )

    return {
        "length": int(length),
        "budget_bytes": int(budget_bytes),
        "device": str(device),
        "seed": int(seed),
        "spill_fallback": False,
        "crystallized_query_helper": _crystallize_model_query is not None,
        "results": [asdict(r) for r in rows],
    }


def format_markdown_table(report: Dict[str, object]) -> str:
    lines = [
        f"### 6-Way Ablation: CLS-v2, Crystallized & Dyadic Attention (L={report['length']}, "
        f"B={report['budget_bytes']} B, device={report['device']}, SPILL=OFF)",
        "",
        "| Mode | Next-Tok KL vs Full KV | Top-1 Agree | Prefill (ms) | Query (ms) | State Bytes | Unrelated Drift KL |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["results"]:  # type: ignore[index]
        lines.append(
            f"| `{row['mode']}` "
            f"| {row['next_token_kl_vs_full_kv']:.6f} "
            f"| {row['top1_agree_vs_full_kv'] * 100.0:5.1f}% "
            f"| {row['prefill_ms']:8.2f} "
            f"| {row['query_ms']:7.2f} "
            f"| {row['state_bytes']:,} "
            f"| {row['unrelated_prompt_drift_kl']:.6f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="6-way ablation benchmark (Full KV, Hippocampus-only, Neocortex-only, "
        "Hybrid CLS-v2, Crystallized Attention, Dyadic Attention) with zero SPILL fallback."
    )
    parser.add_argument("--length", type=int, default=512, help="Prefix length in tokens (default: 512)")
    parser.add_argument(
        "--budget-bytes",
        type=int,
        default=32 * 1024,
        help="CLS-v2 O(1) register budget in bytes (default: 32768)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device: 'auto', 'cpu', or 'cuda' (default: auto)",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Random seed (default: 2026)")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to write JSON benchmark report",
    )
    args = parser.parse_args()

    report = run_benchmark(
        length=args.length,
        budget_bytes=args.budget_bytes,
        device_str=args.device,
        seed=args.seed,
    )
    print(format_markdown_table(report))

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {out_path}")


if __name__ == "__main__":
    main()
