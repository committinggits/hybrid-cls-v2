#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Real Pretrained HuggingFace CausalLM Validation Benchmark (CPU or GPU).

Validates `crystallized`, `dyadic`, and $O(\\log L)$-capped `dyadic` against native
HuggingFace `full_kv` on any pretrained CausalLM (e.g., `HuggingFaceTB/SmolLM2-135M`,
`Qwen/Qwen2.5-0.5B`, `Qwen/Qwen2.5-7B`, or hybrid 27B/35B checkpoints).

Measures:
  1. Exact hot-window parity check (`dyadic` vs native HF `model(input_ids)`).
  2. Next-token KL divergence vs Full KV on held-out continuation tokens.
  3. Top-1 agreement vs Full KV and real continuation Perplexity (PPL).
  4. Prefill latency, query latency, exact state bytes, and compression ratio.
"""

from __future__ import annotations

import argparse
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from hybrid_cls_v2 import (
    CrystallizedConfig,
    DyadicAttentionConfig,
    crystallize_model_prefill,
    crystallize_model_query,
    dyadic_model_prefill,
    dyadic_model_query,
)


def _build_corpus_tokens(tokenizer: Any, target_len: int, query_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build a deterministic real-English technical document + continuation of exact token length."""
    paragraphs = [
        "Distributed systems rely on deterministic consensus protocols to maintain linearizable state across replicas. "
        "When network partitions occur, quorum intersection guarantees that at most one leader can commit new entries "
        "in a given term, preventing split-brain divergence while preserving durability on stable storage.\n\n",
        "In transformer language models, rotary position embeddings encode relative token distances by applying "
        "orthogonal 2D rotations to paired key and query channels. Low-frequency subspaces vary slowly over block "
        "boundaries, making them well suited for coarse block-level routing and second-order cumulant summaries.\n\n",
        "Memory hierarchy design balances fast local registers against dense archival tiers. Pinned initial sink "
        "tokens stabilize attention denominators, while a sliding hot window preserves exact short-range syntax "
        "and a dyadic carry-chain summarizes arbitrarily long history in logarithmic space.\n\n",
        "Quantizing cold key-value blocks to three bits per element reduces archive footprint by more than eight "
        "times relative to float32 while retaining high recall when queries retrieve the top matching blocks.\n\n",
        "Security engineering for stateful inference requires authenticating serialized state envelopes with "
        "keyed message authentication codes bound to the repository identifier, failing closed on any tampered byte.\n\n",
    ]
    needle = (
        "CRITICAL RECORD: The primary calibration authorization code for Sector Seven is ALPHA-9472-OMEGA, "
        "and the secondary fallback beacon frequency is 418.75 MHz.\n\n"
    )
    continuation_text = (
        "In summary, combining pinned sinks, a sliding hot window, low-frequency block routing, and exact "
        "second-order cumulant corrections allows long-context inference to preserve next-token distributions "
        "without storing an unbounded float key-value cache. Specifically, the calibration code for Sector Seven is "
    )

    chunks: List[str] = [paragraphs[0], needle]
    idx = 1
    while len(tokenizer.encode("".join(chunks), add_special_tokens=False)) < target_len + 64:
        chunks.append(paragraphs[idx % len(paragraphs)])
        idx += 1

    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    prefill_list = (bos + tokenizer.encode("".join(chunks), add_special_tokens=False))[:target_len]
    query_list = tokenizer.encode(continuation_text, add_special_tokens=False)
    while len(query_list) < query_len:
        query_list = query_list + tokenizer.encode(paragraphs[0], add_special_tokens=False)
    query_list = query_list[:query_len]

    return (
        torch.tensor([prefill_list], dtype=torch.long),
        torch.tensor([query_list], dtype=torch.long),
    )


def _kl_and_metrics(
    cand_logits: torch.Tensor,  # [1, Q, V]
    ref_logits: torch.Tensor,   # [1, Q, V]
    target_ids: torch.Tensor,   # [1, Q]
) -> Tuple[float, float, float]:
    """Return (mean_kl_vs_ref, top1_agreement, continuation_ppl)."""
    c = cand_logits[0].float()
    r = ref_logits[0].float()
    p_ref = F.softmax(r, dim=-1)
    log_p_ref = F.log_softmax(r, dim=-1)
    log_p_cand = F.log_softmax(c, dim=-1)
    kl = (p_ref * (log_p_ref - log_p_cand)).sum(dim=-1).mean().item()

    top1 = (c.argmax(dim=-1) == r.argmax(dim=-1)).float().mean().item()

    if c.shape[0] > 1:
        nll = F.cross_entropy(c[:-1], target_ids[0, 1:].to(c.device)).item()
        ppl = math.exp(min(nll, 20.0))
    else:
        ppl = float("nan")
    return kl, top1, ppl


def _hf_kv_bytes(past_key_values: Any) -> int:
    """Compute exact byte footprint of a HuggingFace DynamicCache / tuple KV cache."""
    seen: set[int] = set()
    total = 0

    def _add(t: torch.Tensor) -> None:
        nonlocal total
        ptr = int(t.untyped_storage().data_ptr())
        if ptr not in seen:
            seen.add(ptr)
            total += int(t.numel() * t.element_size())

    if hasattr(past_key_values, "layers"):
        for layer in past_key_values.layers:
            if getattr(layer, "keys", None) is not None:
                _add(layer.keys)
            if getattr(layer, "values", None) is not None:
                _add(layer.values)
    elif hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        for k, v in zip(past_key_values.key_cache, past_key_values.value_cache):
            _add(k)
            _add(v)
    elif isinstance(past_key_values, (tuple, list)):
        for item in past_key_values:
            if isinstance(item, (tuple, list)):
                for t in item:
                    if isinstance(t, torch.Tensor):
                        _add(t)
    return total


@torch.no_grad()
def run_benchmark(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(args.device)
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map[args.dtype]

    print(f"Loading pretrained checkpoint `{args.model}` on {device} ({args.dtype})...")
    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    print(f"Loaded in {time.perf_counter() - t_load:.2f}s.")

    # 1. Exact hot-window sanity check (first 24 + 8 = 32 tokens strictly inside hot window)
    prefill_ids, query_ids = _build_corpus_tokens(tokenizer, args.length, args.query_len)
    prefill_ids = prefill_ids.to(device)
    query_ids = query_ids.to(device)

    short_pre = prefill_ids[:, :24]
    short_q = prefill_ids[:, 24:32]
    ref_short_full = model(input_ids=torch.cat([short_pre, short_q], dim=1), use_cache=False).logits[:, 24:, :]
    d_short_cfg = DyadicAttentionConfig(
        sink_tokens=4,
        block_size=16,
        hot_blocks=4,  # hot_cap = 68 > 32
        top_k_blocks=2,
        enable_cumulant_delta=True,
        use_quantized_cold=True,
    )
    d_short_state = dyadic_model_prefill(model, short_pre, config=d_short_cfg, chunk_size=32)
    d_short_logits = dyadic_model_query(model, d_short_state, short_q)
    max_hot_err = (d_short_logits.float() - ref_short_full.float()).abs().max().item()
    hot_kl, hot_top1, _ = _kl_and_metrics(d_short_logits, ref_short_full, short_q)
    print(
        f"Hot-Window Exact Parity Check (L=24+8): max_abs_err={max_hot_err:.3e}, "
        f"KL={hot_kl:.3e}, Top-1={hot_top1 * 100:.1f}%\n"
    )

    # 2. Full KV baseline
    t0 = time.perf_counter()
    out_pre = model(input_ids=prefill_ids, use_cache=True)
    full_pre_ms = (time.perf_counter() - t0) * 1000.0
    full_kv_bytes = _hf_kv_bytes(out_pre.past_key_values)

    t0 = time.perf_counter()
    out_q = model(input_ids=query_ids, past_key_values=out_pre.past_key_values, use_cache=False)
    full_q_ms = (time.perf_counter() - t0) * 1000.0
    ref_q_logits = out_q.logits.detach()
    _, _, full_ppl = _kl_and_metrics(ref_q_logits, ref_q_logits, query_ids)

    rows: List[Dict[str, Any]] = [
        {
            "mode": "full_kv",
            "kl": 0.0,
            "top1": 1.0,
            "ppl": full_ppl,
            "pre_ms": full_pre_ms,
            "q_ms": full_q_ms,
            "bytes": full_kv_bytes,
        }
    ]

    # 3. Crystallized Attention
    c_cfg = CrystallizedConfig(
        pin_sink_tokens=args.sink_tokens,
        frontier_tokens=args.hot_blocks * args.block_size,
        ward_atoms=max(16, args.top_k_blocks * args.block_size),
        use_pre_rope_ward=True,
        use_cumulant_delta=True,
    )
    t0 = time.perf_counter()
    c_state = crystallize_model_prefill(model, prefill_ids, config=c_cfg, chunk_size=args.chunk_size)
    c_pre_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    c_logits = crystallize_model_query(model, c_state, query_ids)
    c_q_ms = (time.perf_counter() - t0) * 1000.0
    c_kl, c_top1, c_ppl = _kl_and_metrics(c_logits, ref_q_logits, query_ids)
    rows.append(
        {
            "mode": "crystallized",
            "kl": c_kl,
            "top1": c_top1,
            "ppl": c_ppl,
            "pre_ms": c_pre_ms,
            "q_ms": c_q_ms,
            "bytes": c_state.exact_bytes(),
        }
    )

    # 4. Dyadic variants (uncapped 3-bit, max_cold_blocks=8, pure dyadic max_cold_blocks=0)
    dyadic_specs: List[Tuple[str, Optional[int]]] = [
        ("dyadic", None),
        ("dyadic_cap8", 8),
        ("dyadic_pure", 0),
    ]
    for label, cap in dyadic_specs:
        d_cfg = DyadicAttentionConfig(
            sink_tokens=args.sink_tokens,
            block_size=args.block_size,
            hot_blocks=args.hot_blocks,
            top_k_blocks=args.top_k_blocks if cap != 0 else 0,
            enable_cumulant_delta=True,
            use_quantized_cold=True,
            max_cold_blocks=cap,
        )
        t0 = time.perf_counter()
        d_state = dyadic_model_prefill(model, prefill_ids, config=d_cfg, chunk_size=args.chunk_size)
        d_pre_ms = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        d_logits = dyadic_model_query(model, d_state, query_ids)
        d_q_ms = (time.perf_counter() - t0) * 1000.0
        d_kl, d_top1, d_ppl = _kl_and_metrics(d_logits, ref_q_logits, query_ids)
        rows.append(
            {
                "mode": label,
                "kl": d_kl,
                "top1": d_top1,
                "ppl": d_ppl,
                "pre_ms": d_pre_ms,
                "q_ms": d_q_ms,
                "bytes": d_state.exact_bytes(),
            }
        )

    print(
        f"### Real Pretrained HF Validation (`{args.model}`, L={args.length}, Q={args.query_len}, "
        f"device={args.device}, dtype={args.dtype})\n"
    )
    print(
        "| Mode | Next-Tok KL vs Full KV | Top-1 Agree | Cont. PPL | Prefill (ms) | Query (ms) | State Bytes | Compression |"
    )
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        ratio = (full_kv_bytes / r["bytes"]) if r["bytes"] > 0 else float("inf")
        print(
            f"| `{r['mode']}` | {r['kl']:.6f} | {r['top1'] * 100:5.1f}% | {r['ppl']:7.2f} | "
            f"{r['pre_ms']:8.1f} | {r['q_ms']:7.1f} | {r['bytes']:>11,d} | {ratio:6.2f}x |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Pretrained HuggingFace CausalLM Validation Benchmark")
    parser.add_argument("--model", type=str, default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--query-len", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--sink-tokens", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--hot-blocks", type=int, default=4)
    parser.add_argument("--top-k-blocks", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16" if torch.cuda.is_available() else "float32",
        choices=["float32", "float16", "bfloat16"],
    )
    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
