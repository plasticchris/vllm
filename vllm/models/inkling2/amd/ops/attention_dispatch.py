"""Bounded split-KV dispatch shared by the target and DSpark draft."""

import os

import torch
from .attention_sm90 import rel_attention, MODE_GATED, MODE_PARTIAL
from .attention_merge import merge_partials
from .tuning import OPTIMIZED, attention_launch_config

_STABLE_WIDE_VERIFY = os.environ.get("INKLING_WIDE_GRAPH_STABLE_ATTN", "0") == "1"
_STABLE_WIDE_MAX_REQS = int(os.environ.get("INKLING_WIDE_GRAPH_MAX_REQS", "4"))
_C2_SPLIT_POLICY = os.environ.get("INKLING_C2_ATTN_SPLITS", "4")
_C2_ADAPT_MIN = 65536 if _C2_SPLIT_POLICY == "adaptive" else 0
_C2_SPLIT_CAP_TOKENS = 1024 * (64 if _C2_ADAPT_MIN else int(_C2_SPLIT_POLICY))


def run_attention(
    q,
    key_cache,
    value_cache,
    out,
    rel=None,
    gate=None,
    sinks=None,
    *,
    block_table,
    cache_seqlens,
    cu_seqlens_q,
    max_query_len,
    max_seq_len,
    softmax_scale,
    window,
    num_actual_tokens=None,
):
    t, h, d = q.shape
    adaptive_min = 0
    # The full graph captures this host launch policy on dummy lengths.
    # For uniform DSpark Q8 decode at C2–C4, use the same split/tiles in
    # eager and captured execution. The GPU still reads the real lengths.
    if (
        _STABLE_WIDE_VERIFY and max_query_len == 8
        and 2 <= cache_seqlens.shape[0] <= _STABLE_WIDE_MAX_REQS
        and t == 8 * cache_seqlens.shape[0] and num_actual_tokens == t
    ):
        if t == 16 and not window:
            max_seq_len = _C2_SPLIT_CAP_TOKENS
            adaptive_min = _C2_ADAPT_MIN
        else:
            max_seq_len = 4096
    splits, config = (
        attention_launch_config(
            t,
            cache_seqlens.shape[0],
            max_query_len,
            max_seq_len,
            h,
            key_cache.shape[2],
            d,
            window,
        )
        if OPTIMIZED
        else (1, None)
    )
    kwargs = dict(
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_query_len=max_query_len,
        softmax_scale=softmax_scale,
        window=window,
        num_splits=splits,
        launch_config=config,
    )
    if splits == 1:
        rel_attention(
            q,
            key_cache,
            value_cache,
            out,
            None,
            rel,
            gate,
            sinks,
            mode=MODE_GATED,
            **kwargs,
        )
        return
    partials = torch.empty(splits, t, h, d, device=q.device, dtype=torch.float32)
    lses = torch.empty(splits, t, h, device=q.device, dtype=torch.float32)
    rel_attention(
        q, key_cache, value_cache, partials, lses, rel, mode=MODE_PARTIAL,
        adaptive_min_seq_len=adaptive_min, **kwargs,
    )
    merge_partials(
        partials, lses, out, gate, sinks, num_actual_tokens,
        adaptive_seq_lens=cache_seqlens if adaptive_min else None,
        adaptive_min_seq_len=adaptive_min,
    )
