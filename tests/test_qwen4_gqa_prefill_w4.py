# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU scope controls for the gfx1100 FP8 sparse GQA trial."""
from unittest.mock import patch


def test_large_prefill_scope():
    from vllm.models.qwen4_exp.amd.ops import qsa

    args = dict(policy=(32, 1, 2, 1), query_rows=3264, prefill_query_len=3264,
                num_heads=4, num_kv_heads=1, head_dim=256, selection_width=2051,
                is_bf16=True, use_fp8=True)
    with patch.object(qsa, "_QWEN4_GQA_PREFILL_W4", True), patch.object(qsa, "on_gfx1100", return_value=True):
        assert qsa._qwen4_gqa_prefill_warps(**args) == 4
        for change in (
            dict(prefill_query_len=3), dict(prefill_query_len=0),
            dict(query_rows=4097), dict(query_rows=1023, prefill_query_len=1023),
            dict(num_heads=8), dict(num_kv_heads=2), dict(head_dim=128),
            dict(selection_width=2048), dict(is_bf16=False), dict(use_fp8=False),
            dict(policy=(32, 8, 2, 1)), dict(policy=(32, 1, 2, 2)),
        ):
            assert qsa._qwen4_gqa_prefill_warps(**(args | change)) == 2, change
        with patch.object(qsa, "on_gfx1100", return_value=False):
            assert qsa._qwen4_gqa_prefill_warps(**args) == 2
        with patch.object(qsa, "_QWEN4_GQA_PREFILL_W4", False):
            assert qsa._qwen4_gqa_prefill_warps(**args) == 2


if __name__ == '__main__':
    import torch

    def no_gpu(*_args, **_kwargs):
        raise AssertionError('unexpected GPU initialization')

    torch.cuda._lazy_init = no_gpu
    test_large_prefill_scope()
    print('PASS: exact four-warp scope and fourteen stock fallback controls')
