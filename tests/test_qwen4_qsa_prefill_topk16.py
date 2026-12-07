# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only scope and ordered-index sanity checks for top-k batching."""

from unittest.mock import patch

import torch


def test_prefill_slice_budget():
    from vllm.models.qwen4_exp.amd.ops import qsa

    fp8 = torch.float8_e4m3fn
    bf16 = torch.bfloat16
    stock = 8 << 20
    assert qsa._TORCH_TOPK_SLICE_BYTES == stock
    with (
        patch.object(qsa, "_QWEN4_QSA_PREFILL_TOPK16", True),
        patch.object(qsa, "on_gfx1100", return_value=True),
        patch.object(qsa.current_platform, "fp8_dtype", return_value=fp8),
    ):
        assert qsa._qwen4_topk_slice_budget(True, fp8, fp8) == 16 << 20
        assert qsa._qwen4_topk_slice_budget(False, fp8, fp8) == stock
        assert qsa._qwen4_topk_slice_budget(True, fp8, bf16) == stock
        assert qsa._qwen4_topk_slice_budget(True, bf16, fp8) == stock
        with patch.object(qsa, "on_gfx1100", return_value=False):
            assert qsa._qwen4_topk_slice_budget(True, fp8, fp8) == stock
        with patch.object(qsa, "_QWEN4_QSA_PREFILL_TOPK16", False):
            assert qsa._qwen4_topk_slice_budget(True, fp8, fp8) == stock


def test_slice_boundaries_preserve_order():
    from vllm.models.qwen4_exp.amd.ops import qsa

    rows, cols, k = 15, 64, 8
    counts = torch.arange(rows, dtype=torch.int32) * 4
    grid = torch.arange(cols)
    logits = (grid % 13).float().expand(rows, -1).clone()
    logits.masked_fill_(grid[None, :] >= counts[:, None], -float("inf"))
    a, b = [torch.empty((rows, k), dtype=torch.int32) for _ in range(2)]
    qsa._torch_top_k_per_row_decode(logits, counts, a, k, already_masked=True, slice_budget=128)
    qsa._torch_top_k_per_row_decode(logits, counts, b, k, already_masked=True, slice_budget=256)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert torch.all(a[0] == -1).item()
    assert torch.all(a[1, 4:] == -1).item()


if __name__ == "__main__":
    def no_gpu(*_args, **_kwargs):
        raise AssertionError("GPU initialization from CPU scope test")

    torch.cuda._lazy_init = no_gpu
    test_prefill_slice_budget()
    test_slice_boundaries_preserve_order()
    print("PASS: FP8 gfx1100 prefill-only scope and ordered indices across slice boundaries")
