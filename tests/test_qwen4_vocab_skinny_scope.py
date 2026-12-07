# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only positive and negative controls for the experimental dispatch."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import torch


def test_scope():
    import vllm.model_executor.layers.logits_processor as lp
    from vllm.models.qwen4_exp.amd import vocab_skinny as m

    with patch.object(lp, "get_current_vllm_config", return_value=SimpleNamespace(model_config=None)):
        processor = m.Qwen4SkinnyVocabLogitsProcessor(248320)
    device = SimpleNamespace(index=1)
    for method in (m.UnquantizedEmbeddingMethod, m.UnquantizedLinearMethod):
        x = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, ndim=2,
                            shape=(3, 2048), device=device, is_contiguous=lambda: True)
        w = SimpleNamespace(shape=(62080, 2048), device=device,
                            dtype=torch.bfloat16, is_contiguous=lambda: True)
        h = SimpleNamespace(tp_size=4, quant_method=object.__new__(method), weight=w)
        with (
            patch.object(m, "on_gfx1100", return_value=True),
            patch.object(m, "num_compute_units", return_value=48),
            patch.object(m.ops, "wvSplitK", return_value="native") as native,
            patch.object(m.LogitsProcessor, "_apply_head", return_value="stock"),
        ):
            for rows in (2, 3):
                with patch.object(x, "shape", (rows, 2048)):
                    assert processor._apply_head(h, x, None) == "native"
            controls = [
                (x, "shape", (1, 2048)), (x, "shape", (4, 2048)),
                (x, "dtype", torch.float16), (h, "tp_size", 1),
                (x, "is_cuda", False), (w, "shape", (62081, 2048)),
                (h, "quant_method", object()), (x, "is_contiguous", lambda: False),
                (m, "on_gfx1100", lambda: False),
                (m.envs, "VLLM_BATCH_INVARIANT", True),
                (m.envs, "VLLM_ROCM_USE_SKINNY_GEMM", False),
                (processor, "head_dtype", torch.float32),
            ]
            for obj, key, value in controls:
                with patch.object(obj, key, value):
                    assert processor._apply_head(h, x, None) == "stock", key
            assert processor._apply_head(h, x, object()) == "stock"
            assert native.call_count == 2
            native.assert_called_with(w, x, 48)


def test_default_and_opt_out():
    import vllm.model_executor.layers.logits_processor as lp
    from vllm.models.qwen4_exp.amd.model import _make_vocab_logits_processor
    from vllm.models.qwen4_exp.amd.vocab_skinny import Qwen4SkinnyVocabLogitsProcessor

    with (
        patch.dict(os.environ),
        patch.object(
            lp, "get_current_vllm_config", return_value=SimpleNamespace(model_config=None)
        ),
    ):
        os.environ.pop("QWEN4_VOCAB_SKINNY", None)
        assert type(_make_vocab_logits_processor(248320)) is Qwen4SkinnyVocabLogitsProcessor
        for flag, expected in (
            ("0", lp.LogitsProcessor),
            ("1", Qwen4SkinnyVocabLogitsProcessor),
            ("invalid", lp.LogitsProcessor),
        ):
            os.environ["QWEN4_VOCAB_SKINNY"] = flag
            assert type(_make_vocab_logits_processor(248320)) is expected


if __name__ == "__main__":
    def no_gpu(*_args, **_kwargs):
        raise AssertionError("GPU initialization from CPU scope test")

    torch.cuda._lazy_init = no_gpu
    test_default_and_opt_out()
    test_scope()
    print("PASS: default-on and opt-out; native rows 2/3 and thirteen fallbacks per method")
