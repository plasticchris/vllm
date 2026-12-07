# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1100 skinny GEMM for the Qwen4 target vocabulary head (opt out with
QWEN4_VOCAB_SKINNY=0).
"""

import torch

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.platforms.rocm import on_gfx1100
from vllm.utils.platform_utils import num_compute_units


class Qwen4SkinnyVocabLogitsProcessor(LogitsProcessor):
    def _apply_head(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        x = hidden_states
        if (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and x.ndim == 2
            and x.shape[0] in (2, 3)
            and x.shape[1] == 2048
            and x.is_contiguous()
            and embedding_bias is None
            and self.head_dtype in (None, torch.bfloat16)
            and lm_head.tp_size == 4
            and type(lm_head.quant_method)
            in (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
            and envs.VLLM_ROCM_USE_SKINNY_GEMM
            and not envs.VLLM_BATCH_INVARIANT
            and on_gfx1100()
        ):
            weight = lm_head.weight
            if (
                weight.shape == (62080, 2048)
                and weight.device == x.device
                and weight.dtype == x.dtype
                and weight.is_contiguous()
            ):
                return ops.wvSplitK(weight, x, num_compute_units(x.device.index or 0))
        return super()._apply_head(lm_head, x, embedding_bias)
