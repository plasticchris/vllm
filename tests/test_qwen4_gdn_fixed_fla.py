# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU scope controls for the fixed gfx1100 FLA dispatch trial."""
from types import SimpleNamespace
from unittest.mock import patch

import torch


def test_scope():
    import vllm.platforms.rocm as rocm
    from vllm.third_party.flash_linear_attention.ops import utils

    def tensor(shape, dtype):
        return SimpleNamespace(shape=shape, dtype=dtype, is_cuda=True)

    q = tensor((1, 3264, 4, 128), torch.bfloat16)
    v = tensor((1, 3264, 8, 128), torch.bfloat16)
    g = tensor((1, 3264, 8), torch.float32)
    state = tensor((1, 8, 128, 128), torch.float32)
    cu = tensor((2,), torch.int32)
    args = (q, q, v, g, g, state, cu)
    with (
        patch.object(utils, '_QWEN4_FIXED', True),
        patch.object(utils, '_FLA_MINIMAL', True),
        patch.object(utils, 'current_platform', SimpleNamespace(is_rocm=lambda: True)),
        patch.object(rocm, 'on_gfx1100', return_value=True),
    ):
        assert not utils._qwen4_fixed_scope.get()
        with utils.qwen4_fixed_fla_scope(*args):
            assert utils._qwen4_fixed_scope.get()
            for obj, key, value in (
                (q, 'shape', (1, 512, 4, 128)),
                (q, 'is_cuda', False),
                (v, 'shape', (1, 3264, 4, 128)),
                (g, 'dtype', torch.bfloat16),
                (state, 'dtype', torch.bfloat16),
                (cu, 'shape', (3,)),
            ):
                with patch.object(obj, key, value), utils.qwen4_fixed_fla_scope(*args):
                    assert not utils._qwen4_fixed_scope.get(), key
            assert utils._qwen4_fixed_scope.get()
        assert not utils._qwen4_fixed_scope.get()
        with patch.object(rocm, 'on_gfx1100', return_value=False):
            assert not utils._qwen4_fixed_shape(*args)


if __name__ == '__main__':
    def no_gpu(*_args, **_kwargs):
        raise AssertionError('unexpected GPU initialization')

    torch.cuda._lazy_init = no_gpu
    # This imports and validates the exact configs against the FLA decorators.
    from vllm.third_party.flash_linear_attention.ops import chunk

    assert callable(chunk.chunk_gated_delta_rule)
    test_scope()
    print('PASS: fixed FLA import and scoped/nested fallback controls')
