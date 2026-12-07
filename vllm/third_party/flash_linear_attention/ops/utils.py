# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# ruff: noqa: E501
import contextlib
import functools
import logging
import os
from collections.abc import Callable
from contextvars import ContextVar
from enum import Enum
from typing import Any, Literal

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.utils.platform_utils import cuda_get_device_properties

logger = logging.getLogger(__name__)

COMPILER_MODE = os.getenv("FLA_COMPILER_MODE") == "1"
FLA_CI_ENV = os.getenv("FLA_CI_ENV") == "1"

SUPPRESS_LEVEL = int(os.getenv("GDN_RECOMPUTE_SUPPRESS_LEVEL", "0"))

# Qualified gfx1100 long-prefill scope; set to 0 to use the stock configs.
_QWEN4_FIXED = os.getenv("QWEN4_GDN_FIXED_FLA", "1") == "1"
_FLA_MINIMAL = os.getenv("FLA_AUTOTUNE_MINIMAL", "0") == "1"
_qwen4_fixed_scope = ContextVar("qwen4_fixed_fla", default=False)
# Existing, benchmarked configurations: (compile-time kwargs, warps, stages).
_QWEN4_FIXED_CONFIGS = {
    "chunk_gated_delta_rule_fwd_kernel_h_blockdim64": ({"BV": 32}, 4, 2),
    "chunk_fwd_kernel_o": ({"BK": 32, "BV": 32}, 2, 2),
    "chunk_scaled_dot_kkt_fwd_kernel": ({"BK": 32}, 2, 2),
    "chunk_local_cumsum_scalar_kernel": ({}, 4, 3),
    "merge_16x16_to_64x64_inverse_kernel": ({}, 2, 2),
    "recompute_w_u_fwd_kernel": ({}, 8, 4),
}


def _qwen4_fixed_shape(q, k, v, g, beta, initial_state, cu_seqlens) -> bool:
    if not (
        _QWEN4_FIXED and _FLA_MINIMAL and q.is_cuda
        and q.shape == k.shape == (1, 3264, 4, 128)
        and v.shape == (1, 3264, 8, 128)
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and g.shape == beta.shape == (1, 3264, 8)
        and g.dtype == beta.dtype == torch.float32
        and initial_state is not None
        and initial_state.shape == (1, 8, 128, 128)
        and initial_state.dtype == torch.float32
        and cu_seqlens is not None and cu_seqlens.shape == (2,)
        and current_platform.is_rocm()
    ):
        return False
    from vllm.platforms.rocm import on_gfx1100

    return on_gfx1100()


@functools.cache
def _log_qwen4_fixed_fla():
    logger.info("Qwen4 gfx1100 GDN prefill using six fixed FLA configurations")


@contextlib.contextmanager
def qwen4_fixed_fla_scope(q, k, v, g, beta, initial_state, cu_seqlens):
    active = _qwen4_fixed_shape(q, k, v, g, beta, initial_state, cu_seqlens)
    if active:
        _log_qwen4_fixed_fla()
    token = _qwen4_fixed_scope.set(active)
    try:
        yield
    finally:
        _qwen4_fixed_scope.reset(token)

# --- ROCm startup workaround -------------------------------------------------
# FLA @triton.autotune kernels enumerate BK x BV x num_warps x num_stages
# configs (often 12-24 each). On ROCm every config is compiled via make_amdgcn,
# which is very slow, so first-time startup of a model with many linear-attention
# layers (e.g. qwen3_5_moe: 30 GDN layers) effectively never finishes. When
# FLA_AUTOTUNE_MINIMAL=1 we keep only the first config per kernel: one compile
# instead of N, startup drops from never to ~1-2 min. Runtime perf is slightly
# below the tuned optimum but correct. All FLA ops do from vllm.triton_utils
# import triton (this same object) before importing this module, so patching
# triton.autotune here applies to every FLA kernel decorated afterwards.
if _FLA_MINIMAL:
    _fla_orig_autotune = triton.autotune

    def _fla_minimal_autotune(*args, **kwargs):
        cfgs = kwargs.get("configs")
        if cfgs is not None and len(cfgs) > 1:
            kwargs["configs"] = list(cfgs)[:1]
        stock = _fla_orig_autotune(*args, **kwargs)
        if not _QWEN4_FIXED or not cfgs or not current_platform.is_rocm():
            return stock
        from vllm.platforms.rocm import on_gfx1100

        if not on_gfx1100():
            return stock

        def decorate(fn):
            py = getattr(fn, "fn", fn)
            if not getattr(py, "__module__", "").startswith("vllm.third_party.flash_linear_attention."):
                return stock(fn)
            name = getattr(py, "__name__", "")
            if name not in _QWEN4_FIXED_CONFIGS:
                return stock(fn)
            compile_kwargs, warps, stages = _QWEN4_FIXED_CONFIGS[name]
            matching = [cfg for cfg in cfgs if cfg.kwargs == compile_kwargs
                        and cfg.num_warps == warps and cfg.num_stages == stages
                        and cfg.num_ctas == 1 and cfg.maxnreg is None
                        and cfg.ir_override is None]
            if len(matching) != 1:
                raise RuntimeError(f"Missing or ambiguous fixed FLA config for {name}")
            baseline = stock(fn)
            fixed = _fla_orig_autotune(*args, **(kwargs | {"configs": matching}))(fn)

            class ScopedKernel:
                arg_names = baseline.arg_names

                def run(self, *args, **kwargs):
                    kernel = fixed if _qwen4_fixed_scope.get() else baseline
                    return kernel.run(*args, **kwargs)

                def __getitem__(self, grid):
                    return (fixed if _qwen4_fixed_scope.get() else baseline)[grid]

            return ScopedKernel()

        return decorate

    triton.autotune = _fla_minimal_autotune
    logger.warning(
        "FLA_AUTOTUNE_MINIMAL=1: capping FLA triton autotune to 1 config/kernel "
        "(faster ROCm startup, slightly suboptimal kernel perf)"
    )
# ----------------------------------------------------------------------------

# Default chunk size used across FLA triton kernels (kda, chunk, chunk_o, etc.)
FLA_CHUNK_SIZE = 64


def tensor_cache(fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    """
    A decorator that caches the most recent results of a function with tensor inputs.

    This decorator will store the output of the decorated function for the most recent set of input tensors.
    The cache is limited to a fixed size (default is 4). When the cache is full, the oldest entry will be removed.

    Args:
        fn (Callable[..., torch.Tensor]):
            The function to be decorated. It should take tensor inputs and return tensor outputs.

    Returns:
        Callable[..., torch.Tensor]:
            A wrapped version of the input function with single-entry caching.
    """

    cache_entries: tuple[tuple | None, dict | None, Any] = []
    cache_size = 8

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        nonlocal cache_entries, cache_size
        for i, entry in enumerate(cache_entries):
            last_args, last_kwargs, last_result = entry
            if (
                len(args) == len(last_args)
                and len(kwargs) == len(last_kwargs)
                and all(a is b for a, b in zip(args, last_args))
                and all(
                    k in last_kwargs and v is last_kwargs[k] for k, v in kwargs.items()
                )
            ):
                cache_entries = (
                    cache_entries[:i]
                    + cache_entries[i + 1 :]
                    + [(args, kwargs, last_result)]
                )
                return last_result

        result = fn(*args, **kwargs)

        if len(cache_entries) >= cache_size:
            cache_entries = cache_entries[1:]
        cache_entries.append((args, kwargs, result))
        return result

    return wrapper


def input_guard(fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    """
    A decorator to make sure all input tensors are contiguous and set the device based on input tensors.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        contiguous_args = (
            i if not isinstance(i, torch.Tensor) else i.contiguous() for i in args
        )
        contiguous_kwargs = {
            k: (v if not isinstance(v, torch.Tensor) else v.contiguous())
            for k, v in kwargs.items()
        }

        tensor = None
        for arg in args:
            if isinstance(arg, torch.Tensor):
                tensor = arg
                break
        if tensor is None:
            for value in kwargs.values():
                if isinstance(value, torch.Tensor):
                    tensor = value
                    break

        if tensor is not None:
            ctx = torch.accelerator.device_index(tensor.device.index)
        else:
            ctx = contextlib.nullcontext()

        with ctx:
            return fn(*contiguous_args, **contiguous_kwargs)

    return wrapper


@functools.cache
def get_available_device() -> str:
    try:
        return triton.runtime.driver.active.get_current_target().backend
    except (RuntimeError, AttributeError):
        return "cpu"


@functools.cache
def _check_platform() -> Literal["nvidia", "amd", "intel", "musa"]:
    # Use vLLM's NVML-based platform: querying Triton here initializes CUDA at
    # import time, which forces the engine process to be spawned instead of forked.
    if current_platform.is_cuda():
        return "nvidia"
    if current_platform.is_rocm():
        return "amd"
    device = get_available_device()
    mapping = {
        "cuda": "nvidia",
        "hip": "amd",
        "xpu": "intel",
    }
    # return the mapped value, or the original if not found
    return mapping.get(device, device)


# For AMD GPUs, the triton backend is 'hip', while for Nvidia GPUs, the triton backend is 'cuda'.
# However, the torch backend is 'cuda' for both Nvidia and AMD GPUs.
# Therefore, we need to check the triton backend to determine the actual GPU vendor.
device = "cuda" if current_platform.is_cuda_alike() else get_available_device()
device_torch_lib = getattr(torch, device, None)
device_platform = _check_platform()

is_amd = device_platform == "amd"
is_intel = device_platform == "intel"
is_nvidia = device_platform == "nvidia"
is_intel_alchemist = is_intel and "Intel(R) Arc(TM) A" in torch.xpu.get_device_name(0)
is_nvidia_hopper = is_nvidia and (
    "NVIDIA H" in current_platform.get_device_name(0)
    or current_platform.get_device_capability(0).major >= 9
)
use_cuda_graph = is_nvidia and os.environ.get("FLA_USE_CUDA_GRAPH", "0") == "1"
is_gather_supported = hasattr(triton.language, "gather")
is_tma_supported = (
    is_nvidia_hopper
    and os.getenv("FLA_USE_TMA", "0") == "1"
    and (
        hasattr(triton.language, "_experimental_make_tensor_descriptor")
        or hasattr(triton.language, "make_tensor_descriptor")
    )
)


def get_all_max_shared_mem():
    try:
        return [
            triton.runtime.driver.active.utils.get_device_properties(i)[
                "max_shared_mem"
            ]
            for i in range(device_torch_lib.device_count())
        ]
    except BaseException:
        return [-1]


class Backend(Enum):
    ADA = 101376  # RTX 4090
    AMPERE = 166912  # A100
    HOPPER = 232448  # H100
    DEFAULT = 102400  # Default

    @classmethod
    def get_shared_memory(cls, arch: str) -> int:
        try:
            return cls[arch.upper()].value
        except KeyError:
            return cls.DEFAULT.value


@functools.cache
def check_shared_mem(arch: str = "none", tensor_idx: int = 0) -> bool:
    try:
        if is_amd:
            # Triton's device query initializes HIP outside torch, so vLLM would
            # fork workers from an initialized parent and they could not use HIP.
            (max_shared_memory,) = cuda_get_device_properties(
                tensor_idx, ("shared_memory_per_block",)
            )
        else:
            max_shared_memory = get_all_max_shared_mem()[tensor_idx]
        return max_shared_memory >= Backend.get_shared_memory(arch)
    except Exception:
        return False
