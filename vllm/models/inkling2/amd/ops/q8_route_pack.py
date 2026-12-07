# SPDX-License-Identifier: Apache-2.0
"""One-launch local routing and expert alignment for Inkling Q8 / EP4."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _route_pack(
    Ids, Local, Sorted, Experts, Padded, Rank: tl.constexpr, Rows: tl.constexpr,
):
    r = tl.arange(0, Rows)
    e = tl.arange(0, 32)
    j = tl.arange(0, 16)
    ids = tl.load(Ids + r) - 32 * Rank
    loc = tl.where((ids >= 0) & (ids < 32), ids, -1)
    tl.store(Local + r, loc)
    match = (e[:, None] == loc[None, :]).to(tl.int32)
    ordinal = tl.cumsum(match, axis=1) - 1
    count = tl.sum(match, axis=1)
    live = count > 0
    tile = tl.cumsum(live.to(tl.int32), axis=0) - 1
    tl.store(Experts + tile, e, live)
    tl.store(Padded, 16 * tl.sum(live.to(tl.int32), axis=0))
    tl.store(Sorted + 16 * tile[:, None] + ordinal, r[None, :], match != 0)
    tl.store(
        Sorted + 16 * tile[:, None] + j[None, :],
        Rows,
        live[:, None] & (j[None, :] >= count[:, None]),
    )


def pack_q8_routes(ids: torch.Tensor, rank: int):
    """Top-k IDs are unique in each row, so every expert fits one tile."""
    assert ids.shape in ((8, 8), (16, 8))
    assert ids.dtype == torch.int32 and ids.is_contiguous()
    local = torch.empty_like(ids)
    sorted_ids = torch.empty((512,), dtype=torch.int32, device=ids.device)
    experts = torch.empty((32,), dtype=torch.int32, device=ids.device)
    padded = torch.empty((1,), dtype=torch.int32, device=ids.device)
    _route_pack[(1,)](ids, local, sorted_ids, experts, padded, rank, ids.numel(), num_warps=4)
    return local, (sorted_ids, experts, padded)
