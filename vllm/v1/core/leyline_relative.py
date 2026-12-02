"""Conservative Leyline planning for explicitly relative-position cache groups.

Unlike rotary/Mamba models, every stored state is a token-indexed cell. Full
attention needs the entire reused suffix; sliding attention and short convs
need their boundary history only. Every required donor cell is checked and
pinned before allocation. Commit uses the existing atomic publication/fence.
"""

import math

from vllm.logger import init_logger
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.core.kv_cache_utils import resolve_block_hashes

logger = init_logger(__name__)


def has_relative_cache_groups(config):
    return any(
        getattr(spec, "leyline_position_encoding", None) == "relative"
        for g in getattr(config, "kv_cache_groups", ())
        for spec in g.distinct_specs
    )


def is_relative_topology(config):
    groups = getattr(config, "kv_cache_groups", ())
    if not has_relative_cache_groups(config):
        return False
    for group in groups:
        encodings = {
            getattr(spec, "leyline_position_encoding", None)
            for spec in group.distinct_specs
        }
        if (
            group.manager_cls not in (FullAttentionManager, SlidingWindowManager)
            # Layouts can share an allocation policy even with different
            # positional encodings. The worker validates and applies each
            # layer's own encoding and geometry before touching storage.
            or not encodings
            or not encodings <= {"relative", "rotary"}
            or any(
                getattr(spec, "tokens_per_state", None) != 1
                for spec in group.distinct_specs
            )
        ):
            logger.info_once(
                "Relative splice cannot use KV policy %s (encodings=%s)",
                group.manager_cls.__name__,
                tuple(sorted(map(str, encodings))),
            )
            return False
    return True


def prepare_relative_splice(manager, request, s, e, r, length):
    from vllm.v1.core.leyline_splice import LeylineSplicePlan, _fallback, logger

    groups = manager.kv_cache_config.kv_cache_groups
    managers = manager.coordinator.single_type_managers
    full = [i for i, g in enumerate(groups) if g.manager_cls is FullAttentionManager]
    if not full:
        _fallback(request, "relative_no_full_attention")
        return None
    grid = math.lcm(*(mgr.block_size for mgr in managers))
    max_window = max(
        (
            g.sliding_window_reach + 1
            for g in groups
            if g.manager_cls is SlidingWindowManager
        ),
        default=0,
    )
    boundary = (e + length - 1) // grid * grid
    # Require the entire sliding history to lie in the matched suffix.
    if boundary - e < max_window + grid:
        _fallback(request, "relative_suffix_too_short")
        return None
    delta = s + r - e
    ranges = []
    for gid, (group, mgr) in enumerate(zip(groups, managers)):
        bs = mgr.block_size
        hashes = resolve_block_hashes(
            request.donor_block_hashes, manager.block_pool.hash_block_size, bs
        )
        pos = (
            e
            if group.manager_cls is FullAttentionManager
            else max(e, boundary - group.sliding_window_reach)
        )
        while pos < boundary:
            index, offset = divmod(pos, bs)
            if index >= len(hashes):
                _fallback(request, "relative_donor_hash_missing")
                return None
            found = manager.block_pool.get_cached_block(hashes[index], [gid])
            if (
                not found
                or found[0].is_null
                or found[0].block_hash in getattr(mgr, "cached_blocks_this_step", ())
            ):
                _fallback(request, "relative_donor_cache_missing")
                return None
            size = min(bs - offset, boundary - pos)
            ranges.append((gid, found[0], offset, pos + delta, size))
            pos += size
    pins = list({block.block_id: block for _, block, *_ in ranges}.values())
    manager.block_pool.touch(pins)
    plan = LeylineSplicePlan(s + r, boundary + delta, delta, ranges, [], pins)
    request._leyline_max_cacheable_tokens = s + r
    request.leyline_splice_plan = plan
    logger.info(
        "[leyline-relative] req=%s planned middle=%d target=%d groups=%d ranges=%d",
        request.request_id,
        plan.middle_end,
        plan.target_end,
        len(groups),
        len(ranges),
    )
    return plan
