# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from collections import deque
import queue
from types import SimpleNamespace

import pytest

from vllm.v1.core.sched.output import IterationDetails
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.engine.core import EngineCore, EngineCoreProc
from vllm.v1.metrics.iteration_workload import ScheduledWorkload
from vllm.v1.metrics.stats import SchedulerIterationDetails, SchedulerStats


class FakeEngineCore:
    scheduler = SimpleNamespace(make_stats=SchedulerStats)
    _make_iteration_details_stats = EngineCore._make_iteration_details_stats


def make_iteration_details() -> SchedulerIterationDetails:
    return SchedulerIterationDetails(
        iteration_index=1,
        num_ctx_requests=2,
        num_ctx_tokens=3,
        num_generation_requests=4,
        num_generation_tokens=5,
        elapsed_ms=6.7,
    )


def make_fake_engine(
    collect_stats: bool = True, gpu_iteration_timing: bool = False
) -> SimpleNamespace:
    return SimpleNamespace(
        collect_stats=collect_stats,
        vllm_config=SimpleNamespace(
            observability_config=SimpleNamespace(
                enable_logging_iteration_details=True,
            ),
            gpu_iteration_timing=gpu_iteration_timing,
        ),
    )


def test_untimed_iteration_details_disabled_without_log_stats():
    engine = make_fake_engine(collect_stats=False)

    assert EngineCore._untimed_iteration_details(engine, None) is None
    assert not hasattr(engine, "_iteration_index")


def test_untimed_iteration_details_have_no_elapsed_time():
    engine = make_fake_engine()

    iteration_details = EngineCore._untimed_iteration_details(engine, None)

    assert iteration_details is not None
    assert iteration_details.elapsed_ms is None
    assert iteration_details.is_dummy
    assert engine._iteration_index == 1


def test_untimed_iteration_details_copy_the_scheduled_counts():
    engine = make_fake_engine()
    workload = ScheduledWorkload(sum_decode_kv_tokens=7)
    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=11,
        iteration_details=IterationDetails(1, 8, 2, 3, 4, 5, workload),
    )

    iteration_details = EngineCore._untimed_iteration_details(engine, scheduler_output)

    assert iteration_details == SchedulerIterationDetails(
        0,
        1,
        8,
        2,
        3,
        num_encoder_inputs=4,
        num_encoder_output_tokens=5,
        scheduled_workload=workload,
    )


def test_attach_iteration_details_uses_existing_output():
    iteration_details = make_iteration_details()
    # The scheduler hands the stats the worker output's list, which is shared.
    worker_records: list[SchedulerIterationDetails] = []
    outputs = {
        2: EngineCoreOutputs(
            scheduler_stats=SchedulerStats(iteration_records=worker_records)
        ),
        1: EngineCoreOutputs(scheduler_stats=SchedulerStats()),
    }

    EngineCore._attach_iteration_details(FakeEngineCore(), outputs, iteration_details)

    assert 0 not in outputs
    assert outputs[2].scheduler_stats is not None
    assert outputs[2].scheduler_stats.iteration_records == [iteration_details]
    assert worker_records == []
    assert outputs[1].scheduler_stats is not None
    assert outputs[1].scheduler_stats.iteration_records == []


def test_attach_iteration_details_falls_back_to_client_zero_without_outputs():
    iteration_details = make_iteration_details()
    outputs: dict[int, EngineCoreOutputs] = {}

    EngineCore._attach_iteration_details(FakeEngineCore(), outputs, iteration_details)

    assert set(outputs) == {0}
    assert outputs[0].scheduler_stats is not None
    assert outputs[0].scheduler_stats.iteration_records == [iteration_details]


def test_untimed_iteration_details_defer_to_gpu_timing():
    engine = make_fake_engine(gpu_iteration_timing=True)

    assert EngineCore._untimed_iteration_details(engine, None) is None


def test_dummy_batch_publishes_the_gpu_timings_it_returns():
    record = make_iteration_details()
    engine = SimpleNamespace(
        model_executor=SimpleNamespace(execute_dummy_batch=lambda: [record]),
        scheduler=SimpleNamespace(make_stats=SchedulerStats),
        output_queue=queue.Queue(),
    )

    EngineCoreProc.execute_dummy_batch(engine)

    client_index, outputs = engine.output_queue.get_nowait()
    assert client_index == 0
    assert outputs.scheduler_stats.iteration_records == [record]


@pytest.mark.parametrize(
    ("records", "stats"),
    [
        ([], SchedulerStats()),  # nothing has completed
        (None, SchedulerStats()),  # the worker does not time iterations
        ([make_iteration_details()], None),  # stats are disabled
    ],
)
def test_dummy_batch_publishes_nothing_without_gpu_timings_or_stats(records, stats):
    engine = SimpleNamespace(
        model_executor=SimpleNamespace(execute_dummy_batch=lambda: records),
        scheduler=SimpleNamespace(make_stats=lambda: stats),
        output_queue=queue.Queue(),
    )

    EngineCoreProc.execute_dummy_batch(engine)

    assert engine.output_queue.empty()


def test_idle_state_is_reported_once_per_change():
    engine = make_fake_engine()
    engine.scheduler = SimpleNamespace(make_stats=SchedulerStats)
    engine.output_queue = queue.Queue()
    engine._reported_idle = False

    for idle in (True, True, False, False, True):
        EngineCoreProc._report_idle(engine, idle)

    sent = [outputs for _, outputs in engine.output_queue.queue]
    assert [o.scheduler_stats.engine_idle for o in sent] == [True, False, True]


def test_adaptive_prefill_control_reacts_once_per_prefill_observation():
    engine = SimpleNamespace(
        prefill_schedule_adaptive_target_ms=250.0,
        prefill_schedule_adaptive_update_interval=1,
        prefill_schedule_adaptive_max_interval=128,
        prefill_schedule_adaptive_min_token_budget=816,
        prefill_schedule_high_load_interval=24,
        _adaptive_prefill_interval=24,
        _adaptive_prefill_max_budget=2448,
        _adaptive_prefill_budget=2448,
        _adaptive_prefill_latencies=deque(maxlen=128),
        _adaptive_decode_latencies=deque([30.0] * 127, maxlen=128),
        _adaptive_high_load_latencies=deque([30.0] * 127, maxlen=128),
        _adaptive_prefill_observations=0,
        _adaptive_prefill_healthy_windows=0,
        _adaptive_cold_start=True,
        _adaptive_prefill_p99_ms=None,
        _adaptive_decode_p99_ms=30.0,
        _adaptive_prefill_penalty_p99_ms=None,
        _adaptive_control_p99_ms=None,
        _last_prefill_service_time=0.0,
    )
    output = SimpleNamespace(
        high_prefill_load=True,
        scheduled_timestamp=time.monotonic() - 0.6,
        scheduled_prefill_tokens=816,
        model_step_elapsed_ms=0.0,
    )
    EngineCore._observe_prefill_control(engine, output)

    assert engine._adaptive_prefill_p99_ms >= 500
    assert engine._adaptive_prefill_penalty_p99_ms >= 470
    assert engine._adaptive_control_p99_ms == engine._adaptive_prefill_penalty_p99_ms
    assert engine._adaptive_prefill_interval == 24

    # A previous cheaper chunk makes the next expensive chunk reducible.
    engine._adaptive_prefill_step_by_budget[408] = 100.0
    output.scheduled_timestamp = time.monotonic() - 0.6
    EngineCore._observe_prefill_control(engine, output)
    assert engine._adaptive_control_p99_ms >= 500
    assert engine._adaptive_prefill_interval == 36
    assert engine._adaptive_prefill_budget == 816
    assert engine._adaptive_cold_start is False

    decode_output = SimpleNamespace(
        high_prefill_load=True,
        scheduled_timestamp=time.monotonic() - 0.03,
        scheduled_prefill_tokens=0,
        model_step_elapsed_ms=0.0,
    )
    for _ in range(16):
        EngineCore._observe_prefill_control(engine, decode_output)
    assert engine._adaptive_prefill_interval == 36


def test_adaptive_prefill_cold_start_reacts_to_first_prefill():
    engine = SimpleNamespace(
        prefill_schedule_adaptive_target_ms=250.0,
        prefill_schedule_adaptive_update_interval=1,
        prefill_schedule_adaptive_max_interval=128,
        prefill_schedule_adaptive_min_token_budget=816,
        prefill_schedule_high_load_interval=24,
        _adaptive_prefill_interval=24,
        _adaptive_prefill_max_budget=2448,
        _adaptive_prefill_budget=2448,
        _adaptive_prefill_latencies=deque(maxlen=128),
        _adaptive_decode_latencies=deque(maxlen=128),
        _adaptive_high_load_latencies=deque(maxlen=128),
        _adaptive_prefill_observations=0,
        _adaptive_prefill_healthy_windows=0,
        _adaptive_cold_start=True,
        _adaptive_prefill_p99_ms=None,
        _adaptive_decode_p99_ms=None,
        _adaptive_prefill_penalty_p99_ms=None,
        _adaptive_control_p99_ms=None,
        _last_prefill_service_time=0.0,
    )
    output = SimpleNamespace(
        high_prefill_load=False,
        prefill_decode_overlap=True,
        scheduled_timestamp=time.monotonic() - 0.6,
        scheduled_prefill_tokens=408,
        model_step_elapsed_ms=0.0,
    )
    EngineCore._observe_prefill_control(engine, output)
    # The first measured chunk also establishes the reachable target floor.
    assert engine._adaptive_prefill_interval == 24
    assert engine._adaptive_prefill_budget == 2448
    assert engine._adaptive_prefill_observations == 1
    assert engine._adaptive_cold_start is False


def test_adaptive_prefill_control_forces_aged_service():
    engine = SimpleNamespace(
        prefill_schedule_interval=4,
        prefill_schedule_high_load_interval=128,
        prefill_schedule_adaptive_target_ms=250.0,
        prefill_schedule_adaptive_max_wait_seconds=10.0,
        _adaptive_prefill_interval=256,
        _adaptive_high_load=True,
        _adaptive_oldest_prefill_wait_seconds=0.0,
        _adaptive_prefill_max_budget=2448,
        prefill_schedule_adaptive_min_token_budget=816,
        _last_prefill_service_time=time.monotonic() - 11.0,
        _prefill_schedule_step=7,
        scheduler=SimpleNamespace(get_oldest_prefill_wait_seconds=lambda: 20.0),
    )
    assert not EngineCore._should_throttle_prefills(engine, high_load=True)
    assert engine._adaptive_aging_interval == 29
    assert engine._adaptive_aging_token_budget == 1632
    assert engine._adaptive_oldest_prefill_wait_seconds == 20.0


def test_adaptive_prefill_control_resets_after_quiet_period():
    engine = SimpleNamespace(
        prefill_schedule_high_load_interval=128,
        prefill_schedule_interval=4,
        _adaptive_prefill_max_budget=2448,
        _adaptive_prefill_interval=512,
        _adaptive_prefill_budget=816,
        _adaptive_prefill_latencies=deque([600.0], maxlen=128),
        _adaptive_decode_latencies=deque([30.0], maxlen=128),
        _adaptive_high_load_latencies=deque([30.0, 600.0], maxlen=128),
        _adaptive_drain_latencies=deque([50.0], maxlen=128),
        _adaptive_prefill_observations=8,
        _adaptive_prefill_healthy_windows=2,
        _adaptive_prefill_p99_ms=600.0,
        _adaptive_decode_p99_ms=30.0,
        _adaptive_prefill_penalty_p99_ms=570.0,
        _adaptive_control_p99_ms=600.0,
        _adaptive_cold_start=False,
        _adaptive_reset_count=2,
        _adaptive_quiet_since=1.0,
    )
    EngineCore._reset_adaptive_prefill_control(engine)
    assert engine._adaptive_prefill_interval == 4
    assert engine._adaptive_prefill_budget == 2448
    assert not engine._adaptive_high_load_latencies
    assert not engine._adaptive_drain_latencies
    assert engine._adaptive_control_p99_ms is None
    assert engine._adaptive_cold_start is True
    assert engine._adaptive_reset_count == 3
    assert engine._adaptive_quiet_since is None


def test_attach_kv_cache_stats_without_request_output():
    engine = SimpleNamespace(
        scheduler=SimpleNamespace(
            get_kv_cache_block_counts=lambda: (20, 5, 75, 100),
            get_kv_cache_token_counts=lambda: (320, 80, 1200, 1600),
            get_request_kv_token_counts=lambda: {"request-1": 160},
            get_spec_profitability_stats=lambda: {
                "last_selected_k": 2,
                "batches": {},
            },
        ),
        _adaptive_prefill_interval=48,
        _adaptive_prefill_budget=816,
        _adaptive_prefill_p99_ms=410.0,
        _adaptive_control_p99_ms=42.0,
        _adaptive_oldest_prefill_wait_seconds=12.0,
        _adaptive_aging_interval=24,
        _adaptive_aging_token_budget=1632,
    )
    outputs = {}
    EngineCore._attach_kv_cache_stats(engine, outputs)

    assert outputs[0].kv_cache_usage == 0.75
    assert outputs[0].kv_cache_free_blocks == 25
    assert outputs[0].kv_cache_immediate_free_blocks == 20
    assert outputs[0].kv_cache_evictable_blocks == 5
    assert outputs[0].kv_cache_pinned_blocks == 75
    assert outputs[0].kv_cache_total_blocks == 100
    assert outputs[0].kv_cache_immediate_free_tokens == 320
    assert outputs[0].kv_cache_evictable_tokens == 80
    assert outputs[0].kv_cache_pinned_tokens == 1200
    assert outputs[0].kv_cache_total_tokens == 1600
    assert outputs[0].request_kv_tokens == {"request-1": 160}
    assert outputs[0].prefill_control_interval == 48
    assert outputs[0].prefill_control_slo_p99_ms == 42.0
    assert outputs[0].prefill_control_oldest_wait_seconds == 12.0
    assert outputs[0].prefill_control_aging_interval == 24
    assert outputs[0].prefill_control_aging_token_budget == 1632
    assert outputs[0].prefill_control_high_load is None
    assert outputs[0].prefill_control_cold_start is None
    assert outputs[0].spec_profitability["last_selected_k"] == 2


def test_dynamic_mamba_prefill_subblock_tracks_decode_pressure():
    engine = SimpleNamespace(
        mamba_prefill_subblock_tokens=408,
        prefill_schedule_adaptive_target_ms=250.0,
        _adaptive_control_p99_ms=None,
        _last_mamba_prefill_subblock_tokens=None,
    )
    assert EngineCore._current_mamba_prefill_subblock(engine, True, False) == 408
    engine._adaptive_control_p99_ms = 100.0
    assert EngineCore._current_mamba_prefill_subblock(engine, True, False) == 408
    engine._adaptive_control_p99_ms = 300.0
    assert EngineCore._current_mamba_prefill_subblock(engine, True, False) == 204
    engine._adaptive_control_p99_ms = 100.0
    assert EngineCore._current_mamba_prefill_subblock(engine, True, True) == 204
    assert EngineCore._current_mamba_prefill_subblock(engine, False, False) is None


def test_overlap_controller_applies_adaptive_prefill_budget():
    engine = SimpleNamespace(
        prefill_schedule_adaptive_target_ms=250.0,
        _adaptive_prefill_budget=816,
        _adaptive_aging_token_budget=None,
        decode_active_prefill_token_budget=2448,
    )
    assert (
        EngineCore._current_prefill_token_budget(engine, high_load=False, overlap=True)
        == 816
    )
    assert (
        EngineCore._current_prefill_token_budget(engine, high_load=False, overlap=False)
        == 2448
    )


def test_adaptive_prefill_controller_prefers_decode_gap_signal():
    engine = SimpleNamespace(
        scheduler=SimpleNamespace(get_decode_gap_p99_ms=lambda: 300.0),
        prefill_schedule_adaptive_target_ms=250.0,
        prefill_schedule_adaptive_update_interval=1,
        prefill_schedule_adaptive_max_interval=128,
        prefill_schedule_adaptive_min_token_budget=816,
        prefill_schedule_high_load_interval=24,
        prefill_schedule_interval=4,
        _adaptive_control_tier="overlap",
        _adaptive_prefill_interval=4,
        _adaptive_prefill_max_budget=2448,
        _adaptive_prefill_budget=2448,
        _adaptive_prefill_latencies=deque(maxlen=128),
        _adaptive_decode_latencies=deque(maxlen=128),
        _adaptive_high_load_latencies=deque(maxlen=128),
        _prefill_ms_per_token_samples=deque(maxlen=128),
        _adaptive_prefill_observations=0,
        _adaptive_prefill_healthy_windows=0,
        _adaptive_cold_start=True,
        _adaptive_prefill_p99_ms=None,
        _adaptive_decode_p99_ms=None,
        _adaptive_decode_gap_p99_ms=None,
        _adaptive_prefill_penalty_p99_ms=None,
        _adaptive_control_p99_ms=None,
        _last_prefill_service_time=0.0,
    )
    output = SimpleNamespace(
        high_prefill_load=False,
        prefill_decode_overlap=True,
        scheduled_timestamp=time.monotonic() - 0.1,
        scheduled_prefill_tokens=204,
        model_step_elapsed_ms=0.0,
    )
    EngineCore._observe_prefill_control(engine, output)
    assert engine._adaptive_decode_gap_p99_ms == 300.0
    assert engine._adaptive_control_p99_ms == 300.0
    assert engine._adaptive_prefill_interval == 6


def test_adaptive_prefill_tier_transition_preserves_feedback():
    engine = SimpleNamespace(
        _adaptive_control_tier="overlap",
        _adaptive_prefill_interval=32,
        prefill_schedule_high_load_interval=24,
        _last_prefill_service_time=0.0,
    )
    EngineCore._activate_adaptive_prefill_tier(engine, "high")
    assert engine._adaptive_prefill_interval == 32
    EngineCore._activate_adaptive_prefill_tier(engine, "overlap")
    assert engine._adaptive_prefill_interval == 32
