import os

import pytest

from aap_safety_sim.cut_in import (
    CutInConfig,
    run_cut_in_exposure,
    smooth_lane_change_progress,
    smoothstep_peak_lateral_acceleration_mps2,
)


def test_smooth_lane_change_has_zero_endpoint_velocity() -> None:
    assert smooth_lane_change_progress(time_s=0.5, onset_s=1.0, duration_s=2.0) == (
        0.0,
        0.0,
    )
    middle = smooth_lane_change_progress(time_s=2.0, onset_s=1.0, duration_s=2.0)
    assert middle == pytest.approx((0.5, 0.75))
    assert smooth_lane_change_progress(time_s=3.0, onset_s=1.0, duration_s=2.0) == (
        1.0,
        0.0,
    )


def test_cut_in_config_rejects_invalid_timing() -> None:
    with pytest.raises(ValueError, match="positive finite"):
        CutInConfig(
            run_id="test",
            seed=1,
            arm="none",
            cut_in_duration_s=0.0,
        )


def test_v2_duration_bound_keeps_peak_lateral_acceleration_below_three() -> None:
    assert smoothstep_peak_lateral_acceleration_mps2(
        lane_change_width_m=3.5, duration_s=2.8
    ) == pytest.approx(2.6785714286)


@pytest.mark.skipif(
    os.environ.get("RUN_METADRIVE_TESTS") != "1",
    reason="set RUN_METADRIVE_TESTS=1 to run the simulator integration test",
)
def test_trace_capture_does_not_change_cut_in_event() -> None:
    pytest.importorskip("metadrive")
    config = CutInConfig(
        run_id="trace-equivalence",
        seed=20276102,
        arm="ttc-0.90",
        ego_speed_mps=24.0,
        challenger_speed_mps=16.0,
        initial_center_gap_m=25.0,
        cut_in_onset_s=0.8,
        cut_in_duration_s=3.2,
        horizon_s=1.0,
        decision_step_s=0.05,
        behavior_version=2,
    )
    expected = run_cut_in_exposure(config)
    trace: list[dict[str, object]] = []
    observed = run_cut_in_exposure(config, trace_rows=trace)

    assert observed == expected
    assert trace
    assert trace[0]["step"] == 0
    assert trace[0]["time_s"] == pytest.approx(0.0)
    assert "pre_center_distance_m" in trace[0]
    assert "post_center_distance_m" in trace[0]
    assert "other_lateral_target_lane_m" in trace[0]
