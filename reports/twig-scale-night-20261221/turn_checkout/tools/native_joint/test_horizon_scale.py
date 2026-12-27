"""Regression tests for the optional balanced-horizon publication model."""

import numpy as np
import pytest

from .anchor_stream import Anchor
from .horizon_scale import HorizonScale
from .run_online import parameters, stream_tuning
from .streaming import StreamTuning, TiltStream


def pose(t, x):
    return np.array([t, x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])


def test_lag_and_original_profile():
    assert parameters("balanced-horizon", {}) == parameters("balanced", {})
    assert not StreamTuning(**stream_tuning("balanced")).propagate_scale
    profile = StreamTuning(**stream_tuning("balanced-horizon"))
    assert profile.reference_tau_s == 15.0 and profile.propagate_scale
    for overrides in [{"anchor_lag": 0}, {"first_estimate": True}]:
        with pytest.raises(ValueError):
            parameters("balanced-horizon", overrides)


def test_apply_is_causal_and_does_not_change_rotation_or_previous_outputs():
    anchor = Anchor()
    anchor.scale = HorizonScale()
    head = pose(2.0, 4.0)[None, :]
    anchor.update(pose(0.0, 0.0), pose(0.0, 1.0))
    old = anchor.apply(head)
    anchor.update(pose(1.0, 2.0), pose(1.0, 3.2))
    factor = 1.0 + (2.7 / 2.5 - 1.0) * 16.0 / 17.0
    now = anchor.apply(head)
    np.testing.assert_allclose(now[0], pose(2.0, 3.2 + 2.0 * factor))
    np.testing.assert_array_equal(old[0], pose(2.0, 5.0))
    np.testing.assert_array_equal(head[0], pose(2.0, 4.0))
    with pytest.raises(ValueError):
        anchor.apply(pose(0.9, 0.0)[None, :])


def test_stop_gap_and_outlier():
    scale = HorizonScale()
    zero = np.zeros(3)
    assert scale.update(0.0, zero, zero) == 1.0
    assert scale.update(0.25, zero, zero + 1.0) == 1.0
    assert scale.update(2.0, zero, zero) == 1.0
    assert len(scale.window) == 1
    assert 1.0 < scale.update(2.5, [1.0, 0.0, 0.0], [100.0, 0.0, 0.0]) < 1.13
    for t in (2.0, 2.5, np.nan):
        with pytest.raises(ValueError):
            scale.update(t, zero, zero)
    assert scale.update(4.0, zero, zero) == 1.0


def test_tilt_reference_preserves_local_window():
    stamps = np.arange(501) / 100.0
    force = np.tile([0.0, 0.0, 9.81], (len(stamps), 1))
    force[301:, 0] = 0.5
    with pytest.raises(ValueError):
        TiltStream(stamps, force, reference_tau_s=0.0)
    base = TiltStream(stamps, force, span_s=1.0)
    early = TiltStream(stamps, force, span_s=1.0, reference_tau_s=1.0)
    for t in stamps[::10]:
        base.advance(pose(t, 0.0))
        current = early.advance(pose(t, 0.0))
    assert np.isfinite(current).all()
    np.testing.assert_allclose(base.history[0][4], early.history[0][4])
    assert 0 < early.up_sum[0] / early.up_sum[2] < base.up_sum[0] / base.up_sum[2]


@pytest.mark.parametrize("profile", ["balanced", "balanced-horizon"])
def test_profile_reaches_live_consumer(profile, tmp_path, monkeypatch):
    """Build the real CPU stream and publisher without loading the GPU tracker."""
    import hashlib
    import json
    import sys
    from types import SimpleNamespace
    from . import online_runtime

    monkeypatch.setitem(
        sys.modules, "temporal_depth", SimpleNamespace(sample_maps=None)
    )
    monkeypatch.setattr(online_runtime, "install", lambda *a, **kw: None)
    imu = tmp_path / "imu.csv"
    imu.write_text("0,0,0,0,0,0,9.81\n10000000,0,0,0,0,0,9.81\n")
    cfg = tmp_path / "cfg.json"
    cfg.write_text(
        json.dumps(
            dict(
                imu_csv=str(imu),
                imu_sha256=hashlib.sha256(imu.read_bytes()).hexdigest(),
                time_offset_s=0.0,
                T_imu_cam=np.eye(4).tolist(),
            )
        )
    )
    slam = SimpleNamespace(
        kf_stride=2,
        M=100,
        n=0,
        local_window=0,
        cfg=SimpleNamespace(slam=SimpleNamespace(num_init=8, ITER=2)),
    )
    args = SimpleNamespace(
        tracker="cotracker3",
        select="superpoint",
        mode="rgbd",
        output_frame="imu",
        image_channels="gray",
        stride=1,
        save_front_cache=False,
        out=tmp_path,
    )
    params = parameters(profile, {})
    session = online_runtime.Session(
        slam,
        args,
        (500.0, 500.0, 320.0, 200.0),
        cfg,
        iterations=params["iterations"],
        window=params["window"],
        anchor_lag=params["anchor_lag"],
        stream_tuning=stream_tuning(profile),
    )
    consumer = session.callback.consumer
    try:
        enabled = profile == "balanced-horizon"
        assert isinstance(consumer.anchor.scale, HorizonScale) == enabled
        assert consumer.stream.tilt.reference_tau_s == (15.0 if enabled else None)
        assert consumer.stream.noise.preferred_tracks == 32
        assert session.callback.anchor_lag == 14
    finally:
        consumer.pool.shutdown()
        consumer.file.close()
