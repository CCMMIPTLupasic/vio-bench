import pytest
from .run_online import parameters


def test_balanced_tuning_reaches_pose_estimator():
    import numpy as np
    from .run_online import stream_tuning
    from .streaming import PoseStream, StreamTuning

    assert parameters("balanced", {}) == dict(window=10, iterations=4, patches=100,
                                               ba_iters=2, backward=False, anchor_lag=14)
    for profile, expected in (("fast", (20, 2., 0)), ("bidirectional", (20, 2., 0)),
                              ("balanced", (25, 3., 32))):
        imu = np.zeros((10, 3))
        stream = PoseStream(np.eye(4), np.eye(3), np.arange(10)*.01, imu, imu,
                            tuning=StreamTuning(**stream_tuning(profile)))
        assert (stream.course.model.warmup, stream.tilt.speed, stream.noise.preferred_tracks) == expected


def test_recommended_profiles_are_complete_and_do_not_mutate():
    assert parameters("fast", {}) == dict(window=8, iterations=3, patches=100,
                                          ba_iters=2, backward=False, anchor_lag=14)
    assert parameters("bidirectional", {}) == dict(window=12, iterations=4, patches=49,
                                                   ba_iters=2, backward=True, anchor_lag=0)
    assert parameters("fast", {"first_estimate": True})["anchor_lag"] == 0
    assert parameters("fast", {"iterations": 4})["iterations"] == 4
    assert parameters("fast", {"iterations": None})["iterations"] == 3
    for override in (dict(anchor_lag=5), dict(patches=55), dict(iterations=0),
                     dict(first_estimate=True, anchor_lag=4)):
        with pytest.raises(ValueError):
            parameters("fast", override)


def test_unmodified_frozen_sources_render_with_live_tracker(tmp_path):
    """Check that the documented M3ED and standard wrappers are reproducible."""
    from pathlib import Path
    from zipfile import ZipFile
    from .prepare import prepare as clock
    from .prepare_revision import prepare as revision
    from .restore_late import prepare_late
    from .prepare_revision_late import prepare as revision_late
    from .prepare_fast_ba import prepare, share_depth_maps
    from .run_online import render
    from .prepare_online import instrument

    here = Path(__file__).parent
    with ZipFile(here/"reference-runtime-20261211.zip") as archive:
        archive.extractall(tmp_path/"original")
    with ZipFile(here/"reference-live-late-20261208.zip") as archive:
        archive.extractall(tmp_path/"frozen")
    clock(tmp_path/"original/runtime", tmp_path/"clocked")
    backend = tmp_path/"backend"
    revision(tmp_path/"clocked", backend)
    standard = instrument(share_depth_maps((backend/"leap_stereo.py").read_text()))
    short = instrument(share_depth_maps((backend/"leap_stereo.py").read_text()), short_scale=True)
    assert short.count("revision.short_system(S, y)") == 1
    assert "revision.short_system" not in standard
    assert "session.frame(k)" in standard and "rgbd.validate_all(rgbd_rows)" not in standard
    assert "early_stereo=True" not in standard
    alternate = instrument(share_depth_maps((backend/"leap_stereo.py").read_text()),
                           early_stereo=True)
    assert "from tools.native_joint.revision_model import RevisionModel" in alternate
    assert alternate.count("early_stereo=True") == 1
    prepare_late(tmp_path/"clocked", tmp_path/"frozen", tmp_path/"restored")
    revision_late(tmp_path/"restored", backend, tmp_path/"late")
    fast = tmp_path/"fast"
    prepare(tmp_path/"late", fast, between=0, stop_rejected=True, reuse_depth=True)
    path = fast/"late-entry.py"
    previous = path.read_bytes()
    target = tmp_path/"generated"
    target.mkdir()
    wrapper = render(fast/"late_entry.py", target)
    assert str(target/"late-entry.py") in wrapper.read_text()
    assert previous == path.read_bytes()
    source = (target/"late-entry.py").read_text()
    assert "session.frame(k)" in source
    assert "a.track_filter!='common' or a.tracker not in ('cotracker3','cached')" in source
    assert "a.cache_noise_ablation and (a.tracker!='cached'" in source
    assert "early_stereo=True" not in source
    render(fast/"late_entry.py", target, early_stereo=True)
    alternate = (target/"late-entry.py").read_text()
    assert "from tools.native_joint.revision_model import RevisionModel" in alternate
    assert alternate.count("early_stereo=True") == 1
    assert previous == path.read_bytes()
    render(fast/"late_entry.py", target, early_stereo=0.25)
    assert (target/"late-entry.py").read_text().count("early_stereo=0.25") == 1
    assert previous == path.read_bytes()
    old_ba = (fast/"revision_ba.py").read_bytes()
    render(fast/"late_entry.py", target, early_stereo=0.25, short_scale=True)
    assert (target/"revision_ba.py").read_text().count("revision.short_system(S, y)") == 1
    assert str(target/"revision_ba.py") in (target/"late-entry.py").read_text()
    assert old_ba == (fast/"revision_ba.py").read_bytes()
    assert previous == path.read_bytes()


@pytest.mark.parametrize("flags,expected", [
    ([], False), (["--early-stereo"], 0.5), (["--early-stereo", "0.25"], 0.25),
    (["--early-stereo=0.5"], 0.5),
])
def test_early_stereo_cli(tmp_path, monkeypatch, flags, expected):
    import torch
    from types import SimpleNamespace
    from . import run_online

    config = tmp_path / "config.json"
    config.write_text("{}")
    monkeypatch.setattr("sys.argv", [
        "run_online", "--entry", "entry.py", "--out", str(tmp_path / "out"),
        "--gyro-config", str(config), "--measurement-config", str(config),
        *flags, "--", "--input", "images",
    ])
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(total_memory=2**34))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *a, **k: None)
    calls = []
    monkeypatch.setattr(run_online, "run",
                        lambda entry, args, settings, **kw: calls.append((args[:2], kw)))
    run_online.main()
    assert calls == [(["--input", "images"], dict(early_stereo=expected))]


def test_short_scale_cli_requires_stereo(tmp_path, monkeypatch, capsys):
    from . import run_online
    monkeypatch.setattr("sys.argv", [
        "run_online", "--entry", "entry.py", "--out", str(tmp_path / "out"),
        "--gyro-config", "gyro.json", "--measurement-config", "joint.json",
        "--short-scale", "--", "--input", "images",
    ])
    with pytest.raises(SystemExit):
        run_online.main()
    assert "--short-scale needs --right" in capsys.readouterr().err
