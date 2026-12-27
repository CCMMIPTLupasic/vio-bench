"""Protect the explicit Observer preset independently of experimental profile additions."""
from pathlib import Path
import json

from .run_online import parameters, stream_tuning
from .streaming import StreamTuning


def test_observer_settings_match_recorded_runs():
    contract = json.loads(Path(__file__).with_name("observer_profile.json").read_text())
    name = contract["profile"]
    assert name == "balanced-observer"
    p = contract["parameters"]
    assert parameters(name, {}) == dict(
        iterations=p["iterations"], window=p["window"], patches=p["points"],
        ba_iters=p["ba_iterations"], backward=p["backward"], anchor_lag=contract["anchor_lag"],
    )
    assert stream_tuning(name) == p["stream_tuning"]
    tuning = StreamTuning(**stream_tuning(name))
    assert tuning.tilt_observer and tuning.velocity_window and not tuning.scale_continuity
