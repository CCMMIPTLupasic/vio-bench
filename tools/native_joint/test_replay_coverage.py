import json
import pytest
from .run_landmarks import cached_packets


def test_replay_requires_every_scheduled_packet(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"kf_stride": 2}))
    for fid in [1, 3, 7]:
        (tmp_path / f"frame_{fid:06d}.npz").touch()
    with pytest.raises(ValueError, match="Missing tracker packet 5"):
        cached_packets(tmp_path, 8)
    (tmp_path / "frame_000005.npz").touch()
    paths, last = cached_packets(tmp_path, 8)
    assert len(paths) == 4 and last == 6
    with pytest.raises(ValueError, match="Missing tracker packet 9"):
        cached_packets(tmp_path, 10)
