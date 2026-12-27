import numpy as np
from scipy.spatial.transform import Rotation
from .preview_pose import Preview, ReplayClock


def test_preview_is_causal_and_does_not_change_published_rows():
    clock = np.arange(151)/100.
    omega = np.zeros((len(clock), 3))
    omega[:, 2] = .25
    preview = Preview(clock, omega)
    assert preview.estimate(.1) is None
    rows = np.array([[t, 2*t, 0., 0., 0., 0., 0., 1.] for t in (0., .1, .2)])
    for row in rows:
        preview.publish(row, np.array([0., 0., .05]))
    rows[:] = 0
    p, ts = preview.estimate(.4)
    assert ts == .2
    np.testing.assert_allclose(Rotation.from_quat(p[4:]).as_rotvec(), [0., 0., .04])
    np.testing.assert_allclose(p[1:4], [.4+.4*np.cos(.02), .4*np.sin(.02), 0])
    omega[clock > .4] = 100
    np.testing.assert_equal(preview.estimate(.4)[0], p)
    assert preview.estimate(1.3) is None and preview.estimate(.2) is None


def test_arrivals_continue_before_visual_publication(tmp_path):
    p = Preview(np.arange(20)*.01, np.zeros((20, 3)))
    times = np.arange(3)*.002
    replay = ReplayClock(times, tmp_path, p)
    deadlines = [replay.receive(t) for t in times]
    replay.close()
    assert replay.max_queue <= len(times)
    np.testing.assert_allclose(np.diff(deadlines), .002, atol=1e-8)
    assert (tmp_path/"preview.txt").read_text() == ""
