import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from tools.route_map.build import encode, make_map
from tools.route_map.cloud import accumulate
from tools.route_map.evaluate import align, matched
from tools.route_map.fusion import MapOffset, fuse
from tools.route_map.localizer import Localizer
from tools.route_map.mapper import camera_to_body, frames_to_camera, pose_estimate
from tools.route_map.reconstruct import multiview

K = np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]])


def test_lever_and_camera_rotation_roundtrip():
    pose = np.array([[0, 1, 2, 3, *Rotation.from_rotvec([0.2, 0.3, 0.1]).as_quat()]])
    T = np.eye(4)
    T[:3, 3] = [0.2, 0.01, 0.5]
    T[:3, :3] = Rotation.from_rotvec([0.8, -0.4, 0.2]).as_matrix()
    r, p = frames_to_camera(pose, T)
    np.testing.assert_allclose(camera_to_body(r[0], p[0], T), pose[0, 1:], atol=1.0e-9)


def test_triangulates_without_stereo_and_rejects_bad_ray():
    uv = [
        np.array([[320 - 100 * x, 240, 0], [300 - 100 * x, 240 + 100 * x, 0.0]])
        for x in [0, 0.5, 1]
    ]
    R = np.array([np.eye(3)] * 3)
    c = np.array([[0.0, 0, 0], [0.5, 0, 0], [1.0, 0, 0]])
    edges = {(0, j): np.array([[0, 0, 0.1, 0.4], [1, 1, 0.2, 0.3]]) for j in [1, 2]}
    z = multiview(uv, K, R, c, edges)
    assert z[0][0, 0] == pytest.approx(0.25)
    assert z[0][1, 0] == 0
    assert not np.any(multiview(uv, K, R, c * 0, edges)[0])


def test_pose_with_bad_matches():
    rng = np.random.default_rng(42)
    xyz = rng.uniform([-2, -1, 2], [2, 1, 10], (60, 3))
    c = np.array([0.3, -0.25, 0.04])
    r = Rotation.from_rotvec([0.07, -0.04, 0.02]).as_matrix()
    y = (xyz - c) @ r
    uv = y[:, :2] / y[:, 2, None] * 400 + K[:2, 2]
    uv[:10] = uv[:10][::-1]
    R, pos, ids, _ = pose_estimate(xyz, uv, K)
    np.testing.assert_allclose(pos, c, atol=0.01)
    np.testing.assert_allclose(R, r, atol=0.01)
    assert len(ids) >= 50


def test_missing_features(tmp_path):
    im = np.zeros((80, 80), "B")
    with pytest.raises(ValueError):
        encode(im, np.zeros((100, 100)))
    k = encode(im, np.zeros_like(im))
    with pytest.raises(ValueError):
        make_map(tmp_path / "a.npz", K, np.eye(4), trajectory()[:3], [0, 1, 2], [k] * 3)


def test_portable_map_image_roundtrip(tmp_path):
    im = np.random.default_rng(42).integers(0, 256, (480, 640), dtype=np.uint8)
    poses = trajectory()[[0, 5, 10]]
    # Frontoparallel plane 4 m away. Motion by 20 cm shifts the image by 20 pixels.
    feat = [
        encode(np.roll(im, -20 * i, axis=1), np.full(im.shape, 0.25, "f"))
        for i in range(3)
    ]
    path = tmp_path / "plane.npz"
    counts = make_map(path, K, np.eye(4), poses, [0, 5, 10], feat)
    assert counts["triangulated"] > 20
    model = Localizer(path)
    assert model.locate(np.zeros_like(im)) is None
    candidate = model.locate(np.roll(im, -30, axis=1))
    np.testing.assert_allclose(candidate["body"][:3], [0.30, 0.0, 0.0], atol=0.02)


def test_season_search_ignores_future():
    from tools.route_map.route_search import search

    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(2, 30, 30))
    s = np.arange(len(a), dtype=float)
    v = s * 0.5
    full = search(s, v, a, b)[1]
    for n in (1, 9, 19, 29):
        np.testing.assert_allclose(full[:n], search(s, v[:n], a, b[:n])[1])


def trajectory():
    t = np.arange(100) * 0.1
    return np.c_[t, t * 0.4, np.zeros((100, 5)), np.ones(100)]


def observations():
    i = np.arange(1, 10) * 8
    a = np.column_stack(
        [i, i, trajectory()[i], np.tile([29, 0.6, 40, 1, 3, 7, 0.2], (len(i), 1))]
    )
    a[:, 3] += 0.3
    return a


def test_causal_updates_and_speed_bound():
    tr = trajectory()
    rows = observations()
    v, epochs = fuse(tr, rows, smooth=True)
    assert len(epochs) == 7 and epochs[0] >= 26
    np.testing.assert_array_equal(v[: epochs[0]], tr[: epochs[0]])
    np.testing.assert_array_equal(v[:, 4:], tr[:, 4:])
    assert np.max(abs(np.diff((v - tr)[:, 1]))) <= 0.006000001
    assert v[-1, 1] > tr[-1, 1]
    for end in [35, 51, 70]:
        np.testing.assert_array_equal(v[:end], fuse(tr[:end], rows, smooth=True)[0])


def test_outlier_guard_and_mismatched_clocks():
    tr = trajectory()
    for col, val in [(3, 40.0), (10, 9.0), (12, 2.0), (14, 1.0), (3, np.nan)]:
        a = observations()
        a[:, col] = val
        v, steps = fuse(tr, a)
        assert not steps
        np.testing.assert_array_equal(v, tr)
    with pytest.raises(ValueError):
        fuse(tr, observations(), delay=-1)
    with pytest.raises(ValueError):
        fuse(tr, observations()[::-1])
    with pytest.raises(ValueError):
        MapOffset().push(tr[0], observations()[0])


def test_one_voxel_vote_per_image():
    p = accumulate(np.zeros((10, 3)), np.arange(10), np.array([0] * 8 + [1, 2]))
    assert p[0, 4] == 3


def test_rigid_alignment_and_unique_time_pairs():
    y = np.eye(3)
    r, b = align(y, 2 * y)
    assert np.linalg.det(r) == pytest.approx(1.0)
    assert not np.allclose(y @ r + b, 2 * y)
    ids, q = matched(
        np.array([[0.03, 1, 2, 3], [0.01, 2, 2, 2], [0.4, 0, 0, 0]]),
        np.array([0.0, 0.2]),
    )
    assert ids.tolist() == [0] and q.tolist() == [[2.0, 2.0, 2.0]]


def test_stream_never_queues_and_drops_stale_answers():
    from threading import Event

    from tools.route_map.stream import RouteFeedback

    im = np.zeros((4, 4), "B")
    stop = Event()

    class Block:
        def locate(self, gray, seed):
            assert stop.wait(3)
            assert gray[0, 0] == 0
            return None

    t = trajectory()
    with RouteFeedback(Block(), max_latency=0.2) as stream:
        np.testing.assert_array_equal(stream.update(t[0], im), t[0])
        im[:] = 10
        stream.update(t[1], im)
        stop.set()
        stream.pending.result(timeout=3)
        stream.update(t[5])
        assert (stream.skipped, stream.stale, stream.submitted) == (1, 1, 1)
        with pytest.raises(ValueError):
            stream.update(t[4])
    with pytest.raises(RuntimeError):
        stream.update(t[6])


def test_worker_uses_pose_at_image_time_and_applies_consensus():
    from tools.route_map.stream import RouteFeedback

    t = trajectory()

    class Deterministic:
        def locate(self, gray, seed):
            pose = t[seed, 1:8].copy()
            pose[0] += 0.3
            return dict(
                body=pose, n=30, ratio=0.4, spread=40, res=0.7, nref=2, ref=3, base=0.1
            )

    with RouteFeedback(Deterministic()) as stream:
        im = np.ones((4, 4), "B")
        for i in [0, 8, 16]:
            stream.update(t[i], im, i)
            stream.pending.result(timeout=3)
            answer = stream.update(t[i + 1])
        assert stream.updates == 1
        np.testing.assert_allclose(stream.state.offset, [0.12, 0, 0])
        assert answer[1] - t[17, 1] == pytest.approx(0.006)


def test_uncertainty_degenerate_points():
    from tools.route_map.condition import uncertainty

    x = np.tile([0.0, 0.0, 5.0], (24, 1))
    u = uncertainty(x, np.eye(3), np.zeros(3), K, np.zeros(24))
    assert np.isinf(u).all()
