from types import SimpleNamespace
import numpy as np
import pytest
torch = pytest.importorskip("torch")

from .online_tracker import EncoderCache, spatial, sdpa
from .live_packets import LiveCallback, LivePackets, correspondence


def test_reuse_strictly_checks_pixels_and_reverse_direction():
    cache = EncoderCache(lambda a: a.square(), 2)
    x = torch.arange(24.).reshape(8, 3)
    y = torch.cat((x[2:], x[:2]))
    z = y.roll(-2, dims=0).clone()
    z[1, 0] += .01
    for v in (x, x.flip(0), y, z):
        torch.testing.assert_close(cache(v), v.square())
    assert cache.requested == 32 and cache.encoded == 18


def test_spatial_matches_5d_pinned_border_and_offset_order():
    frames = torch.randn(1, 3, 16, 5, 6)
    points = torch.tensor([[[1.25, 3.75], [-2.5, 1.], [7., 8.]]]).repeat(3, 1, 1)
    out = spatial(1)(frames, points)
    for i, x in enumerate((-1, 0, 1)):
        for j, y in enumerate((-1, 0, 1)):
            grid = (points+points.new_tensor([x, y])) * points.new_tensor([.4, .5])-1
            g3 = torch.nn.functional.pad(grid, (0, 1), value=-1)
            ref = torch.nn.functional.grid_sample(
                frames[0].unsqueeze(2), g3[:, :, None, None, :],
                padding_mode="border", align_corners=True)
            torch.testing.assert_close(out[0, :, :, i, j], ref[:, :, :, 0, 0].transpose(1, 2))


def test_attention_keeps_heads_and_context_order():
    layer = SimpleNamespace(heads=2, scale=.5, to_out=torch.nn.Identity(),
                            to_q=torch.nn.Linear(8, 8), to_kv=torch.nn.Linear(8, 16))
    x, context = torch.randn(2, 4, 8), torch.randn(2, 9, 8)
    def h(a):
        return a.reshape(2, -1, 2, 4).transpose(1, 2)
    k, v = map(h, layer.to_kv(context).chunk(2, dim=-1))
    w = (h(layer.to_q(x)) @ k.transpose(-2, -1) * .5).softmax(-1)
    ref = (w @ v).transpose(1, 2).reshape(x.shape)
    torch.testing.assert_close(sdpa(layer)(x, context), ref)


def sample(a, b, xy):
    return np.ones(len(xy)), np.ones(len(xy)), np.ones(len(xy), bool)


def tracks(k):
    x = np.arange(12, dtype=float)
    xy = np.stack((22+x, 22+x), axis=1)
    return dict(tracks=xy[None, :, None], queries=np.zeros((1, 1, 3)),
                visibility=np.ones((1, 12, 1)))


def test_padded_startup_uses_real_frames():
    pair = correspondence((3, tracks(2)), 1, lambda k: (np.ones((80, 80)), None), sample)
    np.testing.assert_equal(pair.source, [[23., 23.]])
    np.testing.assert_equal(pair.target, [[24., 24.]])


@pytest.mark.parametrize("lag,n,first", [(0, 31, 0), (4, 44, 12), (16, 53, 0), (-14, 53, 0), (-4, 52, 12), (-6, 48, 0), (-2, 31, 0)])
def test_end_to_end_stream_order_and_tail(tmp_path, lag, n, first):
    t = np.arange(n)*.1
    imu = np.arange(-.01, t[-1]+.01, .005)
    f = tmp_path/"live.txt"
    sink = LivePackets(f, np.eye(4), np.eye(3), imu, np.zeros((len(imu), 3)),
                       np.zeros((len(imu), 3)), sample)
    callback = LiveCallback(sink, max(0, lag), t[first], anchor_lag=max(0, -lag))
    class SE3:
        def __init__(self, x):
            self.x = x
        def inv(self):
            return self
        def matrix(self):
            return self.x
    slam = SimpleNamespace(tlist=[], poses_=torch.eye(4).repeat(n, 1, 1), kf_stride=2)
    image = np.zeros((80, 80), np.uint8)
    for k in range(n):
        slam.n = k+1
        slam.tlist.append(t[k])
        slam.is_initialized = k >= 7
        if k >= 2 and k % 2 == 0 and k-2 >= callback.next:
            sink.precompute(k, (image, image, image))
        if k % 2 == 0:
            callback.save(k+1, **tracks(k))
        stats = callback.advance(k, slam, image, image, image, np.eye(4), SE3, k == n-1)
    assert stats["emitted"] == n-first
    assert stats["retained"] <= 22
    a = np.loadtxt(f)
    np.testing.assert_allclose(a[:, 0], t[first:])
    np.testing.assert_allclose(a[:, 1:4], 0.)
    assert np.all(a[:, 8] >= np.arange(first, n))
    assert np.all(a[:, 8] <= n-1)
    assert np.all(np.diff(a[:, 9]) >= 0)


def test_anchor_transfers_relative_pose_and_never_uses_future_motion():
    from .anchor_stream import Anchor
    from scipy.spatial.transform import Rotation
    original = np.r_[.4, 1, 0, 0, 0, 0, 0, 1]
    corrected = np.r_[.4, 2, 1, 3, Rotation.from_euler("z", 90, degrees=True).as_quat()]
    anchor = Anchor()
    anchor.update(original, corrected)
    next_row = original.copy()
    next_row[0] += .2
    next_row[1] += .5
    output = anchor.apply(np.stack([original, next_row]))
    np.testing.assert_allclose(output[0], corrected)
    np.testing.assert_allclose(output[1, 1:4], [2, 1.5, 3])
    with pytest.raises(ValueError):
        anchor.apply(np.array([original - .01]))
