import numpy as np
import pytest
from .stereo_input import matcher, metric_depth


def test_metric_depth_respects_units_and_provider_gates():
    disparities = np.array([[-16, 0, 8, 16, 32, 1920, 2032]], np.int16)
    depth = metric_depth(disparities, 32)
    assert np.isnan(depth[0, :3]).all()
    np.testing.assert_allclose(depth[0, 3:], [32, 16, 32/120, 32/127])
    fomo = metric_depth(disparities, 32, fomo=True)
    np.testing.assert_allclose(fomo[0, 3:5], [32, 16])
    assert np.isnan(fomo[0, [0, 1, 2, 5, 6]]).all()


def test_stereo_rejects_an_unknown_block_size():
    cfg = dict(ndisp=64, blockSize=5, P1=200, P2=800, uniquenessRatio=10,
               speckleWindowSize=100, speckleRange=2, min_valid_disparity=.5)
    assert matcher(cfg).getNumDisparities() == 64
    with pytest.raises(ValueError):
        matcher(dict(cfg, blockSize=3))


def test_stereo_recomputes_real_pair_before_calibration(tmp_path, monkeypatch):
    """Eight pixels of disparity at fB = 32 should give metric Z = 4 m."""
    import sys
    from types import SimpleNamespace
    import cv2
    from .stereo_input import StereoReader

    class RGBDSequence:
        def _record(self, stamp, image):
            assert (stamp, image) == (120, "left.png")

        def load(self, stamp, image):
            raise AssertionError("This test has no cached depth")

    class OnlineDepthSequence(RGBDSequence):
        def load(self, stamp, image):
            rho, precision = super().load(stamp, image)
            return rho+1.5/self.noise["stereo_fb"], precision

    def inverse(depth, **kwargs):
        return 1/depth, np.ones_like(depth)

    monkeypatch.setitem(sys.modules, "rgbd_inputs", SimpleNamespace(RGBDSequence=RGBDSequence))
    monkeypatch.setitem(sys.modules, "registered_depth", SimpleNamespace(inverse_depth_prior=inverse))
    left = np.random.default_rng(42).integers(0, 256, (96, 256), dtype=np.uint8)
    pairs = tmp_path/"data"
    pairs.mkdir()
    assert cv2.imwrite(str(pairs/"right.png"), np.roll(left, -8, axis=1))
    (tmp_path/"data.csv").write_text("#timestamp,filename\n120,right.png\n")
    cfg = dict(ndisp=64, blockSize=5, P1=200, P2=800, uniquenessRatio=10,
               speckleWindowSize=100, speckleRange=2, min_valid_disparity=.5)
    for cls, shift in [(RGBDSequence, 0), (OnlineDepthSequence, 1.5)]:
        src = cls()
        src.noise, src.shape, src.max_precision = dict(stereo_fb=32.), left.shape, 2.
        src.manifest = dict(source=dict(fb=32., sgbm=cfg))
        reader = StereoReader(src, pairs)
        rho, precision = reader.load(120, "left.png", left)
        assert np.median(rho[12:-12, 88:-16]) == pytest.approx((8+shift)/32)
        assert np.median(precision[12:-12, 88:-16]) == 1.
        assert reader.calls == 1
        assert reader.worker.left is None
        with pytest.raises(ValueError):
            reader.load(120, "left.png", left[:-1])
        assert reader.worker.left is None
    (tmp_path/"data.csv").write_text("120,right.png\n120,other.png\n")
    with pytest.raises(ValueError):
        StereoReader(src, pairs)


@pytest.mark.parametrize("length,prefetch", [(1, 2), (9, 1), (10, 2), (11, 2)])
def test_stereo_buffer_never_reads_before_receiving_the_stamp(length, prefetch):
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    from threading import Semaphore, Event
    from .online_runtime import Session

    gate, started = Semaphore(0), Event()
    frames = []
    stamps = np.arange(length)*.1

    class Clock:
        def receive(self, t):
            started.set()
            assert gate.acquire(timeout=3)
            return 500+t

    def load(k):
        frames.append(k)
        return k

    session = Session.__new__(Session)
    session.pace, session.clock, session.stereo = False, Clock(), object()
    session.futures, session.times, session.stereo_prefetch = deque(), [], prefetch
    with ThreadPoolExecutor(1) as pool:
        session.start(stamps, load, pool)
        assert started.wait(timeout=2) and not frames
        for k in range(length):
            gate.release()
            assert session.frame(k) == k
            assert frames == list(range(k+1))
            assert len(session.futures) == min(prefetch, length-k-1)
    np.testing.assert_array_equal(np.array(session.times)[:, 0], stamps)
    np.testing.assert_array_equal(np.array(session.times)[:, 1], 500+stamps)
