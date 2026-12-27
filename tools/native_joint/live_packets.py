"""Feed the CPU estimator directly from RGB-D frames and CT3 prediction packets."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .native_translation import NativeTranslation
from .packet_scale import packet_observer
from .short_window import Pair
from .streaming import PoseStream, StreamTuning


def correspondence(packet, k, depth, sample_maps):
    """Two-frame visual fit only. Gyro is integrated separately by PoseStream."""
    fid, data = packet
    last = fid-1
    tracks = data["tracks"][0]
    # The initial window is padded on the right, never on the left.
    start = max(0, fid-len(tracks))
    if k < start or k+1 > last:
        raise ValueError("Missing tracker transition")
    i = k-start
    u, v = tracks[i:i+2]
    h, w = depth(k)[0].shape
    active = np.all(data["visibility"][0, i:i+2] > .5, axis=0)
    for xy in (u, v):
        active &= (np.isfinite(xy).all(1) & (xy >= 20).all(1) &
                   (xy < [w-20, h-20]).all(1))

    def anchors(frame, p):
        rho, prec, valid = sample_maps(*depth(frame), p)
        idx = np.flatnonzero(active & valid)
        if len(idx):
            cells = np.floor(p[idx]/16).astype(int)
            cell = cells[:, 1]*((w+15)//16)+cells[:, 0]
            age = np.abs(data["queries"][0, idx, 0]-(frame-start))
            ordered = np.lexsort((idx, age, cell))
            keep = np.r_[True, np.diff(cell[ordered]) != 0]
            idx = idx[ordered[keep]]
        return rho, prec, idx

    rho, prec, idx = anchors(k, u)
    reverse = False
    if len(idx) < 6:
        other = anchors(k+1, v)
        if len(other[2]) > len(idx):
            reverse = True
            rho, prec, idx = other
            u, v = v, u
    return Pair(u[idx].astype(float), v[idx].astype(float), rho[idx], prec[idx],
                np.empty((0, 3)), np.empty(0), 0., reverse)


class LivePackets:
    """Single CPU consumer. Maintain only the active images and tracker packets."""

    def __init__(self, path, T, K, stamps, rates, force, sample_maps, *, tuning=StreamTuning()):
        self.T, self.K, self.sample_maps = T, K, sample_maps
        self.stream = PoseStream(T, K, stamps, rates, force, tuning=tuning)
        self.file = Path(path).open("x", buffering=1)
        self.frames, self.tracks = {}, {}
        self.observe = packet_observer(self.image, self.depth, sample_maps)
        self.preview = None
        self.offset = np.zeros(3)
        self.prev = None
        self.observations = {}
        self.anchor = None
        self.pending = deque()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.processed = self.emitted = self.head_count = 0
        self.max_retained = self.splits = 0

    def depth(self, i):
        return self.frames[i][1:]

    def image(self, i):
        return self.frames[i][0]

    def _emit(self, rows, available):
        for row in rows:
            if not np.isfinite(row).all():
                raise FloatingPointError("Non-finite online estimate")
            message = " ".join(f"{value:.17g}" for value in row)
            self.file.write(f"{message} {available} {time.perf_counter():.9f}\n")
            self.emitted += 1
            if self.preview is not None:
                self.preview.publish(row, self.stream.course.bias)

    def _advance(self, k, native, available):
        projected = native.copy()
        if self.prev is not None:
            if k != self.prev[0]+1:
                raise ValueError("Missing native frame")
            packet = self.tracks.pop(k-1, None)
            if packet is not None:
                pair = correspondence(packet, k-1, self.depth, self.sample_maps)
                # fit_groups never applies a split with fewer than 12 anchors.
                if len(pair.rho) >= 12:
                    fit = NativeTranslation(np.stack((self.prev[1], native)), self.T)
                    fit.observe(self.prev[1][0], native[0], pair, self.K,
                                *self.image(k).shape[::-1])
                    self.offset += fit.offsets[-1]
                    self.splits += fit.splits
            elif k != available:
                raise ValueError("Internal tracker gap")
        self.prev = k, native
        projected[1:4] += self.offset
        def observe():
            if k-2 in self.observations:
                return self.observations.pop(k-2)
            return self.observe(k-2)

        extra = {}
        if self.stream.motion is not None and self.stream.motion.filter is not None:
            extra["rho"] = self.depth(k)[0]
        result = self.stream.push(native, projected, self.image(k), observe, **extra)
        if self.anchor is None:
            self._emit(result, available)
        elif result:
            self.anchor.update(native, result[-1])
        self.processed += 1

    def _process(self, k, frame, packet, start, poses, current):
        self.frames[k] = frame
        if packet is not None:
            if packet[0] != k+1:
                raise ValueError("Wrong tracker timestamp")
            if k:
                self.tracks[k-2] = self.tracks[k-1] = packet
        for i, pose in enumerate(poses, start):
            self._advance(i, pose, k)
        if self.anchor is not None:
            self.head_count += len(current)
            self._emit(self.anchor.apply(current), k)
        floor = self.prev[0]-1 if self.prev is not None else k-20
        for cache in (self.tracks, self.frames, self.observations):
            while cache and next(iter(cache)) < floor:
                del cache[next(iter(cache))]
        self.max_retained = max(self.max_retained, len(self.frames))

    def _precompute(self, k, frame):
        # Runs in the same FIFO worker as _process. No concurrent cache writes.
        self.frames[k] = frame
        self.observations[k-2] = self.observe(k-2)

    def precompute(self, k, frame):
        if len(self.pending) >= 4:
            self.pending.popleft().result()
        self.pending.append(self.pool.submit(self._precompute, k, frame))

    def submit(self, k, frame, packet, start, poses, current=()):
        if len(self.pending) >= 3:
            self.pending.popleft().result()
        self.pending.append(self.pool.submit(self._process, k, frame, packet, start, poses, current))

    def close(self, last):
        try:
            self.pool.shutdown(wait=True)
            for future in self.pending:
                future.result()
            if self.anchor is None:
                self._emit(self.stream.flush(), last)
            else:
                self.stream.flush()
            expected = self.processed if self.anchor is None else self.head_count
            if self.emitted != expected or not self.emitted:
                raise ValueError("Missing output from live estimator")
            return dict(emitted=self.emitted, splits=self.splits,
                        retained=self.max_retained, updates=self.stream.course.count)
        finally:
            self.file.close()


class LiveCallback:
    """Adapter for LEAP's serialized two-frame schedule and IMU pose convention."""

    def __init__(self, consumer, lag=0, start_time=-np.inf, first_estimate=False,
                 anchor_lag=0):
        if anchor_lag:
            if lag or first_estimate:
                raise ValueError("Choose only one publication mode")
            from .anchor_stream import Anchor
            consumer.anchor = Anchor()
            lag = anchor_lag
        self.anchor_lag = anchor_lag
        self.head = 0
        if type(lag) is not int or lag < 0 or lag % 2 or lag > 16:
            raise ValueError("Expected an even lag of at most 16 frames")
        self.consumer, self.lag, self.start_time = consumer, lag, start_time
        if first_estimate and lag:
            raise ValueError("First-estimate mode requires zero additional lag")
        self.first_estimate, self.saved = first_estimate, None
        self.packet = None
        self.next = 0

    def save(self, frame, **arrays):
        if self.packet is not None:
            raise ValueError("Unconsumed predictions")
        self.packet = (frame, arrays)

    def advance(self, k, slam, image, rho, precision, T_rect_imu, SE3, last):
        if (slam.n != k+1 or slam.kf_stride != 2 or image.ndim != 2
                or (self.packet is not None) != (k % 2 == 0)):
            raise ValueError("Expected consecutive grayscale frames and one packet per two frames")
        while self.next <= k and slam.tlist[self.next] < self.start_time:
            self.next += 1
        while self.head <= k and slam.tlist[self.head] < self.start_time:
            self.head += 1
        end = self.next
        if slam.is_initialized and (last or k % 2 == 0):
            end = max(self.next, k+1 if last and not self.anchor_lag else k+1-self.lag)
        if self.anchor_lag:
            # At initialization the first output may span more frames than the
            # requested delay. Only apply an anchor no later than its first row.
            end = min(end, self.head+1)
        # Match the per-exposure native protocol. The odd frame has a motion
        # prediction, which BA would otherwise revise when the pair closes.
        if self.first_estimate and k % 2 and k >= self.next and not last and slam.is_initialized:
            self.saved = (k, slam.poses_[k].clone())
        poses = ()
        if end > self.next:
            window = slam.poses_[self.next:end]
            if self.saved is not None:
                saved_k, prediction = self.saved
                if not self.next <= saved_k < end:
                    raise ValueError("Stale provisional pose")
                window = window.clone()
                window[saved_k-self.next] = prediction
                self.saved = None
            G = SE3(window).inv().matrix().detach().cpu().numpy() @ T_rect_imu
            poses = np.column_stack((slam.tlist[self.next:end], G[:, :3, 3],
                                     Rotation.from_matrix(G[:, :3, :3]).as_quat()))
        current = ()
        if self.anchor_lag and slam.is_initialized and self.head <= k and (last or k % 2 == 0):
            raw = slam.poses_[self.head:k+1]
            G = SE3(raw).inv().matrix().detach().cpu().numpy() @ T_rect_imu
            current = np.column_stack((slam.tlist[self.head:k+1], G[:, :3, 3],
                                       Rotation.from_matrix(G[:, :3, :3]).as_quat()))
            self.head = k+1
        self.consumer.submit(k, (image, rho, precision), self.packet, self.next, poses, current)
        self.packet = None
        self.next = end
        if last:
            return self.consumer.close(k)
