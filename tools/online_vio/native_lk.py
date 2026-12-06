"""Verify repeated M3ED depth samples on the rectified left camera pixel grid."""
from collections import OrderedDict
from functools import lru_cache

import cv2
import h5py
import numpy as np


def camera_matrix(fx, fy, cx, cy):
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)


class NativeLK:
    def __init__(self, filename, graph_stamps_ns, intrinsics):
        self.file = h5py.File(filename, 'r')
        try:
            self.raw = self.file['ovc/left/data']
            self.stamps = np.asarray(self.file['ovc/ts'], dtype=np.int64) * 1000
            graph = np.asarray(graph_stamps_ns, dtype=np.int64)
            self.indices = np.searchsorted(self.stamps, graph)
            if (self.stamps.shape != (len(self.raw),) or not len(graph)
                    or np.any(np.diff(self.stamps) <= 0) or np.any(np.diff(graph) <= 0)
                    or np.any(self.indices == len(self.stamps))
                    or not np.array_equal(self.stamps[self.indices], graph)):
                raise ValueError('Graph timestamps must match native M3ED left frames exactly')
            cal = self.file['ovc/left/calib']
            model = cal['distortion_model'][()].decode()
            builders = {'radtan': cv2.initUndistortRectifyMap,
                        'equidistant': cv2.fisheye.initUndistortRectifyMap}
            i = intrinsics
            self.maps = builders[model](camera_matrix(*cal['intrinsics'][:]),
                                        cal['distortion_coeffs'][:], np.asarray(i['R_rect_cam0']),
                                        camera_matrix(i['fx'], i['fy'], i['cx'], i['cy']),
                                        (i['width'], i['height']), cv2.CV_16SC2)
        except Exception:
            self.file.close()
            raise
        self.current = -1
        self.seeds = {}
        self.image = lru_cache(maxsize=64)(self._image)
        self.endpoints = OrderedDict()
        self.stats = dict(agreed=0, disagreed=0, unavailable=0, native_pair_calls=0)
        self.visual_stats = dict(agreed=0, disagreed=0, unavailable=0, calls=0)

    def close(self):
        self.image.cache_clear()
        self.endpoints.clear()
        self.seeds.clear()
        self.file.close()

    def _image(self, index):
        raw = self.raw[index]
        if raw.ndim == 3 and raw.shape[2] == 1:
            raw = raw[..., 0]
        if raw.ndim != 2 or raw.dtype != np.uint8:
            raise ValueError('Expected native 8-bit monochrome M3ED OVC images')
        return cv2.remap(raw, *self.maps, cv2.INTER_LINEAR)

    def advance(self, frame, graph_image):
        if frame != self.current + 1:
            raise ValueError('Discontinuous graph frame sequence')
        if graph_image.ndim == 3:
            graph_image = cv2.cvtColor(graph_image, cv2.COLOR_BGR2GRAY)
        if not np.array_equal(graph_image, self.image(self.indices[frame])):
            raise ValueError(f'Native and graph left image differ after rectification at frame {frame}')
        self.current = frame

    def register(self, frame, xy, valid):
        if frame != self.current or frame in self.seeds:
            raise ValueError('SuperPoint seed frame differs from the current camera frame')
        points = np.array(xy, dtype=np.float32, copy=True)
        points[~np.asarray(valid, dtype=bool)] = np.nan
        self.seeds[frame] = points

    def _step(self, previous, current, points):
        result = np.full_like(points, np.nan)
        live = np.flatnonzero(np.isfinite(points).all(axis=1))
        if not len(live) or abs(self.stamps[current] - self.stamps[previous]) > 60000000:
            return result
        src, dst = self.image(previous), self.image(current)
        p = points[live, None]
        opts = dict(winSize=(17, 17), maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .005))
        q, ok, _ = cv2.calcOpticalFlowPyrLK(src, dst, p, None, **opts)
        ids = np.flatnonzero(ok.ravel().astype(bool) & np.isfinite(q[:, 0]).all(axis=1))
        self.stats['native_pair_calls'] += 1
        if len(ids):
            q = q[ids]
            rev, back, _ = cv2.calcOpticalFlowPyrLK(dst, src, q, None, **opts)
            h, w = dst.shape
            x, y = q[:, 0].T
            good = (back.ravel().astype(bool) & (np.linalg.norm((rev-p[ids])[:, 0], axis=1) < .35)
                    & (x > 12) & (x < w-13) & (y > 12) & (y < h-13))
            result[live[ids[good]]] = q[good, 0]
        return result

    def _endpoint(self, src, dst):
        step = 1 if dst >= src else -1
        start = dst
        while start != src and (src, start) not in self.endpoints:
            start -= step
        if start == src:
            points = self.seeds[src]
        else:
            points = self.endpoints[src, start]
            self.endpoints.move_to_end((src, start))
        for frame in range(start+step, dst+step, step):
            first, last = self.indices[[frame-step, frame]]
            for index in range(first+step, last+step, step):
                points = self._step(index-step, index, points)
            self.endpoints[src, frame] = points
            if len(self.endpoints) > 1024:
                self.endpoints.popitem(last=False)
        return points

    def filter_rows(self, src, dst, point, xy, candidate, *, statistics=None):
        statistics = self.stats if statistics is None else statistics
        accepted = candidate.copy()
        rows = np.flatnonzero(candidate)
        if not len(rows):
            return accepted
        if np.any(dst[rows] > self.current) or np.any(dst[rows] < 0):
            raise ValueError('LK requested a target outside the observed timeline')
        # BA may interleave points from many different query frames.
        rows = rows[np.lexsort((dst[rows], src[rows]))]
        splits = np.flatnonzero((np.diff(src[rows]) != 0) | (np.diff(dst[rows]) != 0)) + 1
        for group in np.split(rows, splits):
            source, target = int(src[group[0]]), int(dst[group[0]])
            if source not in self.seeds:
                raise ValueError(f'Missing SuperPoint seeds at graph frame {source}')
            count = len(self.seeds[source])
            slots = point[group] - source*count
            if np.any(slots < 0) or np.any(slots >= count):
                raise ValueError('BA point id does not belong to its source frame')
            lk = self._endpoint(source, target)[slots]
            available = np.isfinite(lk).all(axis=1)
            agree = available & (np.linalg.norm(xy[group] - lk, axis=1) <= 1.)
            accepted[group] = agree
            statistics['agreed'] += int(agree.sum())
            statistics['disagreed'] += int((available & ~agree).sum())
            statistics['unavailable'] += int((~available).sum())
        return accepted


    def filter_visual_weights(self, weights, ii, jj, kk, targets):
        """Reject associations before visual BA; depth sees the same zero rows.

        Do not rescale accepted confidences or mutate the caller's audit tensor.
        A rejected nonfinite value must become zero, rather than zero times NaN.
        """
        import torch
        if (weights.ndim != 3 or weights.shape[0] != 1 or weights.shape[-1] != 2
                or targets.shape != weights.shape
                or any(index.ndim != 1 or len(index) != weights.shape[1]
                       for index in (ii, jj, kk))):
            raise ValueError('Expected batch-one Nx2 visual weights and matching BA edges')
        cpu = lambda x: x.detach().cpu().numpy()
        w = cpu(weights.float())[0]
        xy = cpu(targets.float())[0]
        # BA forms residuals before multiplying them by weights. A zero weight
        # cannot neutralize NaN coordinates (0 * NaN is still NaN).
        if not np.isfinite(xy).all():
            raise ValueError('Nonfinite BA targets cannot be excluded by zero weights')
        active = (np.isfinite(w).all(1) & (w >= 0).all(1)
                  & (w > 0).any(1))
        accepted = self.filter_rows(cpu(ii), cpu(jj), cpu(kk), xy, active,
                                    statistics=self.visual_stats)
        self.visual_stats['calls'] += 1
        mask = torch.as_tensor(accepted, device=weights.device)[None, :, None]
        return torch.where(mask, weights, torch.zeros_like(weights))


def attach(slam, filename, graph_stamps, intrinsics, *, gate_visual=False):
    gate = NativeLK(filename, graph_stamps, intrinsics)
    generate_patches = slam.generate_patches

    def generate_with_lk_seeds(image):
        patches, colors = generate_patches(image)
        middle = patches.shape[-1] // 2
        xy = patches[0, :, :2, middle, middle].detach().cpu().numpy()
        valid = slam.frontend_query_valid[slam.n].detach().cpu().numpy()
        gate.register(int(slam.n), xy, valid)
        return patches, colors

    slam.generate_patches = generate_with_lk_seeds
    slam.tracked_depth.native_lk = gate
    slam.tracked_depth.summary['native_lk_ba_row_counts'] = gate.stats
    if gate_visual:
        slam.tracked_depth.summary['native_lk_visual_row_counts'] = gate.visual_stats
    return gate
