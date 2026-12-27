"""Recompute the registered metric depth from synchronized rectified stereo."""
import csv
from pathlib import Path
from threading import local, Lock
import time

import cv2
import numpy as np


def matcher(settings):
    """Pinned SGBM parameters for the rectified benchmark cameras."""
    params = dict(settings)
    if params == dict(minDisparity=0, numDisparities=128, blockSize=5, P1=200, P2=800,
                      uniquenessRatio=10, speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1):
        return cv2.StereoSGBM_create(**params)
    levels = int(params.pop("ndisp"))
    threshold = params.pop("min_valid_disparity")
    if (levels not in (64, 128) or threshold != .5 or
            params != dict(blockSize=5, P1=200, P2=800, uniquenessRatio=10,
                           speckleWindowSize=100, speckleRange=2)):
        raise ValueError("Unrecognized SGBM calibration")
    return cv2.StereoSGBM_create(minDisparity=0, numDisparities=levels, **params,
                                 mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def metric_depth(disparity, fb, *, fomo=False):
    d = disparity.astype(np.float32)/16.
    valid = (d > 0) & (d < 127) if fomo else d > .5
    depth = np.full(d.shape, np.nan, np.float32)
    depth[valid] = fb/d[valid]
    if fomo:
        depth[(depth < .3) | (depth > 40)] = np.nan
    return depth


class StereoReader:
    """Replace only the uncorrected prior. Preserve the existing camera-specific rays."""

    def __init__(self, base, right):
        self.right = Path(right).resolve(strict=True)
        self.files = {}
        with (self.right.parent/"data.csv").open() as stream:
            for stamp, name in csv.reader(line for line in stream if line.strip()
                                          and not line.startswith("#")):
                if int(stamp) in self.files or Path(name).name != name or name in ("", ".", ".."):
                    raise ValueError("Invalid right image index")
                self.files[int(stamp)] = name
        source = base.manifest["source"]
        self.fb = float(source["fb"])
        if self.fb <= 0 or not np.isclose(self.fb, base.noise["stereo_fb"]):
            raise ValueError("Inconsistent focal length times baseline")
        self.settings = source["sgbm"]
        self.fomo = "public_source" in source and "numDisparities" in self.settings
        self.worker = local()
        self.lock = Lock()
        self.calls, self.seconds = 0, 0.
        self.provider = self._provider(base)

    def _provider(self, base):
        # The calibrated subclass calls super().load before rectified ray or
        # disparity correction. Insert a per-stream provider at that seam.
        from rgbd_inputs import RGBDSequence
        reader = self

        class FromPair(RGBDSequence):
            def load(self, timestamp_ns, image):
                return reader._prior(self, timestamp_ns, image)

        if type(base) is RGBDSequence:
            cls = FromPair
        elif type(base).__bases__ == (RGBDSequence,) and type(base).__name__ == "OnlineDepthSequence":
            class Calibrated(type(base), FromPair):
                pass
            cls = Calibrated
        else:
            raise ValueError("Unsupported registered-depth provider")
        instance = cls.__new__(cls)
        instance.__dict__.update(vars(base))
        return instance

    def load(self, stamp, name, left=None):
        self.worker.left = left
        try:
            return self.provider.load(stamp, name)
        finally:
            self.worker.left = None

    def _prior(self, base, stamp, name):
        from registered_depth import inverse_depth_prior
        base._record(stamp, name)
        left = self.worker.left
        if left is None:
            left = cv2.imread(str(base.root/"mav0/cam0/data"/name), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(self.right/self.files[stamp]), cv2.IMREAD_GRAYSCALE)
        if left is None or right is None or left.shape != base.shape or left.shape != right.shape:
            raise ValueError(f"Missing or incompatible rectified pair at {stamp}")
        if not hasattr(self.worker, "matcher"):
            self.worker.matcher = matcher(self.settings)
        start = time.perf_counter()
        depth = metric_depth(self.worker.matcher.compute(left, right), self.fb, fomo=self.fomo)
        elapsed = time.perf_counter()-start
        with self.lock:
            self.calls += 1
            self.seconds += elapsed
        rho, precision = inverse_depth_prior(depth, **base.noise, max_precision=base.max_precision)
        valid = np.isfinite(rho) & (rho > 0) & np.isfinite(precision) & (precision > 0)
        rho[~valid] = precision[~valid] = 0
        np.minimum(precision, base.max_precision, out=precision)
        return rho, precision
