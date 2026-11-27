import unittest
from unittest.mock import patch

import numpy as np

from online_depth import M3ED, ROSARIO, ROSARIO_RIGHT_FROM_LEFT, OnlineDepthSequence
from rgbd_inputs import RGBDSequence
from stereo_ray_calibration import RayCalibration


K = np.array([[348.486067, 0, 335.5], [0, 348.486067, 187.5], [0, 0, 1]])
FB = 41.4640317848221


def sequence(manifest, *, cap=1e6, model='disparity'):
    def init(obj):
        obj.identity = {'manifest_sha256': manifest}
        obj.intrinsics = dict(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2])
        obj.shape = (6, 12)
        obj.max_precision = cap
        obj.noise = dict(stereo_fb=63.45581447888104 if manifest == M3ED else FB,
                         sigma_disp_px=.5, z_min=.3, z_max=30., noise_model=model)
    with patch.object(RGBDSequence, '__init__', init):
        return OnlineDepthSequence()


def load(sequence, rho, precision):
    with patch.object(RGBDSequence, 'load', return_value=(rho.copy(), precision.copy())):
        return sequence.load(0, 'frame')


class OnlineDepthTests(unittest.TestCase):
    def test_offset_preserves_mask_and_precision(self):
        seq = sequence(M3ED)
        fb = seq.noise['stereo_fb']
        rho = np.array([[0, 3/fb, 1/.301]], np.float32)
        precision = np.array([[0, 200, 200]], np.float32)
        actual, weights = load(seq, rho, precision)
        np.testing.assert_allclose(actual, [[0, 4.5/fb, 0]])
        np.testing.assert_array_equal(weights, [[0, 200, 0]])

    def test_rosario_matches_archived_reprojection_and_derivative(self):
        transform = np.vstack([ROSARIO_RIGHT_FROM_LEFT, [0, 0, 0, 1]])
        reference = RayCalibration(dict(schema=1, reference='unchanged_left_rectified_pixels',
                                        K=K, T_right_from_left=transform, raw_fB=FB))
        seq = sequence(ROSARIO)
        v, u = np.indices(seq.shape)
        xy = np.column_stack([u.ravel(), v.ravel()])
        raw = np.linspace(.04, .8, u.size, dtype=np.float32)
        mask = (u.ravel() % 5 != 0)
        expected, ok, ratio, _ = reference.apply(xy, raw, mask)
        ok &= (expected > 1/30) & (expected < 1/.3)
        base_weight = (FB/.5)**2
        for cap in (1e6, 1000):
            seq = sequence(ROSARIO, cap=cap)
            actual, weights = load(seq, np.where(mask, raw, 0).reshape(seq.shape),
                                   (mask * min(base_weight, cap)).reshape(seq.shape))
            np.testing.assert_allclose(actual.ravel(), np.where(ok, expected, 0), rtol=1e-6)
            np.testing.assert_allclose(weights.ravel(), np.where(ok, np.minimum(cap, base_weight*ratio), 0), rtol=1e-6)

    def test_other_manifest_keeps_original_inputs(self):
        seq = sequence('unrecognized', model='linear')
        self.assertNotIn('depth_geometry', seq.identity)
        rho, weights = load(seq, np.array([[.25]], np.float32), np.array([[100]], np.float32))
        self.assertEqual(rho.item(), .25)
        self.assertEqual(weights.item(), 100)

    def test_wrong_noise_model_for_calibrated_inputs(self):
        with self.assertRaisesRegex(ValueError, 'disparity noise'):
            sequence(ROSARIO, model='linear')
