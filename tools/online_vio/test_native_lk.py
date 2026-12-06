import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from native_lk import NativeLK


class NativeLKTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'native.h5'
        base = np.random.default_rng(41).integers(0, 256, (80, 100), dtype=np.uint8)
        self.images = [np.roll(base, i, axis=1) for i in range(7)]
        with h5py.File(self.path, 'w') as h:
            h['ovc/left/data'] = np.array(self.images)[..., None]
            h['ovc/ts'] = np.arange(7) * 40000
            h['ovc/left/calib/intrinsics'] = [90., 90., 50., 40.]
            h['ovc/left/calib/distortion_coeffs'] = np.zeros(4)
            h['ovc/left/calib/distortion_model'] = np.bytes_('radtan')
        self.intr = dict(fx=90., fy=90., cx=50., cy=40., width=100, height=80,
                         R_rect_cam0=np.eye(3))
        self.gate = NativeLK(self.path, [0, 120000000, 240000000], self.intr)
        self.addCleanup(self.gate.close)

    def test_bidirectional_same_seed_agreement_and_padding(self):
        xy = np.array([[40, 40], [60, 40], [50, 44]], np.float32)
        for i in range(3):
            self.gate.advance(i, self.images[3*i])
            self.gate.register(i, xy + [3*i, 0], [True, True, False])
        def check(src, dst):
            targets = xy + [3*dst, 0]
            targets[1, 1] += 2
            mask = np.array([True, True, True, False])
            target = np.vstack([targets, targets[0]])
            out = self.gate.filter_rows(np.full(4, src), np.full(4, dst),
                                        src*3 + np.array([0, 1, 2, 0]), target, mask)
            np.testing.assert_array_equal(out, [True, False, False, False])
            self.assertTrue(mask[:3].all())
        check(0, 2)
        check(2, 0)
        self.assertEqual(self.gate.stats['agreed'], 2)
        self.assertEqual(self.gate.stats['unavailable'], 2)

    def test_wrong_raster_and_unseen_target(self):
        self.gate.advance(0, self.images[0])
        self.gate.register(0, np.array([[40, 40]]), [True])
        with self.assertRaises(ValueError):
            self.gate.filter_rows(np.array([0]), np.array([1]), np.array([0]),
                                  np.array([[43, 40]]), np.array([True]))
        with self.assertRaises(ValueError):
            self.gate.advance(1, self.images[2])

    def test_dropped_native_frame_breaks_the_chain(self):
        self.gate.close()
        with h5py.File(self.path, 'r+') as raw:
            raw['ovc/ts'][2:] += 40000
        gate = NativeLK(self.path, [0, 160000000, 280000000], self.intr)
        self.addCleanup(gate.close)
        gate.advance(0, self.images[0])
        gate.register(0, [[40., 40.]], [True])
        for frame in (1, 2):
            gate.advance(frame, self.images[3*frame])
            result = gate.filter_rows(np.array([0]), np.array([frame]), np.array([0]),
                                      np.array([[40+3*frame, 40]]), np.array([True]))
            self.assertFalse(result[0])
        self.assertEqual(gate.stats['unavailable'], 2)

    def test_timestamp_match_required(self):
        with self.assertRaises(ValueError):
            NativeLK(self.path, [0, 120000001], self.intr)

    def prepare_visual_gate(self):
        xy = np.array([[40, 40], [60, 40], [50, 44]], np.float32)
        self.gate.advance(0, self.images[0])
        self.gate.register(0, xy, [True, True, False])
        self.gate.advance(1, self.images[3])

    def test_joint_gate_rejects_bad_association_even_with_tiny_positive_weight(self):
        import torch
        self.prepare_visual_gate()
        original = torch.tensor([[[.5, .9], [1e-8, 1e-8], [.2, .3]]], dtype=torch.float64)
        before = original.clone()
        output = self.gate.filter_visual_weights(
            original, torch.zeros(3, dtype=torch.long), torch.ones(3, dtype=torch.long),
            torch.arange(3), torch.tensor([[[43., 40.], [63., 42.], [53., 44.]]]))
        torch.testing.assert_close(output, torch.tensor([[[.5, .9], [0., 0.], [0., 0.]]], dtype=torch.float64), rtol=0, atol=0)
        torch.testing.assert_close(original, before, rtol=0, atol=0)
        self.assertEqual(self.gate.stats['agreed'], 0)
        self.assertEqual(self.gate.visual_stats['agreed'], 1)
        self.assertEqual(self.gate.visual_stats['disagreed'], 1)
        self.assertEqual(self.gate.visual_stats['unavailable'], 1)

    def test_joint_gate_preserves_partial_axis_weights_and_zeros_nonfinite_rows(self):
        import torch
        self.prepare_visual_gate()
        weights = torch.tensor([[[.5, 0.], [float('nan'), .9], [float('inf'), .3]]])
        output = self.gate.filter_visual_weights(
            weights, torch.zeros(3, dtype=torch.long), torch.ones(3, dtype=torch.long),
            torch.arange(3), torch.tensor([[[43., 40.], [63., 40.], [53., 44.]]]))
        torch.testing.assert_close(output, torch.tensor([[[.5, 0.], [0., 0.], [0., 0.]]]), rtol=0, atol=0)
        self.assertTrue(torch.isfinite(output).all())

    def test_joint_gate_rejects_future_target(self):
        import torch
        self.prepare_visual_gate()
        with self.assertRaisesRegex(ValueError, 'timeline'):
            self.gate.filter_visual_weights(torch.ones(1, 1, 2), torch.tensor([0]),
                torch.tensor([2]), torch.tensor([0]), torch.tensor([[[46., 40.]]]))

    def test_joint_gate_prefix_is_unchanged_when_later_frames_arrive(self):
        import torch
        self.prepare_visual_gate()
        args = (torch.ones(1, 1, 2), torch.tensor([0]), torch.tensor([1]),
                torch.tensor([0]), torch.tensor([[[43., 40.]]]))
        first = self.gate.filter_visual_weights(*args)
        self.gate.advance(2, self.images[6])
        second = self.gate.filter_visual_weights(*args)
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_nonfinite_target_fails_before_zero_weight_can_multiply_nan(self):
        import torch
        self.prepare_visual_gate()
        for value in (float('nan'), float('inf')):
            targets = torch.tensor([[[value, 40.]]])
            with self.assertRaisesRegex(ValueError, 'Nonfinite BA targets'):
                self.gate.filter_visual_weights(torch.zeros(1, 1, 2),
                    torch.tensor([0]), torch.tensor([1]), torch.tensor([0]), targets)
