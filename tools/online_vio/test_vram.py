import tempfile
import unittest
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import vram_bench
from vram_bench import compare_tracks, prepare_args
from vram_runtime import configure_encoder, configure_resolution, PhasePeaks


class TinyTracker(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fnet = torch.nn.Conv2d(3, 4, 3, padding=1)
        self.batches = []

    def forward(self, video, fmaps_chunk_size=200):
        result = []
        for frames in video.split(fmaps_chunk_size):
            self.batches.append(len(frames))
            result.append(self.fnet(frames))
        return torch.cat(result)


class EncoderTests(unittest.TestCase):
    def test_batching_keeps_frame_order_and_layout(self):
        model = TinyTracker().eval()
        video = torch.randn(11, 3, 9, 12)
        with torch.inference_mode():
            expected = model(video)
            model.batches.clear()
            configure_encoder(model, 4, True)
            actual = model(video)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(model.batches, [4, 4, 3])
        self.assertTrue(model.fnet.weight.is_contiguous(memory_format=torch.channels_last))

    def test_resolution_changes_predictor_and_motion_normalization(self):
        from types import SimpleNamespace
        core = SimpleNamespace(model_resolution=(384, 512))
        predictor = SimpleNamespace(interp_shape=(384, 512), model=core)
        configure_resolution(predictor, '384x288')
        self.assertEqual(predictor.interp_shape, (288, 384))
        self.assertEqual(core.model_resolution, (288, 384))

    def test_unsupported_tracker(self):
        with self.assertRaisesRegex(ValueError, 'fmaps_chunk_size'):
            configure_encoder(torch.nn.Identity(), 4, False)

    def test_warm_peak_can_be_smaller_than_cold(self):
        class Counter:
            allocated = 8192
            reserved = 9000

            def max_memory_allocated(self):
                return self.allocated

            def max_memory_reserved(self):
                return self.reserved

            def reset_peak_memory_stats(self):
                self.allocated = self.reserved = 100

        cuda = Counter()
        phases = PhasePeaks(cuda)
        phases.start_warm()
        cuda.allocated, cuda.reserved = 800, 9000
        result = phases.report()
        self.assertEqual(result['cold']['allocated_bytes'], 8192)
        self.assertEqual(result['warm']['allocated_bytes'], 800)
        self.assertEqual(phases.max_allocated(), 8192)


class BenchmarkTests(unittest.TestCase):
    def test_joint_and_control_profiles_isolate_inherited_gate_settings(self):
        inherited = {'VIO_ONLINE_LK_GATE_VISUAL': '1',
                     'VIO_ONLINE_NATIVE_LK_H5': '/wrong.h5',
                     'VIO_ONLINE_LK_POLICY': 'missing-birth'}
        with patch.dict(os.environ, inherited):
            control = vram_bench.profile_environment('chunk2', 40, None, 'all')
            depth = vram_bench.profile_environment('chunk2-lk25', 40, Path('/native.h5'), 'all')
            joint = vram_bench.profile_environment('chunk2-lk25-joint', 40, Path('/native.h5'), 'all')
        self.assertNotIn('VIO_ONLINE_NATIVE_LK_H5', control)
        self.assertEqual(control['VIO_ONLINE_LK_GATE_VISUAL'], '0')
        self.assertEqual(depth['VIO_ONLINE_LK_GATE_VISUAL'], '0')
        self.assertEqual(joint['VIO_ONLINE_LK_GATE_VISUAL'], '1')
        self.assertEqual(joint['VIO_ONLINE_NATIVE_LK_H5'], '/native.h5')
        self.assertEqual(joint['VIO_ONLINE_LK_POLICY'], 'all')
        depth['VIO_ONLINE_LK_GATE_VISUAL'] = '1'
        self.assertEqual(depth, joint)

    def test_archive_command_is_retargeted(self):
        cmd = ['python', '-u', '/archive/old.py', '--tracker', 'cotracker3',
               '--select', 'superpoint', '--out', '/old', '--max-frames', '40']
        new = prepare_args(cmd, Path('/new/run.py'), Path('/new/vo'), 80, True)
        self.assertEqual(new[:3], ['python', '-u', '/new/run.py'])
        self.assertEqual(new[new.index('--max-frames') + 1], '80')
        self.assertNotIn('/old', new)
        self.assertIn('--save-front-cache', new)

    def test_track_deltas_use_only_common_visible_measurements(self):
        with tempfile.TemporaryDirectory() as temp:
            ref, alt = (Path(temp) / p for p in ('ref', 'alt'))
            for folder, delta, mask in ((ref, 0, [1, 1, 0]), (alt, 2, [1, 0, 0])):
                folder.mkdir()
                np.savez(folder/'frame_00.npz', queries=np.zeros((1, 3, 3)),
                         tracks=np.full((1, 1, 3, 2), delta), visibility=np.array([[mask]]))
            result = compare_tracks(ref, alt)
            self.assertEqual(result['common_visible'], 1)
            self.assertEqual(result['visibility_flips'], 1)
            self.assertAlmostEqual(result['p95_shift_px'], np.sqrt(8))
            for folder in (ref, alt):
                np.savez(folder/'frame_10.npz', queries=np.zeros((1, 1, 3)),
                         tracks=np.zeros((1, 2, 1, 2)), visibility=np.ones((1, 2, 1)))
            segment = compare_tracks(ref, alt, (10, 12))
            self.assertEqual(segment['reference_visible'], 1)
            self.assertEqual(segment['reference_visibility_retained'], 1.0)
            self.assertEqual(segment['prediction_frames'], 1)
            self.assertEqual(result['reference_visibility_retained'], .5)
            (alt/'frame_00.npz').unlink()
            with self.assertRaisesRegex(ValueError, 'frame'):
                compare_tracks(ref, alt)
