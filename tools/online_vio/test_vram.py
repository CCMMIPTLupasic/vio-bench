import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from vram_bench import compare_tracks, prepare_args
from vram_runtime import configure_encoder, PhasePeaks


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
            (alt/'frame_00.npz').unlink()
            with self.assertRaisesRegex(ValueError, 'frame'):
                compare_tracks(ref, alt)
