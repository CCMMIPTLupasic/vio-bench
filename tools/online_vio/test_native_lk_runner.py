"""Integration against the same base leap_stereo.py used to generate the GPU runner."""
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import temporal_depth

from make_source import make


class RunnerTest(unittest.TestCase):
    def test_generated_gate_only_changes_repeated_depth_weights(self):
        base = Path(temporal_depth.__file__).with_name('leap_stereo.py')
        with tempfile.TemporaryDirectory() as tmp:
            runner = Path(tmp)/'leap_online.py'
            for policy, expected in [('all', [0., 0.]), ('missing-birth', [1., 0.])]:
                env = {'VIO_ONLINE_NATIVE_LK_H5': '/data/native.h5', 'VIO_ONLINE_LK_POLICY': policy}
                with patch.dict(os.environ, env):
                    build = make(base, runner, 'case.json')
                compile(runner.read_text(), str(runner), 'exec')
                self.assertEqual(build['native_lk']['policy'], policy)
                module = runner.with_name('temporal_depth_native_lk.py')
                spec = importlib.util.spec_from_file_location('generated_depth', module)
                depth = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(depth)
                sample = np.ones((12, 12))
                tested = depth.TrackedDepth(lambda frame: (sample, sample))
                class RejectAll:
                    def filter_rows(self, src, dst, point, xy, mask):
                        self.candidates = mask.copy()
                        return np.zeros_like(mask)
                tested.native_lk = RejectAll()
                poses = torch.eye(4).repeat(1, 2, 1, 1)
                patches = torch.ones(1, 2, 3, 1, 1)
                visual_weights = torch.ones(1, 2, 2, 1)
                _, _, _, _, weights = tested.rows(
                    poses, patches, torch.ones(1, 2, 4), torch.ones(1, 2, 2),
                    visual_weights, torch.tensor([0, 0]), torch.tensor([1, 1]),
                    torch.tensor([0, 1]), frame=1, birth_weights=torch.tensor([1., 0.]))
                self.assertEqual(weights.flatten().tolist(), expected)
                self.assertEqual(tested.native_lk.candidates.tolist(), [policy == 'all', True])
                self.assertTrue((visual_weights == 1).all())
            with patch.dict(os.environ, {'VIO_ONLINE_NATIVE_LK_H5': ''}):
                build = make(base, runner, 'case.json')
            self.assertIsNone(build['native_lk'])
            self.assertNotIn('native_lk', runner.read_text())

    def test_drop_missing_birth_without_lk(self):
        base = Path(temporal_depth.__file__).with_name('leap_stereo.py')
        with tempfile.TemporaryDirectory() as tmp:
            runner = Path(tmp)/'leap_online.py'
            with patch.dict(os.environ, {'VIO_ONLINE_DROP_MISSING_BIRTH': '1', 'VIO_ONLINE_NATIVE_LK_H5': ''}):
                build = make(base, runner, 'case.json')
            compile(runner.read_text(), str(runner), 'exec')
            self.assertNotIn('from native_lk', runner.read_text())
            self.assertIsNone(build['native_lk'])
            self.assertTrue(build['drop_missing_birth'])
            module = runner.with_name('temporal_depth_birth_only.py')
            spec = importlib.util.spec_from_file_location('birth_only', module)
            depth = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(depth)
            maps = np.ones((12, 12))
            tested = depth.TrackedDepth(lambda frame: (maps, maps))
            raw = temporal_depth.TrackedDepth(lambda frame: (maps, maps))
            vis = torch.ones(1, 3, 2, 1)
            args = (torch.eye(4).repeat(1, 2, 1, 1), torch.ones(1, 3, 3, 1, 1),
                    torch.ones(1, 2, 4), torch.ones(1, 3, 2), vis, torch.tensor([0, 0, 1]),
                    torch.tensor([1, 1, 1]), torch.arange(3))
            for birth in (torch.tensor([2., 0., 1.]), None):
                reference = raw.rows(*args, frame=1, birth_weights=birth)
                output = tested.rows(*args, frame=1, birth_weights=birth)
                self.assertEqual(reference[-1].flatten().tolist(), [1., 1., 0.])
                for got, old in zip(output, reference):
                    expected = old.clone()
                    if birth is None:
                        expected.zero_()
                    else:
                        expected[:, 1] = 0
                    torch.testing.assert_close(got, expected)
                self.assertEqual(tested.summary['accepted_without_birth_depth'], 0)
                self.assertTrue((vis == 1).all())
            self.assertEqual(tested.summary['missing_birth_rows_dropped'], 3)
