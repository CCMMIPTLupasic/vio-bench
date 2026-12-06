"""Executable boundary checks for the optional pre-BA correspondence gate."""
import unittest
import os
from types import SimpleNamespace
from unittest.mock import patch

import torch

import make_source


BASE = '''def make_ba(ba_mod, slam):
    def BA(poses, patches, intrinsics, targets, weights, lmbda, ii, jj, kk, bounds):
        input_weights = weights
        return weights.square(), input_weights
    return BA
'''


class SourceGateTests(unittest.TestCase):
    def test_solver_receives_gate_before_weighting_but_audit_keeps_raw_tensor(self):
        # A controlled external gate supplies an independent accepted-row mask.
        # The real generated function must apply it before the solver operation.
        class Gate:
            def filter_visual_weights(self, weights, ii, jj, kk, targets):
                return torch.where(torch.tensor([[[True], [False]]]), weights, 0.)
        ns = {}
        exec(compile(make_source.gate_visual_ba(BASE), '<generated>', 'exec'), ns)
        solver = ns['make_ba'](None, SimpleNamespace(tracked_depth=SimpleNamespace(native_lk=Gate())))
        weights = torch.tensor([[[.5, .25], [2., 3.]]])
        actual, raw = solver(None, None, None, None, weights, None, None, None, None, None)
        torch.testing.assert_close(actual, torch.tensor([[[.25, .0625], [0., 0.]]]), rtol=0, atol=0)
        self.assertIs(raw, weights)
        torch.testing.assert_close(weights, torch.tensor([[[.5, .25], [2., 3.]]]), rtol=0, atol=0)

    def test_missing_or_ambiguous_ba_is_rejected(self):
        for source in ['def unrelated(): pass\n', BASE + '\n' + BASE.replace('make_ba', 'make_ba_other')]:
            with self.assertRaises(ValueError):
                make_source.gate_visual_ba(source)

    def test_incompatible_arguments_are_rejected(self):
        with self.assertRaises(ValueError):
            make_source.gate_visual_ba(BASE.replace('targets, weights', 'observations, confidence'))

    def test_missing_slam_closure_and_duplicate_hook_are_rejected(self):
        for source in [BASE.replace('ba_mod, slam', 'ba_mod, other'),
                       make_source.gate_visual_ba(BASE)]:
            with self.assertRaises(ValueError):
                make_source.gate_visual_ba(source)

    def test_visual_gate_requires_native_input_and_boolean_flag(self):
        for flag, h5 in [('1', ''), ('true', '/native.h5')]:
            with patch.dict(os.environ, {'VIO_ONLINE_LK_GATE_VISUAL': flag,
                                         'VIO_ONLINE_NATIVE_LK_H5': h5}):
                with self.assertRaisesRegex(ValueError, 'VIO_ONLINE_LK_GATE_VISUAL'):
                    make_source.make('/absent/base.py', '/absent/out.py', 'case.json')
