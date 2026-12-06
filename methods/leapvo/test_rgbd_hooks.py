"""Exercise actual runtime depth initialization/BA with CPU tensors, no models."""
import ast
import copy
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from test_stereo_ray_hook import hook, state as stereo_state
import test_soft_scale_torch as ba_tests

ROOT=Path(__file__).resolve().parents[2]


class RGBDHooks(unittest.TestCase):
    def test_actual_initialization_applies_individual_weights_and_keeps_visual_holes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns=stereo_state(tmp)
            ns['a'].depth_source='registered'
            slam=ns['slam'];slam.frontend_query_valid[0][:]=True
            ns['state']['invd'][200,300]=0
            ns['state']['depth_precision']=torch.full((376,672),10.)
            ns['state']['depth_precision'][250,550]=25.
            ns['state']['depth_precision'][200,300]=0
            slam.patches_[0,:,2]=.7
            ns['w_d']=None  # RGB-D must not need f*baseline or disparity precision
            hook(ROOT/'methods/leapvo/leap_stereo.py',ns)()
            torch.testing.assert_close(slam.dprior_w_,torch.tensor([10.,0.,25.]))
            torch.testing.assert_close(slam.dprior_,torch.tensor([.2,0.,.2]))
            self.assertAlmostEqual(float(slam.patches_[0,1,2]),.7,places=6)
            self.assertTrue(slam.frontend_query_valid[0].all())

    def test_actual_BA_uses_metric_prior_and_zero_weight_leaves_depth_free(self):
        base=ba_tests.ActualBATensorTests();base.setUp()
        slam=copy.deepcopy(base.slam)
        slam.dprior_=torch.tensor([.5,.6,.7,.8],dtype=torch.float64)
        slam.dprior_w_=torch.tensor([10.,0.,20.,0.],dtype=torch.float64)
        args=list(base.args);args[4]=torch.zeros_like(args[4])
        _,patches=ba_tests.ba_factory(ROOT/'methods/leapvo/leap_stereo.py')(base.mod,slam)(*args,structure_only=True)
        before=base.patches[0,:,2,0,0]
        expected=before+slam.dprior_w_/(slam.dprior_w_+.01)*(slam.dprior_-before)
        torch.testing.assert_close(patches[0,:,2,0,0],expected)
        self.assertEqual(float(patches[0,1,2,0,0]),float(before[1]))

    def test_no_CUDA_context_or_model_inference(self):
        self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main(verbosity=2)
