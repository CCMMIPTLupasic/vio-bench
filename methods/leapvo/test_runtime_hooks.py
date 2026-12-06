"""Exercise actual pinned predictor control flow on CPU with a tiny encoder."""
import ast
import copy
from pathlib import Path
import unittest

import torch
from runtime_hooks import PredictorRuntime
from test_runtime_tools import upstream

VENDOR=Path(__file__).resolve().parents[2]/'results/leapvo-runtime-20261108/vendor'

class TinyModel(torch.nn.Module):
    model_resolution=(16,16)
    def __init__(self):
        super().__init__();self.fnet=torch.nn.Conv2d(3,2,1)
    def forward(self,video,queries,iters=6):
        b,t,c,h,w=video.shape;f=self.fnet((2*(video/255.)-1).reshape(-1,c,h,w));shift=f.mean((1,2,3)).reshape(b,t,1,1)
        return queries[:,:,1:][:,None].expand(b,t,-1,2)+shift,torch.ones(b,t,queries.shape[1])*.99,None

def predictor():
    tree=ast.parse((VENDOR/'predictor.py').read_text());node=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='CoTrackerPredictor')
    def grid(n,shape,device):
        y,x=torch.meshgrid(torch.linspace(0,shape[0]-1,n),torch.linspace(0,shape[1]-1,n),indexing='ij');return torch.stack([x,y],-1).reshape(1,-1,2).to(device)
    ns=dict(torch=torch,F=torch.nn.functional,build_cotracker=lambda *a,**kw:TinyModel(),get_points_on_a_grid=grid)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'pinned_predictor','exec'),ns)
    return ns['CoTrackerPredictor'](checkpoint='unused').eval()

class HookContracts(unittest.TestCase):
    def setUp(self):torch.manual_seed(0);torch.set_num_threads(1)
    def test_real_predictor_forward_reverse_overlap_and_padding(self):
        base=predictor();fast=copy.deepcopy(base);runtime=PredictorRuntime(fast,feature_cache=True);frames=torch.rand(6,3,16,16)*255
        for ids,real,start in [([0,0,0,0],1,0),([0,1,2,3],4,0),([2,3,4,5],4,2)]:
            runtime.set_window(start,real,len(ids));queries=torch.tensor([[[0.,4.,4.],[real-1.,8.,8.]]]);video=frames[ids][None]
            with torch.inference_mode():expected=base(video,queries=queries,backward_tracking=True);got=fast(video,queries=queries,backward_tracking=True)
            for x,y in zip(got,expected):torch.testing.assert_close(x,y)
            self.assertEqual(runtime.frame_ids,tuple(ids))
        self.assertEqual(runtime.cache.encoded_frames,6)
        self.assertGreater(runtime.cache.hits,0)
    def test_missing_frame_identity_fails_closed(self):
        fast=predictor();PredictorRuntime(fast,feature_cache=True)
        with torch.inference_mode(),self.assertRaises(ValueError):fast(torch.zeros(1,4,3,16,16),queries=torch.tensor([[[0.,4.,4.]]]))
    def test_attention_module_patch_uses_pinned_class(self):
        cls=upstream('blocks.py',['Attention'])['Attention'];base=predictor();base.model.attention=cls(32,num_heads=4,dim_head=8).eval();fast=copy.deepcopy(base);r=PredictorRuntime(fast,sdpa=True);x=torch.randn(1,5,32)
        with torch.inference_mode():torch.testing.assert_close(fast.model.attention(x),base.model.attention(x),rtol=2e-6,atol=2e-6)
        self.assertEqual(r.sdpa_modules,1)
    def test_noop_does_not_replace_predictor_methods(self):
        base=predictor();fnet=base.model.fnet.forward;back=base._compute_backward_tracks;r=PredictorRuntime(base)
        self.assertEqual(fnet,base.model.fnet.forward);self.assertEqual(back,base._compute_backward_tracks);self.assertFalse(r.stats()['feature_cache'])

if __name__=='__main__':unittest.main(verbosity=2)
