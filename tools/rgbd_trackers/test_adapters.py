"""Exercise real adapter geometry, with only the expensive network replaced."""
import unittest,tempfile,subprocess,sys
from pathlib import Path
import numpy as np
import torch
import adapters
from test_contract import clip
from contract import validate


class SceneNetwork:
    def __call__(self,rgbs,deps,queries,*,iters,is_train):
        assert rgbs.device.type=='cpu' and deps.device.type=='cpu'
        assert tuple(rgbs.shape)==(1,16,3,8,12)
        torch.testing.assert_close(queries,torch.tensor([[[0.,6.,2.,2.],[1.,2.,2.,2.]]]))
        assert iters==2 and is_train is False
        return queries[:,:,1:3][:,None].repeat(1,16,1,1),queries[:,:,3:4][:,None].repeat(1,16,1,1),None,None


class DeltaNetwork:
    def __call__(self,video,videodepth,*,queries,backward_tracking,predefined_intrs):
        assert tuple(video.shape)==(1,3,3,4,6)
        assert tuple(videodepth.shape)==(1,3,1,4,6)
        assert backward_tracking is False
        torch.testing.assert_close(predefined_intrs,torch.tensor([[2.,0,1],[0,2,1],[0,0,1]]))
        uv=queries[:,:,1:3][:,None].repeat(1,3,1,1)
        return {'trajs_uv':uv,'trajs_depth':torch.ones(1,3,2,1)*2,'vis':torch.ones(1,3,2,dtype=torch.bool),'conf':torch.ones(1,3,2)*.3}


class AdapterTests(unittest.TestCase):
    def test_upstream_nonfluent_train_does_not_replace_model_with_none(self):
        class NonFluentTrain(torch.nn.Linear):
            def train(self,mode=True):super().train(mode)
        model=NonFluentTrain(2,2)
        self.assertIs(adapters.cpu_eval(model),model)
        self.assertFalse(model.training);self.assertEqual(model.weight.device.type,'cpu')

    def test_prepared_delta_package_wins_over_unqualified_installed_package(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'source';models=source/'densetrack3d/models';models.mkdir(parents=True)
            (models/'__init__.py').write_text('')
            (models/'probe.py').write_text("def result() -> dict | None:\n    return 'qualified'\n")
            competitor=root/'installed/densetrack3d/models';competitor.mkdir(parents=True)
            (competitor.parent/'__init__.py').write_text('');(competitor/'__init__.py').write_text('')
            (competitor/'probe.py').write_text("def result():return 'wrong revision'\n")
            runtime=root/'runtime';adapters.prepare_delta_runtime(source,runtime)
            code="import sys; sys.path[:0]=[sys.argv[1],sys.argv[2]]; from densetrack3d.models.probe import result; print(result())"
            p=subprocess.run([sys.executable,'-c',code,str(runtime),str(root/'installed')],capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr);self.assertEqual(p.stdout.strip(),'qualified')

    def test_scene_rescales_uv_without_scaling_metric_depth_or_inventing_visibility(self):
        data=validate(clip());out=adapters.scene_tracks(SceneNetwork(),data,data['depth_z_m'],(8,12),2)
        np.testing.assert_array_equal(out['uv'][0],[[3.,1],[1.,1]])
        np.testing.assert_array_equal(out['depth_z_m'],np.full((3,2),2.));self.assertNotIn('visibility',out)

    def test_delta_preserves_independent_confidence_and_visibility(self):
        data=validate(clip());out=adapters.delta_tracks(DeltaNetwork(),data,data['depth_z_m'],2)
        np.testing.assert_array_equal(out['uv'][0],[[3.,1],[1.,1]])
        np.testing.assert_allclose(out['confidence'],.3);self.assertTrue(out['visibility'].all())
        self.assertEqual(out['point_ids'].tolist(),[17,42])


if __name__=='__main__':unittest.main()
