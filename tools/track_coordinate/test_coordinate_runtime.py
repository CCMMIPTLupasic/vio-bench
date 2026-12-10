import unittest,tempfile,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from coordinate_image import Config
from coordinate_runtime import CoordinateRuntime,install
from test_coordinate_image import scene


class ConstantDepth:
    def sample(self,frames,xy):
        n=len(frames)
        return np.full(n,.5),np.full(n,100.),np.ones(n,bool)


class RuntimeTests(unittest.TestCase):
    def test_native_install_rejects_reindexed_buffer_before_reading_any_image(self):
        import torch
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);profile=root/'config.json';profile.write_text('{}')
            args=SimpleNamespace(track_coordinate_config=str(profile),asl=str(root/'missing-asl'),out=str(root/'out'),
                                 tracker='cached',depth_source='registered',rgbd_depth_observations='tracked')
            slam=SimpleNamespace(tracked_depth=ConstantDepth(),frontend_stats={},n=2,tstamps_=torch.tensor([0,5]))
            install(slam,args,[(0,'0.png'),(1,'1.png')],112,112)
            with self.assertRaisesRegex(ValueError,'reindexed'):slam.coordinate_factor.index_guard()
            slam.tstamps_=torch.tensor([0,1]);slam.coordinate_factor.index_guard()

    def test_unadmitted_coordinate_block_cannot_enter_history(self):
        a,b=scene();runtime=CoordinateRuntime(lambda f:a if f==0 else b,None,Config(search_radius=12))
        row=runtime.correct(np.array([55.,55.]),np.array([62.,50.]),np.array([62.,50.]),np.ones(2),
                            source=0,target=1,point=7,frame=2,max_visual_error=1.)
        self.assertFalse(row['accepted']);self.assertNotIn(7,runtime.history.records)

    def test_later_inactive_ba_cannot_erase_first_admitted_temporal_record(self):
        a,b=scene()
        with tempfile.TemporaryDirectory() as temp:
            runtime=CoordinateRuntime(lambda f:a if f==0 else b,None,Config(search_radius=12),out=temp)
            args=(np.array([55.,55.]),np.array([62.,50.]),np.array([59.,52.]))
            runtime.correct(*args,np.ones(2),source=0,target=1,point=7,frame=2)
            runtime.correct(*args,np.zeros(2),source=0,target=1,point=7,frame=2)
            runtime.dump()
            with np.load(Path(temp)/'prediction-000002.npz') as z:self.assertTrue(z['accepted'][0])
            latest=json.loads((Path(temp)/'latest.json').read_text());self.assertFalse(latest[0]['accepted'])

    def test_coordinate_depth_objective_uses_the_native_precision_cap(self):
        a,b=scene();depth=ConstantDepth();depth.max_precision=4.
        runtime=CoordinateRuntime(lambda f:a if f==0 else b,depth,Config(search_radius=12))
        row=runtime.correct(np.array([55.,55.]),np.array([62.,50.]),np.array([59.,52.]),np.ones(2),
                            source=0,target=1,point=7,frame=2,predicted_rho=.4)
        self.assertTrue(row['accepted']);self.assertAlmostEqual(row['cost_depth'],.02)

    def test_corrected_depth_reuses_only_verified_original_confidence_association(self):
        a,b=scene();raw=np.array([62.,50.])
        bank=SimpleNamespace(frames={1:{7:(raw.copy(),.5,2)}})
        gate=SimpleNamespace(scope='all',mode='soft',threshold=0.,power=1.)
        runtime=CoordinateRuntime(lambda f:a if f==0 else b,ConstantDepth(),Config(search_radius=12),
                                  confidence_bank=bank,depth_gate=gate)
        row=runtime.correct(np.array([55.,55.]),raw,np.array([59.,52.]),np.ones(2),
                            source=0,target=1,point=7,frame=2,predicted_rho=.4,birth_weight=0.)
        self.assertTrue(row['accepted']);self.assertAlmostEqual(row['cost_depth'],.25)
        original=runtime.raw_associations(np.array([7]),np.array([1]),row['xy'][None],frame=2)
        np.testing.assert_array_equal(original,[raw])
        with self.assertRaises(ValueError):runtime.raw_associations(np.array([7]),np.array([1]),row['xy'][None]+1,frame=2)
        with self.assertRaises(ValueError):runtime.raw_associations(np.array([7]),np.array([1]),row['xy'][None],frame=3)
        bank.frames[1][7]=(raw+1,.5,2)
        rejected=runtime.correct(np.array([55.,55.]),raw,np.array([59.,52.]),np.ones(2),
                                 source=0,target=1,point=7,frame=2,predicted_rho=.4,birth_weight=0.)
        self.assertEqual(rejected['cost_depth'],0.)

    def test_history_learns_image_offset_not_geometry_selected_offset(self):
        a,b=scene()
        import cv2
        a=cv2.GaussianBlur(a,(9,9),2);b=cv2.GaussianBlur(b,(9,9),2)
        runtime=CoordinateRuntime(lambda f:a if f==0 else b,None,
                   Config(search_radius=12,history_precision=1.,min_texture_std=1.))
        row=runtime.correct(np.array([55.,55.]),np.array([62.,50.]),np.array([90.,90.]),np.ones(2)*1000,
                            source=0,target=1,point=7,frame=2)
        self.assertTrue(row['accepted'])
        learned=runtime.history.records[7][1][0]
        np.testing.assert_allclose(learned,[-3.,2.],atol=.25)
        self.assertGreater(np.linalg.norm(learned-row['delta']),.5)

    def test_budget_and_before_birth_preserve_raw_observations(self):
        a,b=scene();runtime=CoordinateRuntime(lambda f:a if f==0 else b,None,Config(search_radius=12,max_observations=1))
        raw=np.array([62.,50.]);kw=dict(source=0,target=1,frame=2)
        runtime.correct(np.array([55.,55.]),raw,raw,np.ones(2),point=7,**kw)
        row=runtime.correct(np.array([55.,55.]),raw,raw,np.ones(2),point=8,**kw)
        self.assertFalse(row['accepted']);self.assertEqual(row['reason'],'observation_budget')
        np.testing.assert_array_equal(row['xy'],raw)
        row=runtime.correct(np.array([55.,55.]),raw,raw,np.ones(2),source=2,target=1,point=9,frame=2)
        self.assertFalse(row['accepted'])


if __name__=='__main__':unittest.main()
