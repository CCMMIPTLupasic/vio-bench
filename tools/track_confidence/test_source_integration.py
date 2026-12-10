"""Exercise patched production adapter/TrackedDepth on CPU, no neural inference."""
import argparse,ast,importlib.util,json,hashlib,subprocess,sys,tempfile,unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import prepare
from confidence_depth import ConfidenceBank
from test_confidence_depth import Predictor

HERE=Path(__file__).parent


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.source=self.root/'source';self.source.mkdir()
        manifest=json.loads((HERE/'fixtures/manifest.json').read_text())
        for name,digest in manifest['sha256'].items():
            data=(HERE/'fixtures'/(name+'.txt')).read_bytes();self.assertEqual(hashlib.sha256(data).hexdigest(),digest)
            (self.source/name).write_bytes(data)
        self.out=self.root/'prepared';prepare.prepare(self.source,self.out)
        self.front=load('prepared_front',self.out/'frontends.py');self.depth=load('prepared_depth',self.out/'temporal_depth.py')

    def tearDown(self):self.temp.cleanup()

    def test_real_depth_rows_gate_confidence_but_preserve_visual_and_existing_birth(self):
        maps=np.ones((12,12));depth=self.depth.TrackedDepth(lambda frame:(maps,maps))
        bank=ConfidenceBank(.9);depth.confidence_filter=bank
        bank.record(np.array([0,1,2]),np.array([1]),np.ones((1,3,2)),np.array([[.2,.95,.1]]),prediction=1)
        visual=torch.ones(1,3,2,1);before=visual.clone()
        args=(torch.eye(4).repeat(1,2,1,1),torch.ones(1,3,3,1,1),torch.ones(1,2,4),torch.ones(1,3,2),visual,torch.zeros(3,dtype=torch.long),torch.ones(3,dtype=torch.long),torch.arange(3))
        output=depth.rows(*args,frame=1,birth_weights=torch.tensor([0.,0.,1.]))
        self.assertEqual(output[-1].flatten().tolist(),[0.,1.,1.]);torch.testing.assert_close(visual,before,rtol=0,atol=0)
        self.assertEqual(depth.latest['factor_accepted'].tolist(),[False,True,True])
        self.assertIn('tracker_confidence',depth.latest)
        reference=load('original_depth',self.source/'temporal_depth.py').TrackedDepth(lambda f:(maps,maps))
        off=self.depth.TrackedDepth(lambda f:(maps,maps))
        for got,want in zip(off.rows(*args,frame=1),reference.rows(*args,frame=1)):
            torch.testing.assert_close(got,want,rtol=0,atol=0)

    def test_soft_confidence_multiplies_final_robust_precision_only(self):
        maps=np.ones((12,12))*10;precision=np.ones((12,12))*4
        depth=self.depth.TrackedDepth(lambda frame:(maps,precision))
        bank=ConfidenceBank(0.,mode='soft');depth.confidence_filter=bank
        bank.record(np.array([0,1]),np.array([1]),np.ones((1,2,2)),np.array([[.2,.4]]),prediction=1)
        visual=torch.ones(1,2,2,1)
        args=(torch.eye(4).repeat(1,2,1,1),torch.ones(1,2,3,1,1),torch.ones(1,2,4),torch.ones(1,2,2),visual,torch.zeros(2,dtype=torch.long),torch.ones(2,dtype=torch.long),torch.arange(2))
        reference=self.depth.TrackedDepth(lambda f:(maps,precision))
        original=reference.rows(*args,frame=1,birth_weights=torch.tensor([0.,1.]))
        actual=depth.rows(*args,frame=1,birth_weights=torch.tensor([0.,1.]))
        torch.testing.assert_close(actual[-1].flatten(),original[-1].flatten()*torch.tensor([.2,1.]),rtol=1e-6,atol=1e-6)
        for got,want in zip(actual[:-1],original[:-1]):torch.testing.assert_close(got,want,rtol=0,atol=0)

    def args(self,tracker='cotracker3',capture=True):
        asl=self.root/'asl';(asl/'mav0/cam0').mkdir(exist_ok=True,parents=True)
        (asl/'intrinsics.yaml').write_text('fx: 1\n');(asl/'mav0/cam0/data.csv').write_text('0,0.png\n')
        return SimpleNamespace(asl=asl,stride=1,patches=2,max_frames=None,t_max=None,seed=0,initial_depth_seed=0,
            tracker=tracker,record_track_confidence=capture,track_depth_confidence_min=None)

    def test_actual_frontend_records_separate_confidence_in_measurement_cache(self):
        args=self.args();LV=SimpleNamespace(LEAPVO=type('FakeSLAM',(),{}));identity=self.front.install_tracker(LV,args,torch)
        cache=self.front.MeasurementCache(self.root/'cache',{'test':'identity'},write=True)
        bank=ConfidenceBank(.9);slam=LV.LEAPVO();slam.n=3;slam.M=2;slam.local_window=[0,1,2]
        slam.network=Predictor();slam.network.support_grid_size=1
        slam.frontend_query_valid=torch.ones(8,2,dtype=torch.bool);slam.frontend_track_output=cache
        slam.cfg=SimpleNamespace(slam=SimpleNamespace(backward_tracking=False));slam.frontend_stats=dict(tracker_calls=0,model_query_count_sum=0,support_query_count_sum=0)
        slam.track_confidence=bank
        queries=torch.tensor([[[0.,1.,1.],[2.,2.,2.]]]);video=torch.zeros(1,3,3,4,4)
        tracks,visibility,extras=slam._compute_sparse_tracks(video,queries)
        record=cache.load(3);self.assertEqual(record['confidence'].shape,(1,3,2));self.assertEqual(record['confidence'][0,1,0],np.float32(.4))
        np.testing.assert_array_equal(record['tracks'],tracks.numpy());self.assertNotIn('var_e',extras)
        self.assertNotIn('track_confidence',identity) # query-cache identity is unchanged
        # Replay the real cache path and retain exact point/frame/score association.
        cached=self.args('cached');self.front.install_tracker(LV,cached,torch)
        slam.frontend_track_input=cache;slam.frontend_stats['cache_reads']=0
        slam.track_confidence=ConfidenceBank(.9)
        replay,replay_visibility,_=slam._compute_sparse_tracks(video,queries)
        torch.testing.assert_close(replay,tracks,rtol=0,atol=0)
        torch.testing.assert_close(replay_visibility,visibility,rtol=0,atol=0)
        self.assertAlmostEqual(slam.track_confidence.frames[1][0][1],.4,places=6)
        self.assertAlmostEqual(slam.track_confidence.frames[1][5][1],.5,places=6)

    def test_padding_is_never_sent_to_model_or_recorded_as_a_point(self):
        args=self.args();LV=SimpleNamespace(LEAPVO=type('FakeSLAM',(),{}));self.front.install_tracker(LV,args,torch)
        slam=LV.LEAPVO();slam.n=3;slam.M=2;slam.local_window=[0,1,2]
        slam.frontend_query_valid=torch.zeros(8,2,dtype=torch.bool);slam.frontend_track_output=None
        slam.frontend_stats=dict(tracker_calls=0,model_query_count_sum=0,support_query_count_sum=0)
        slam.track_confidence=ConfidenceBank(.9)
        queries=torch.tensor([[[0.,1.,1.],[2.,2.,2.]]])
        tracks,visibility,_=slam._compute_sparse_tracks(torch.zeros(1,3,3,4,4),queries)
        self.assertFalse(visibility.any());self.assertEqual(slam.track_confidence.summary['recorded_observations'],0)

    def test_old_visibility_only_cache_cannot_fabricate_confidence(self):
        args=self.args('cached');LV=SimpleNamespace(LEAPVO=type('FakeSLAM',(),{}));self.front.install_tracker(LV,args,torch)
        slam=LV.LEAPVO();slam.n=3;slam.M=2;slam.local_window=[0,1,2]
        queries=torch.tensor([[[0.,1.,1.],[2.,2.,2.]]])
        record=dict(queries=queries.numpy(),tracks=np.zeros((1,3,2,2)),visibility=np.ones((1,3,2)))
        slam.frontend_track_input=SimpleNamespace(load=lambda f:record);slam.frontend_stats=dict(cache_reads=0)
        with self.assertRaisesRegex(ValueError,'confidence'):
            slam._compute_sparse_tracks(torch.zeros(1,3,3,4,4),queries)

    def test_preparation_cli_is_isolated_and_rejects_unrecognized_source(self):
        out=self.root/'cli';p=subprocess.run([sys.executable,str(HERE/'prepare.py'),'--source',str(self.source),'--out',str(out)],capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr);self.assertTrue((out/'confidence_depth.py').is_file())
        with self.assertRaises(ValueError):prepare.prepare(self.source,out)
        original=(self.source/'frontends.py').read_text();(self.source/'frontends.py').write_text(original.replace('tracks,vis,{}','tracks,vis,{"unsupported":1}'))
        with self.assertRaises(ValueError):prepare.prepare(self.source,self.root/'bad')
        self.assertFalse((self.root/'bad').exists())

    def test_confidence_validation_uses_actual_runner_normalized_rgbd_mode(self):
        tree=ast.parse((self.out/'leap_stereo.py').read_text())
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        # Execute the real parser/normalization prefix; stop before data I/O.
        prefix=[]
        for node in main.body:
            if isinstance(node,ast.If) and ast.unparse(node.test)=="a.depth_source == 'registered'":break
            prefix.append(node)
        main.body=prefix+[ast.Return(ast.Name(id='a',ctx=ast.Load()))]
        module=ast.fix_missing_locations(ast.Module(body=[main],type_ignores=[]))
        namespace=dict(argparse=argparse,GYRO_SIGMA_RAD=.002)
        exec(compile(module,'real_runner_parser','exec'),namespace)
        argv=['runner','--asl','unused','--mode','rgbd','--tracker','cached','--track-filter','common',
              '--rgbd-depth-observations','tracked','--track-depth-confidence-min','.9']
        with patch.object(sys,'argv',argv):args=namespace['main']()
        self.assertEqual(args.depth_source,'registered')

    def test_actual_runner_allocator_guard_accepts_capture_and_replay_limits(self):
        tree=ast.parse((self.out/'leap_stereo.py').read_text())
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        guard=next(n for n in main.body if isinstance(n,ast.If) and ast.unparse(n.test)=='a.cuda_memory_limit_mib is not None')
        calls=[]
        cuda=SimpleNamespace(get_device_properties=lambda _:SimpleNamespace(total_memory=8192*1024**2),
            set_per_process_memory_fraction=lambda fraction,device:calls.append((fraction,device)))
        for tracker in ('cotracker3','cached'):
            args=SimpleNamespace(tracker=tracker,cuda_memory_limit_mib=6000)
            exec(compile(ast.fix_missing_locations(ast.Module(body=[guard],type_ignores=[])),'allocator_guard','exec'),
                 dict(a=args,ap=argparse.ArgumentParser(),torch=SimpleNamespace(cuda=cuda)))
        self.assertEqual(calls,[(6000/8192,0)]*2)
        for limit in (0,8193):
            with self.assertRaises(SystemExit):
                exec(compile(ast.fix_missing_locations(ast.Module(body=[guard],type_ignores=[])),'allocator_guard','exec'),
                     dict(a=SimpleNamespace(tracker='cotracker3',cuda_memory_limit_mib=limit),
                          ap=argparse.ArgumentParser(),torch=SimpleNamespace(cuda=cuda)))


if __name__=='__main__':unittest.main()
