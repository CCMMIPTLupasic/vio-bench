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

    def test_real_ba_prefix_corrects_pixel_and_samples_depth_with_original_confidence(self):
        sys.path.insert(0,str(HERE.parent/'track_coordinate'))
        from coordinate_runtime import CoordinateRuntime
        from coordinate_image import Config
        import cv2
        rng=np.random.default_rng(42)
        image=cv2.GaussianBlur(rng.integers(40,190,(112,112),dtype=np.uint8),(3,3),.6)
        target_image=cv2.warpAffine(image,np.array([[1.,0,4.],[0,1.,-3.]]),(112,112))
        maps=np.full((112,112),.2);maps[51:54,58:61]=.5;maps[50,62]=.7
        depth=self.depth.TrackedDepth(lambda frame:(maps,np.full_like(maps,100.)))
        bank=ConfidenceBank(0.,scope='all',mode='soft')
        bank.record(np.array([0]),np.array([1]),np.array([[[62.,50.]]]),np.array([[.5]]),prediction=2)
        depth.confidence_filter=bank
        factor=CoordinateRuntime(lambda f:image if f==0 else target_image,depth,Config(search_radius=12),
                                 confidence_bank=bank,depth_gate=bank)
        depth.coordinate_factor=factor
        slam=SimpleNamespace(counter=2,frontend_prediction_frame=2,tlist=[0.,1.],depth_prior=True,
                             dprior_w_=torch.zeros(1),tracked_depth=depth,coordinate_factor=factor)
        tree=ast.parse((self.out/'leap_stereo.py').read_text())
        make=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='make_ba')
        ba=next(n for n in make.body if isinstance(n,ast.FunctionDef) and n.name=='BA')
        prefix=[]
        for node in ba.body:
            if isinstance(node,ast.Assign) and any(isinstance(n,ast.Name) and n.id=='wJiT' for n in ast.walk(node.targets[0])):break
            prefix.append(node)
        ba.body=prefix+[ast.Return(ast.Tuple(elts=[ast.Name(id=n,ctx=ast.Load()) for n in ('targets','r','weights')],ctx=ast.Load()))]
        coords=torch.tensor([[[[[59.,52.]]]]]);v=torch.ones(1,1)
        pops=SimpleNamespace(transform=lambda *a,**k:(coords.clone(),v.clone(),(torch.zeros(1,1,2,6),torch.zeros(1,1,2,6),torch.zeros(1,1,2,1))))
        ns=dict(torch=torch,np=np,slam=slam,pops=pops,kernel_w=lambda r,loss:torch.ones_like(r),joint_imu_active=lambda *a:False)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[ba],type_ignores=[])),'actual_native_BA_prefix','exec'),ns)
        poses=torch.eye(4).repeat(1,2,1,1);poses[0,1,:3,3]=torch.tensor([.2,-.15,0.])
        patches=torch.tensor([[[[[55.]],[[55.]],[[.5]]]]])
        intr=torch.tensor([[[40.,40.,55.,55.],[40.,40.,55.,55.]]])
        raw=torch.tensor([[[62.,50.]]]);before=raw.clone()
        with patch.dict(sys.modules,{'temporal_depth':self.depth}):
            corrected,residual,weights=ns['BA'](poses,patches,intr,raw,torch.ones_like(raw),torch.tensor(1.),
                torch.tensor([0]),torch.tensor([1]),torch.tensor([0]),[0.,0.,112.,112.])
        torch.testing.assert_close(raw,before,rtol=0,atol=0)
        torch.testing.assert_close(corrected,torch.tensor([[[59.,52.]]]),rtol=0,atol=.25)
        self.assertAlmostEqual(float(depth.latest['observed_z_m'][0]),2.)
        self.assertAlmostEqual(float(weights[0,0,2,0]),50.)
        self.assertAlmostEqual(float(residual[0,0,2,0]),0.,places=5)
        slam.frontend_prediction_frame=3
        with patch.dict(sys.modules,{'temporal_depth':self.depth}):
            unchanged,_,_=ns['BA'](poses,patches,intr,raw,torch.ones_like(raw),torch.tensor(1.),
                torch.tensor([0]),torch.tensor([1]),torch.tensor([0]),[0.,0.,112.,112.],structure_only=True)
        torch.testing.assert_close(unchanged,raw,rtol=0,atol=0)
        self.assertAlmostEqual(float(depth.latest['observed_z_m'][0]),1/.7,places=5)
        slam.frontend_prediction_frame=4
        ns['pops'].transform=lambda *a,**k:(coords.repeat(1,2,1,1,1),v.repeat(1,2),
            (torch.zeros(1,2,2,6),torch.zeros(1,2,2,6),torch.zeros(1,2,2,1)))
        with patch.dict(sys.modules,{'temporal_depth':self.depth}):
            ns['BA'](poses,patches,intr,raw.repeat(1,2,1),torch.tensor([[[1.,1.],[0.,0.]]]),torch.tensor(1.),
                torch.tensor([0,0]),torch.tensor([1,1]),torch.tensor([0,0]),[0.,0.,112.,112.])
        self.assertFalse(factor.last[(0,1)]['depth_used'])
        self.assertFalse(depth.latest['factor_accepted'].any())
        ns['pops'].transform=lambda *a,**k:(coords.clone(),v.clone(),
            (torch.zeros(1,1,2,6),torch.zeros(1,1,2,6),torch.zeros(1,1,2,1)))
        slam.frontend_prediction_frame=5
        slam.dprior_w_=torch.zeros(2)
        with patch.dict(sys.modules,{'temporal_depth':self.depth}):
            ns['BA'](poses,patches.repeat(1,2,1,1,1),intr,raw,torch.ones_like(raw),torch.tensor(1.),
                torch.tensor([0]),torch.tensor([1]),torch.tensor([1]),[0.,0.,50.,112.])
        self.assertFalse(factor.last[(1,1)]['accepted'])
        self.assertNotIn(1,factor.history.records)
        maps[51:54,58:61]=.6;slam.frontend_prediction_frame=6
        slam.gyro_track_filter=SimpleNamespace(weights=lambda kk,jj:torch.full_like(kk,.2,dtype=torch.float))
        with patch.dict(sys.modules,{'temporal_depth':self.depth}):
            _,_,gyro_weights=ns['BA'](poses,patches,intr,raw,torch.ones_like(raw),torch.tensor(1.),
                torch.tensor([0]),torch.tensor([1]),torch.tensor([0]),[0.,0.,112.,112.])
        self.assertAlmostEqual(factor.last[(0,1)]['cost_depth'],.05,places=5)
        self.assertAlmostEqual(float(gyro_weights[0,0,2,0]),10.,places=5)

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

    def test_missing_coordinate_module_does_not_leave_partial_runtime(self):
        original=Path.read_bytes
        def read(path):
            if path.name=='coordinate_image.py':raise FileNotFoundError('missing packaged dependency')
            return original(path)
        with patch.object(Path,'read_bytes',read):
            with self.assertRaises(FileNotFoundError):prepare.prepare(self.source,self.root/'incomplete')
        self.assertFalse((self.root/'incomplete').exists())

    def test_coordinate_graph_incompatibility_is_rejected_by_real_parser_before_data_io(self):
        tree=ast.parse((self.out/'leap_stereo.py').read_text())
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        body=[]
        for node in main.body:
            if isinstance(node,ast.If) and ast.unparse(node.test)=="a.depth_source == 'registered'":break
            body.append(node)
        main.body=body+[ast.Return(ast.Name(id='a',ctx=ast.Load()))]
        config=self.root/'coordinate.json';config.write_text('{}')
        namespace=dict(argparse=argparse,GYRO_SIGMA_RAD=.002)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[main],type_ignores=[])),'actual_parser','exec'),namespace)
        argv=['runner','--asl','nonexistent','--mode','rgbd','--tracker','cached','--track-filter','common',
              '--rgbd-depth-observations','tracked','--track-coordinate-config',str(config),'--graph-gyro-config','nonexistent']
        sys.path.insert(0,str(self.out))
        try:
            with patch.object(sys,'argv',argv):
                with self.assertRaisesRegex(ValueError,'GraphVIO'):namespace['main']()
        finally:sys.path.remove(str(self.out))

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
