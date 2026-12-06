"""CPU input/integrity contracts, including a real prepare -> CLI preflight path."""
import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.prepare_rgbd import prepare, metric_array
from rgbd_inputs import RGBDSequence, read_index, sha256
from frontends import dataset_identity, MeasurementCache, superpoint_grayscale, install_tracker


def fixture(root):
    root = Path(root)
    images = root / 'mav0/cam0/data';images.mkdir(parents=True)
    depth = root / 'source_depth';depth.mkdir()
    intrinsics = dict(camera_model='pinhole', width=16, height=16, fx=12., fy=12., cx=8., cy=8.)
    (root / 'intrinsics.yaml').write_text(yaml.safe_dump(intrinsics))
    origin = 1_790_000_000_000_000_123
    stamps = [origin, origin + 40_000_000, origin + 80_000_000]
    index=[];depth_index=[]
    for i, stamp in enumerate(stamps):
        rgb = np.zeros((16, 16, 3), np.uint8);rgb[..., 2]=255  # on-disk BGR red
        cv2.imwrite(str(images / f'{stamp}.png'), rgb)
        index.append(f'{stamp},{stamp}.png')
        if i != 1:
            z=np.full((16,16),2000,np.uint16);z[:,10:]=10000;z[6,6]=0
            cv2.imwrite(str(depth / f'{stamp}.png'), z)
            depth_index.append(f'{stamp+2_000_000},{stamp}.png')
    (root / 'mav0/cam0/data.csv').write_text('#timestamp [ns],filename\n'+'\n'.join(index)+'\n')
    (depth / 'data.csv').write_text('\n'.join(depth_index)+'\n')
    return root, depth, stamps


def pack(root, depth, **kwargs):
    return prepare(root,depth/'data.csv',depth,unit_scale=.001,max_dt_ms=5,
        registered_to='cam0',camera_model='fixture RGB camera',depth_model='fixture depth camera',**kwargs)


class RGBDInputTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root,self.depth,self.stamps=fixture(self.temp.name)
        pack(self.root,self.depth)

    def reader(self,**kwargs):return RGBDSequence(self.root,z_max=20.,**kwargs)

    def test_tracked_depth_CLI_preflight_is_input_only_and_rejects_stereo(self):
        script=ROOT/'methods/leapvo/leap_stereo.py'
        cmd=[sys.executable,str(script),'--asl',str(self.root),'--mode','rgbd','--stride','1',
             '--z-max','20','--preflight-only','--rgbd-depth-observations','tracked']
        result=subprocess.run(cmd,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        report=json.loads(result.stdout)
        self.assertEqual(report['depth_observations'],'tracked')
        bad=subprocess.run([sys.executable,str(script),'--asl',str(self.root),'--mode','stereo',
            '--rgbd-depth-observations','tracked','--preflight-only'],capture_output=True,text=True)
        self.assertNotEqual(bad.returncode,0)
        self.assertIn('require registered RGB-D',bad.stderr)

    def edit_manifest(self,edit):
        path=self.root/'depth-manifest.json';m=json.loads(path.read_text());edit(m);path.write_text(json.dumps(m))

    def test_metric_depth_masks_missing_frame_and_precision(self):
        reader=self.reader();rho,w=reader.load(self.stamps[0],f'{self.stamps[0]}.png')
        self.assertAlmostEqual(float(rho[4,4]),.5)
        self.assertAlmostEqual(float(w[4,4]),1/((.03+.02*2)/4)**2,places=3)
        self.assertEqual(float(w[6,6]),0.)
        self.assertTrue(np.all(w[:,9:11]==0))  # near/far surface discontinuity
        for array in reader.load(self.stamps[1],f'{self.stamps[1]}.png'):self.assertFalse(array.any())
        report=reader.validate_all();self.assertEqual(report['matched_depth_frames'],2)
        self.assertEqual(report['max_abs_dt_ms'],2.)
        self.assertFalse((self.root/'mav0/cam1').exists());self.assertFalse((self.root/'mav0/imu0').exists())
        reader.validate_pose_frame('camera')

    def test_missing_depth_policy_and_stricter_time_tolerance(self):
        with self.assertRaisesRegex(ValueError,'No synchronized depth'):
            self.reader(missing_policy='error').load(self.stamps[1],f'{self.stamps[1]}.png')
        with self.assertRaisesRegex(ValueError,'timestamp mismatch'):
            self.reader(max_dt_ms=1).load(self.stamps[0],f'{self.stamps[0]}.png')

    def test_calibration_image_depth_and_clock_tampering_fail(self):
        reader=self.reader();frame=reader.manifest['frames'][0]
        depth_path=self.root/frame['path'];saved=depth_path.read_bytes();depth_path.write_bytes(saved+b'tamper')
        with self.assertRaisesRegex(ValueError,'Depth hash'):reader.load(self.stamps[0],frame['image'])
        depth_path.write_bytes(saved)
        image=self.root/'mav0/cam0/data'/frame['image'];image.write_bytes(image.read_bytes()+b'tamper')
        with self.assertRaisesRegex(ValueError,'RGB image hash'):reader.load(self.stamps[0],frame['image'])
        p=self.root/'intrinsics.yaml';p.write_text(p.read_text()+'\n')
        with self.assertRaisesRegex(ValueError,'calibration/index hash'):self.reader()

    def test_registration_units_and_manifest_order_are_required(self):
        for key,value in [('quantity','range'),('units','mm'),('registered_to','other_camera')]:
            original=(self.root/'depth-manifest.json').read_text()
            self.edit_manifest(lambda m:m.update({key:value}))
            with self.assertRaisesRegex(ValueError,'optical-Z'):self.reader()
            (self.root/'depth-manifest.json').write_text(original)
        self.edit_manifest(lambda m:m['frames'].reverse())
        with self.assertRaisesRegex(ValueError,'order mismatch'):self.reader()

    def test_camera_frame_needs_no_imu_and_imu_requests_fail_closed(self):
        reader=self.reader();reader.validate_pose_frame('camera')
        for output,use in [('imu',False),('camera',True)]:
            with self.assertRaisesRegex(ValueError,'T_imu_rect'):reader.validate_pose_frame(output,use)

    def test_calibrated_gyro_requires_coverage_and_a_rigid_transform(self):
        path=self.root/'intrinsics.yaml';calib=yaml.safe_load(path.read_text())
        calib['T_imu_rect']=np.eye(4).tolist();path.write_text(yaml.safe_dump(calib))
        self.edit_manifest(lambda m:m['calibration_and_index'].update({'intrinsics.yaml':sha256(path)}))
        imu=self.root/'mav0/imu0';imu.mkdir()
        (imu/'data.csv').write_text('\n'.join(f'{stamp},0,0,0,0,0,9.81' for stamp in self.stamps)+'\n')
        self.reader().validate_pose_frame('camera',True,max_imu_gap_ms=50.)
        with self.assertRaisesRegex(ValueError,'IMU gap'):
            self.reader().validate_pose_frame('camera',True,max_imu_gap_ms=20.)
        (imu/'data.csv').write_text(f'{self.stamps[0]},0,0,0,0,0,9.81\n{self.stamps[1]},0,0,0,0,0,9.81\n')
        with self.assertRaisesRegex(ValueError,'covering'):self.reader().validate_pose_frame('camera',True)
        calib['T_imu_rect'][0][0]=-1;path.write_text(yaml.safe_dump(calib))
        self.edit_manifest(lambda m:m['calibration_and_index'].update({'intrinsics.yaml':sha256(path)}))
        with self.assertRaisesRegex(ValueError,'rigid'):self.reader().validate_pose_frame('imu')

    def test_cache_identity_changes_with_actual_depth_and_noise(self):
        original=dataset_identity(self.root)
        with tempfile.TemporaryDirectory() as temp:
            cache=MeasurementCache(temp,original,True)
            self.edit_manifest(lambda m:m.update(prepared_max_dt_ms=4.))
            changed=dataset_identity(self.root)
            self.assertNotEqual(original,changed)
            with self.assertRaises(ValueError):MeasurementCache(temp,changed)
        self.assertNotEqual(self.reader().identity,self.reader(sigma_abs_m=.04).identity)
        args=SimpleNamespace(asl=str(self.root),stride=1,patches=100,max_frames=None,t_max=None,
            seed=0,initial_depth_seed=0,tracker='leap',rgbd_identity=self.reader().identity,image_channels='rgb')
        identity=install_tracker(None,args,None)  # native branch returns before loading a model
        self.assertEqual(identity['rgbd'],self.reader().identity)
        self.assertEqual(identity['image_channels'],'rgb')

    def test_finite_noise_limits_and_extreme_precision_cap(self):
        for settings in [dict(z_max=np.inf),dict(sigma_abs_m=np.nan),dict(sigma_rel=-1),dict(max_dt_ms=-1)]:
            with self.assertRaises(ValueError):RGBDSequence(self.root,**(dict(z_max=20.)|settings))
        rho,w=self.reader(sigma_abs_m=1e-100,sigma_rel=0,max_precision=12.).load(self.stamps[0],f'{self.stamps[0]}.png')
        self.assertTrue(np.isfinite(w).all());self.assertEqual(float(w.max()),12.)
        self.assertEqual(float(rho[4,4]),.5)

    def test_actual_loader_reads_rgb_without_touching_stereo(self):
        reader=self.reader();tree=ast.parse((ROOT/'methods/leapvo/leap_stereo.py').read_text())
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        loader=next(n for n in main.body if isinstance(n,ast.FunctionDef) and n.name=='load')
        ns=dict(cv2=cv2,np=np,a=SimpleNamespace(image_channels='rgb',depth_source='registered'),
            slam=SimpleNamespace(depth_prior=True),mav=str(self.root/'mav0'),rows=reader.rows,
            H=16,Wd=16,rgbd=reader)
        exec(compile(ast.Module(body=[loader],type_ignores=[]),'actual_load','exec'),ns)
        rgb,rho,w=ns['load'](0)
        np.testing.assert_array_equal(rgb[4,4],[255,0,0])
        self.assertEqual(rho[4,4],.5);self.assertGreater(w[4,4],0)
        gray=superpoint_grayscale(np.moveaxis(rgb,-1,0),'rgb')
        self.assertAlmostEqual(float(gray[4,4]),.299,places=5)
        usage=reader.sensor_usage('rgb',False,tracker='leap',detector='grad')
        self.assertEqual(usage['camera']['tracker'],'leap')
        self.assertNotIn('CT3',usage['camera']['used'])
        self.assertFalse(usage['imu']['accelerometer_used'])

    def test_cli_preflight_imports_no_torch_and_needs_no_model_or_stereo(self):
        code="import runpy,sys; from pathlib import Path; target=sys.argv.pop(1); sys.path.insert(0,str(Path(target).parent)); sys.modules['torch']=None; runpy.run_path(target, run_name='__main__')"
        result=subprocess.run([sys.executable,'-c',code,str(ROOT/'methods/leapvo/leap_stereo.py'),
            '--mode','rgbd','--asl',str(self.root),'--z-max','20','--stride','1','--preflight-only'],
            capture_output=True,text=True,check=True,timeout=30)
        report=json.loads(result.stdout)
        self.assertEqual(report['mode'],'rgbd');self.assertEqual(report['output_frame'],'camera')
        self.assertFalse(report['imu_used']);self.assertEqual(report['frames'],3)

    def test_converter_does_not_overwrite_and_index_rejects_duplicates(self):
        with self.assertRaises(FileExistsError):pack(self.root,self.depth)
        p=self.depth/'bad.csv';p.write_text('1,a.png\n1,b.png\n')
        with self.assertRaisesRegex(ValueError,'non-increasing'):read_index(p)

    def test_depth_clock_offset_and_unit_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            root,depth,stamps=fixture(temp)
            pack(root,depth,time_offset_ns=-2_000_000)
            reader=RGBDSequence(root,z_max=20.,max_dt_ms=0)
            self.assertEqual(reader.validate_all()['max_abs_dt_ms'],0.)
            self.assertEqual(reader.manifest['frames'][0]['depth_timestamp_ns'],stamps[0])
            self.assertEqual(reader.manifest['frames'][0]['source_depth_timestamp_ns'],stamps[0]+2_000_000)
            path=depth/'metric.npz';np.savez_compressed(path,depth_m=np.ones((16,16),np.float32))
            with self.assertRaisesRegex(ValueError,'already in metres'):metric_array(path,.001)
            cv2.imwrite(str(depth/'display.png'),np.ones((16,16),np.uint8))
            with self.assertRaisesRegex(ValueError,'8-bit'):metric_array(depth/'display.png',.001)


if __name__=='__main__':unittest.main(verbosity=2)
